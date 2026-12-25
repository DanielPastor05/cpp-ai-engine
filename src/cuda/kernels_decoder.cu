// The kernels behind include/engine/decoder.hpp: RMSNorm, the gated SiLU, the rotary
// embedding, the embedding lookup, and attention over a cache that stays where it is.
//
// The four small ones are ordinary. The attention is the one with a design in it, and
// its comment says which.

#include "kernels_common.cuh"

#include "engine/cuda.hpp"

#include <algorithm>
#include <cmath>

namespace engine {
namespace cuda {
namespace ops {

namespace {

constexpr int kWarp = 32;
constexpr int kWarps = kBlock / kWarp;  // per block

// The per-row integers travel as a kernel argument, which CUDA caps at 4 KB.
constexpr int kMaxRows = 256;
struct RowStarts {
    int at[kMaxRows];
};
struct RowSlots {
    int slot[kMaxRows];
    int at[kMaxRows];
};

// The rule every element-wise operation here follows; see elementwise_worth_it() in
// kernels.cu for why residency settles it.
bool worth_it(const Storage& input, size_t n) {
    if (!enabled() || n == 0) return false;
    return input.resident_on_device() || n >= min_elementwise_elements();
}

__global__ void embed_rows(const float* __restrict__ table, const float* __restrict__ ids,
                           float* __restrict__ out, long long width, long long n) {
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const long long row = i / width;
        out[i] = table[(long long)ids[row] * width + (i - row * width)];
    }
}

__global__ void gated_silu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                  float* __restrict__ out, long long n) {
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

// x W^T for a few rows of x, with W a row per output.
//
// matmul_tiled is what this shape used to get, and it reads the matrix at a seventh of
// what the card's memory gives: its tile is thirty-two rows whatever there are, so one
// row does the arithmetic and the shared-memory traffic of thirty-two, and each block
// waits for one line of the matrix before asking for the next.
//
// Here a warp has an output column, which is one row of W. It asks for 4 KB of it at a
// time, a float4 to a thread and eight of those in flight, and holds them while it
// multiplies them by the same stretch of eight rows of x. Those come from the L1 cache,
// where the 32 KB they take stay: with sixteen rows to a block they did not, and a batch
// of sixteen took half as long again.
//
// The eight sums are then folded across the warp together: each step halves both how
// many a lane holds and how many lanes hold the same one, so it takes 9 shuffles where
// adding them up in turn would take 40.
constexpr int kProjectRows = 8;
constexpr int kProjectLoads = 8;

__global__ void project_rows(const float* __restrict__ x, const float* __restrict__ weight,
                             float* __restrict__ out, int rows, int inner, int cols,
                             bool rows_first) {
    const int lane = threadIdx.x % kWarp;
    const int first_row = (rows_first ? blockIdx.x : blockIdx.y) * kProjectRows;
    const int first_col = (rows_first ? blockIdx.y : blockIdx.x) * kWarps;
    const int stride = (rows_first ? gridDim.y : gridDim.x) * kWarps;
    const int count = min(kProjectRows, rows - first_row);
    const int quads = inner / 4;
    const float4* in = reinterpret_cast<const float4*>(x + (long long)first_row * inner);

    for (int col = first_col + threadIdx.x / kWarp; col < cols; col += stride) {
        const float4* w = reinterpret_cast<const float4*>(weight + (long long)col * inner);
        float sum[kProjectRows];
#pragma unroll
        for (int r = 0; r < kProjectRows; ++r) sum[r] = 0.0f;

        for (int from = lane; from < quads; from += kProjectLoads * kWarp) {
            float4 part[kProjectLoads];
#pragma unroll
            for (int j = 0; j < kProjectLoads; ++j) {
                const int at = from + j * kWarp;
                part[j] = at < quads ? w[at] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int r = 0; r < kProjectRows; ++r) {
                if (r >= count) break;
#pragma unroll
                for (int j = 0; j < kProjectLoads; ++j) {
                    const int at = from + j * kWarp;
                    if (at >= quads) break;
                    const float4 a = in[(long long)r * quads + at];
                    const float4 b = part[j];
                    sum[r] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
        }

        // Lane bit 0 chooses between the first eight and the last eight, bit 1 between
        // the halves of what is left, and so on.
        int row = 0;
#pragma unroll
        for (int half = kProjectRows / 2, bit = 1; half > 0; half >>= 1, bit <<= 1) {
            const bool upper = (lane & bit) != 0;
            if (upper) row += half;
#pragma unroll
            for (int i = 0; i < half; ++i) {
                const float keep = upper ? sum[i + half] : sum[i];
                const float give = upper ? sum[i] : sum[i + half];
                sum[i] = keep + __shfl_xor_sync(0xffffffffu, give, bit);
            }
        }
        float total = sum[0];
#pragma unroll
        for (int bit = kProjectRows; bit < kWarp; bit <<= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, bit);
        }
        if (lane < kProjectRows && row < count) {
            out[(long long)(first_row + row) * cols + col] = total;
        }
    }
}

// A warp per row rather than a block. Half of the norms in a Qwen3 layer are over one
// head, 128 values: a block of 256 threads would be half idle on each of sixteen
// heads per position, and a warp reads the row as whole cache lines either way.
__global__ void rms_norm_rows(const float* __restrict__ x, const float* __restrict__ weight,
                              float* __restrict__ out, long long rows, int cols, float eps) {
    __shared__ float shared[kBlock];
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    float* mine = shared + warp * kWarp;

    const long long stride = (long long)gridDim.x * kWarps;
    for (long long first = (long long)blockIdx.x * kWarps; first < rows; first += stride) {
        // Every warp goes through the barriers, including those of the last block
        // that have no row.
        const long long row = first + warp;
        const bool has_row = row < rows;
        const float* in = x + row * cols;

        float squares = 0.0f;
        if (has_row) {
            for (int j = lane; j < cols; j += kWarp) squares += in[j] * in[j];
        }
        mine[lane] = squares;
        __syncthreads();
        for (int s = kWarp / 2; s > 0; s >>= 1) {
            if (lane < s) mine[lane] += mine[lane + s];
            __syncthreads();
        }
        const float scale = rsqrtf(mine[0] / (float)cols + eps);
        __syncthreads();
        if (has_row) {
            float* to = out + row * cols;
            for (int j = lane; j < cols; j += kWarp) to[j] = in[j] * scale * weight[j];
        }
    }
}

__global__ void rotate_heads(const float* __restrict__ x, const float* __restrict__ table,
                             float* __restrict__ out, RowStarts starts, long long seq,
                             long long heads, int dim, long long n) {
    const long long per_position = heads * dim;
    const int half = dim / 2;
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const long long place = i / per_position;
        const long long row = place / seq;
        const long long position = starts.at[row] + (place - row * seq);
        const int d = (int)(i % dim);
        const float* cosine = table + position * dim;
        const float* sine = cosine + half;
        out[i] = d < half ? x[i] * cosine[d] - x[i + half] * sine[d]
                          : x[i] * cosine[d - half] + x[i - half] * sine[d - half];
    }
}

// Shared memory for one block of the attention, in floats: its queries, a partial result
// per warp for each, and for each a score per visible position.
constexpr int kMaxHead = 4 * kWarp;  // one float4 per thread of a warp
constexpr size_t attention_room(size_t together, size_t visible) {
    return together * (kMaxHead + kWarps * kMaxHead + visible) * sizeof(float);
}
constexpr size_t kMaxRoom = size_t{48} << 10;  // what a kernel may ask for

// How many loads of the cache a thread has in flight before it uses the first. One at a
// time, it waits for memory as many times as there are loads.
constexpr int kAhead = 8;

// One block to every few queries that read the same keys.
//
//   1. each thread takes every 256th visible position and scores it: all the block's
//      queries against that key, whole. The scores stay in shared memory.
//   2. the softmax of each, there.
//   3. each warp takes every 8th position, a thread to each float4 of the value, and
//      the eight partial sums of each query are added in order.
//
// The cache is read once and not moved. As five operations -- gather the batch's slots,
// a product, a softmax, a product, put the slots back -- it goes through memory four
// times to be used once, and at sixteen rows of a thousand positions that is most of a
// decoding step. The slots a batch names are an argument here instead.
//
// Which queries read the same keys: the heads that share a key/value head, and the
// positions of a prompt, which see one another's past. So a block takes the queries of
// one key/value head of one row in order of position, four at a time, or as many as
// their scores leave room for. Reading for each query alone was the whole cost of a long
// prompt, and twice the cost of a decoding step where two heads share.
template <int kTogether>
__global__ void attention_over_cache(const float* __restrict__ query,
                                     const float* __restrict__ keys,
                                     const float* __restrict__ values, float* __restrict__ out,
                                     RowSlots rows, long long seq, int sharing, long long kv_heads,
                                     int dim, long long capacity, int longest, float scale) {
    extern __shared__ float room[];
    float4* asked = reinterpret_cast<float4*>(room);
    float* partial = room + kTogether * kMaxHead;
    float* score = partial + kTogether * kWarps * kMaxHead;

    const long long queries = seq * sharing;
    const long long groups = (queries + kTogether - 1) / kTogether;
    const long long owner = blockIdx.x / groups;
    const long long first = (blockIdx.x - owner * groups) * kTogether;
    const long long row = owner / kv_heads;
    const long long kv = owner - row * kv_heads;

    const int tid = threadIdx.x;
    const int lanes = dim / 4;
    const long long stride = kv_heads * dim;
    const long long base = (rows.slot[row] * capacity * kv_heads + kv) * dim;

    // Where each query is, and how far it sees: not at all, for the places left over in
    // the last block of a row.
    long long from[kTogether];
    int visible[kTogether];
    int most = 0;
#pragma unroll
    for (int i = 0; i < kTogether; ++i) {
        const long long position = (first + i) / sharing;
        const long long head = kv * sharing + (first + i) % sharing;
        from[i] = ((row * seq + position) * kv_heads * sharing + head) * dim;
        visible[i] = first + i < queries ? rows.at[row] + (int)position + 1 : 0;
        most = max(most, visible[i]);
        if (tid < dim && visible[i] > 0) room[i * kMaxHead + tid] = query[from[i] + tid] * scale;
    }
    __syncthreads();

    float best[kTogether];
#pragma unroll
    for (int i = 0; i < kTogether; ++i) best[i] = -INFINITY;
    for (int p = tid; p < most; p += kBlock) {
        const float4* key = reinterpret_cast<const float4*>(keys + base + p * stride);
        float dot[kTogether];
#pragma unroll
        for (int i = 0; i < kTogether; ++i) dot[i] = 0.0f;
        for (int c = 0; c < lanes; c += kAhead) {
            float4 b[kAhead];
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                b[j] = c + j < lanes ? key[c + j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                if (c + j >= lanes) break;
#pragma unroll
                for (int i = 0; i < kTogether; ++i) {
                    const float4 a = asked[i * kWarp + c + j];
                    dot[i] += a.x * b[j].x + a.y * b[j].y + a.z * b[j].z + a.w * b[j].w;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kTogether; ++i) {
            if (p >= visible[i]) dot[i] = -INFINITY;
            score[i * longest + p] = dot[i];
            best[i] = fmaxf(best[i], dot[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < kTogether; ++i) partial[i * kBlock + tid] = best[i];
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int i = 0; i < kTogether; ++i) {
                float* mine = partial + i * kBlock + tid;
                *mine = fmaxf(*mine, mine[s]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kTogether; ++i) best[i] = partial[i * kBlock];
    __syncthreads();

    float total[kTogether];
#pragma unroll
    for (int i = 0; i < kTogether; ++i) {
        total[i] = 0.0f;
        for (int p = tid; p < visible[i]; p += kBlock) {
            const float e = expf(score[i * longest + p] - best[i]);
            score[i * longest + p] = e;
            total[i] += e;
        }
        partial[i * kBlock + tid] = total[i];
    }
    __syncthreads();
    for (int s = kBlock / 2; s > 0; s >>= 1) {
        if (tid < s) {
#pragma unroll
            for (int i = 0; i < kTogether; ++i) {
                float* mine = partial + i * kBlock + tid;
                *mine += mine[s];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < kTogether; ++i) total[i] = partial[i * kBlock];
    __syncthreads();

    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    float4 sum[kTogether];
#pragma unroll
    for (int i = 0; i < kTogether; ++i) sum[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lane < lanes) {
        for (int near = warp; near < most; near += kAhead * kWarps) {
            float4 v[kAhead];
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                const int p = near + j * kWarps;
                v[j] = p < most ? reinterpret_cast<const float4*>(values + base + p * stride)[lane]
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                const int p = near + j * kWarps;
#pragma unroll
                for (int i = 0; i < kTogether; ++i) {
                    const float w = p < visible[i] ? score[i * longest + p] : 0.0f;
                    sum[i].x += w * v[j].x;
                    sum[i].y += w * v[j].y;
                    sum[i].z += w * v[j].z;
                    sum[i].w += w * v[j].w;
                }
            }
        }
    }
    float4* sums = reinterpret_cast<float4*>(partial);
#pragma unroll
    for (int i = 0; i < kTogether; ++i) sums[i * kBlock + tid] = sum[i];
    __syncthreads();
    if (tid < lanes) {
#pragma unroll
        for (int i = 0; i < kTogether; ++i) {
            if (visible[i] == 0) continue;
            for (int w = 1; w < kWarps; ++w) {
                const float4 other = sums[i * kBlock + w * kWarp + tid];
                sum[i].x += other.x;
                sum[i].y += other.y;
                sum[i].z += other.z;
                sum[i].w += other.w;
            }
            const float inverse = 1.0f / total[i];
            reinterpret_cast<float4*>(out + from[i])[tid] = make_float4(
                sum[i].x * inverse, sum[i].y * inverse, sum[i].z * inverse, sum[i].w * inverse);
        }
    }
}

}  // namespace

bool embed(const Storage& table, const Storage& ids, Storage& out, size_t width) {
    // The table decides: gathering a few rows is no reason to upload a vocabulary.
    if (!enabled() || !table.resident_on_device() || out.size() == 0) return false;
    const long long n = (long long)out.size();
    embed_rows<<<shared::grid_for(n), kBlock>>>(table.device(), ids.device(), out.device_write(),
                                                (long long)width, n);
    return shared::launched_ok("embed_rows", out);
}

bool project(const Storage& x, const Storage& weight, Storage& out, size_t rows, size_t inner_dim,
             size_t cols) {
    if (!enabled() || out.size() == 0 || inner_dim % 4 != 0) return false;
    // The rule of the matrix product, which this is one of.
    const double flops = 2.0 * (double)rows * inner_dim * cols;
    if (flops < (double)min_matmul_flops() &&
        !(x.resident_on_device() && weight.resident_on_device())) {
        return false;
    }
    if (rows > kMaxInt || inner_dim > kMaxInt || cols > kMaxInt - kWarps) return false;
    const size_t groups = (rows + kProjectRows - 1) / kProjectRows;
    if (groups > kMaxGridYZ) return false;

    // Blocks start in order of x and then y. Going through the columns first leaves
    // neighbours on one core with the same eight rows of x, and every later group finds
    // the matrix in the L2 cache -- if it fits there. The output matrix of a language
    // model does not, and then it is better to have all the groups want the same part of
    // it at once than to read it from memory for each.
    constexpr size_t kFitsL2 = size_t{32} << 20;
    const bool rows_first = inner_dim * cols * sizeof(float) > kFitsL2;
    const auto across = (unsigned)std::min<size_t>((cols + kWarps - 1) / kWarps, kMaxGridYZ);
    const dim3 grid = rows_first ? dim3((unsigned)groups, across) : dim3(across, (unsigned)groups);
    project_rows<<<grid, kBlock>>>(x.device(), weight.device(), out.device_write(), (int)rows,
                                   (int)inner_dim, (int)cols, rows_first);
    return shared::launched_ok("project_rows", out);
}

bool gated_silu(const Storage& gate, const Storage& up, Storage& out) {
    if (!worth_it(gate, gate.size())) return false;
    const long long n = (long long)gate.size();
    gated_silu_kernel<<<shared::grid_for(n), kBlock>>>(gate.device(), up.device(),
                                                       out.device_write(), n);
    return shared::launched_ok("gated_silu_kernel", out);
}

bool rms_norm(const Storage& x, const Storage& weight, Storage& out, size_t rows, size_t cols,
              float eps) {
    if (!worth_it(x, x.size()) || cols > kMaxInt) return false;
    const long long blocks = ((long long)rows + kWarps - 1) / kWarps;
    rms_norm_rows<<<(unsigned)std::min<long long>(blocks, 65535), kBlock>>>(
        x.device(), weight.device(), out.device_write(), (long long)rows, (int)cols, eps);
    return shared::launched_ok("rms_norm_rows", out);
}

bool apply_rotary(const Storage& x, const Storage& table, Storage& out, size_t rows, size_t seq,
                  size_t heads, size_t head_dim, const size_t* at) {
    if (!worth_it(x, x.size()) || rows > (size_t)kMaxRows || head_dim > kMaxInt) return false;
    RowStarts starts{};
    for (size_t r = 0; r < rows; ++r) {
        if (at[r] > kMaxInt) return false;
        starts.at[r] = (int)at[r];
    }
    const long long n = (long long)x.size();
    rotate_heads<<<shared::grid_for(n), kBlock>>>(x.device(), table.device(), out.device_write(),
                                                  starts, (long long)seq, (long long)heads,
                                                  (int)head_dim, n);
    return shared::launched_ok("rotate_heads", out);
}

bool cached_attention(const Storage& query, const Storage& keys, const Storage& values,
                      Storage& out, const AttentionShape& shape, const size_t* slots,
                      const size_t* at) {
    // The cache decides, for the reason the row-indexed operations have.
    if (!enabled() || !keys.resident_on_device() || !values.resident_on_device()) return false;
    if (shape.rows > (size_t)kMaxRows || shape.head_dim > (size_t)kMaxHead ||
        shape.head_dim % 4 != 0) {
        return false;
    }
    RowSlots rows{};
    size_t longest = 0;
    for (size_t r = 0; r < shape.rows; ++r) {
        if (slots[r] > kMaxInt) return false;
        longest = std::max(longest, at[r] + shape.seq);
        rows.slot[r] = (int)slots[r];
        rows.at[r] = (int)at[r];
    }

    const size_t sharing = shape.heads / shape.kv_heads;
    const size_t queries = shape.seq * sharing;
    const auto launch = [&](auto kernel, size_t together) {
        const size_t groups = (queries + together - 1) / together;
        const size_t blocks = shape.rows * shape.kv_heads * groups;
        if (blocks > kMaxInt) return false;
        kernel<<<(unsigned)blocks, kBlock, attention_room(together, longest)>>>(
            query.device(), keys.device(), values.device(), out.device_write(), rows,
            (long long)shape.seq, (int)sharing, (long long)shape.kv_heads, (int)shape.head_dim,
            (long long)shape.capacity, (int)longest, 1.0f / std::sqrt((float)shape.head_dim));
        return true;
    };
    // As many together as there are, if their scores fit.
    bool launched = false;
    if (queries > 2 && attention_room(4, longest) <= kMaxRoom) {
        launched = launch(attention_over_cache<4>, 4);
    } else if (queries > 1 && attention_room(2, longest) <= kMaxRoom) {
        launched = launch(attention_over_cache<2>, 2);
    } else if (attention_room(1, longest) <= kMaxRoom) {
        launched = launch(attention_over_cache<1>, 1);
    }
    if (!launched) return false;
    return shared::launched_ok("attention_over_cache", out);
}

namespace shared {

// For occupancy_report, as collect_matmul_probes does. Its shared memory is asked for
// at launch, so what is reported for the attention is without it.
void collect_decoder_probes(std::vector<Probe>& out) {
    out.push_back({"embed_rows", (const void*)embed_rows, kBlock});
    out.push_back({"project_rows", (const void*)project_rows, kBlock});
    out.push_back({"gated_silu_kernel", (const void*)gated_silu_kernel, kBlock});
    out.push_back({"rms_norm_rows", (const void*)rms_norm_rows, kBlock});
    out.push_back({"rotate_heads", (const void*)rotate_heads, kBlock});
    out.push_back({"attention_over_cache", (const void*)attention_over_cache<4>, kBlock});
}

}  // namespace shared

}  // namespace ops
}  // namespace cuda
}  // namespace engine
