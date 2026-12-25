#include "engine/decoder.hpp"

#include "engine/autograd.hpp"
#include "engine/detail/cuda_ops.hpp"
#include "engine/detail/restrict.hpp"
#include "engine/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace engine {
namespace nn {

namespace {

void inference_only(const char* what, std::initializer_list<const Tensor*> inputs) {
    if (!autograd::grad_enabled()) return;
    for (const Tensor* input : inputs) {
        if (input->requires_grad()) {
            throw std::invalid_argument(std::string(what) +
                                        " has no backward: run it under an "
                                        "autograd::NoGradGuard, or on tensors without a gradient.");
        }
    }
}

// How many of a loop's iterations make a chunk worth handing to a thread, when each
// touches `work` values.
size_t chunk_of(size_t work) {
    return std::max<size_t>(1, parallel::kElementsPerThread / std::max<size_t>(1, work));
}

}  // namespace

Tensor embed(const Tensor& table, const Tensor& ids) {
    inference_only("embed", {&table});
    if (table.ndim() != 2 || ids.ndim() != 2 || ids.size() == 0) {
        throw std::invalid_argument(
            "embed takes a (vocabulary, width) table and (rows, sequence) "
            "ids, received " +
            table.shape_str() + " and " + ids.shape_str() + ".");
    }
    const size_t vocab = table.shape()[0];
    const size_t width = table.shape()[1];
    const float* ENGINE_RESTRICT id = ids.data();
    for (size_t i = 0; i < ids.size(); ++i) {
        // Written so that a NaN fails it too.
        if (!(id[i] >= 0.0f && id[i] < static_cast<float>(vocab) && id[i] == std::floor(id[i]))) {
            throw std::out_of_range("embed: " + std::to_string(id[i]) +
                                    " is not an id in a vocabulary of " + std::to_string(vocab) +
                                    ".");
        }
    }

    Tensor out({ids.shape()[0], ids.shape()[1], width}, 0.0f, false);
    if (cuda::ops::embed(table.storage(), ids.storage(), out.storage(), width)) return out;

    const float* ENGINE_RESTRICT from = table.data();
    float* ENGINE_RESTRICT to = out.data();
    for (size_t i = 0; i < ids.size(); ++i) {
        std::copy_n(from + static_cast<size_t>(id[i]) * width, width, to + i * width);
    }
    return out;
}

Tensor project(const Tensor& x, const Tensor& weight) {
    inference_only("project", {&x, &weight});
    if (x.ndim() != 2 || weight.ndim() != 2 || x.size() == 0 || weight.size() == 0 ||
        x.shape()[1] != weight.shape()[1]) {
        throw std::invalid_argument("project takes (rows, in) and an (out, in) weight, received " +
                                    x.shape_str() + " and " + weight.shape_str() + ".");
    }
    const size_t rows = x.shape()[0];
    const size_t cols = weight.shape()[0];
    const size_t inner = weight.shape()[1];

    // Past a few dozen rows the time is in the arithmetic, and matmul's kernels for that
    // reach three times what reading a row per output can. They want the shared axis
    // inside, so it is the two small matrices that are turned round.
    constexpr size_t kFewRows = 32;
    if (rows > kFewRows && weight.storage().resident_on_device()) {
        return weight.matmul(x.transpose()).transpose();
    }

    Tensor out({rows, cols}, 0.0f, false);
    if (cuda::ops::project(x.storage(), weight.storage(), out.storage(), rows, inner, cols)) {
        return out;
    }

    const float* ENGINE_RESTRICT in = x.data();
    const float* ENGINE_RESTRICT w = weight.data();
    float* ENGINE_RESTRICT to = out.data();
    parallel::parallel_for(cols, chunk_of(rows * inner), [&](size_t first, size_t last) {
        for (size_t c = first; c < last; ++c) {
            for (size_t r = 0; r < rows; ++r) {
                // Several sums at once, which is what lets the compiler use vectors: it
                // may not reorder one.
                constexpr size_t kSums = 16;
                float sums[kSums] = {};
                const float* ENGINE_RESTRICT a = in + r * inner;
                const float* ENGINE_RESTRICT b = w + c * inner;
                size_t k = 0;
                for (; k + kSums <= inner; k += kSums) {
                    for (size_t s = 0; s < kSums; ++s) sums[s] += a[k + s] * b[k + s];
                }
                float total = 0.0f;
                for (; k < inner; ++k) total += a[k] * b[k];
                for (const float sum : sums) total += sum;
                to[r * cols + c] = total;
            }
        }
    });
    return out;
}

Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    inference_only("rms_norm", {&x, &weight});
    if (x.size() == 0 || weight.ndim() != 1 || weight.size() != x.shape().back()) {
        throw std::invalid_argument("rms_norm needs one weight per value of the last axis: " +
                                    x.shape_str() + " and " + weight.shape_str() + ".");
    }
    const size_t cols = weight.size();
    const size_t rows = x.size() / cols;

    Tensor out(x.shape(), 0.0f, false);
    if (cuda::ops::rms_norm(x.storage(), weight.storage(), out.storage(), rows, cols, eps)) {
        return out;
    }

    const float* ENGINE_RESTRICT in = x.data();
    const float* ENGINE_RESTRICT w = weight.data();
    float* ENGINE_RESTRICT to = out.data();
    parallel::parallel_for(rows, chunk_of(cols), [&](size_t first, size_t last) {
        for (size_t r = first; r < last; ++r) {
            const float* ENGINE_RESTRICT row = in + r * cols;
            float squares = 0.0f;
            for (size_t j = 0; j < cols; ++j) squares += row[j] * row[j];
            const float scale = 1.0f / std::sqrt(squares / static_cast<float>(cols) + eps);
            for (size_t j = 0; j < cols; ++j) to[r * cols + j] = row[j] * scale * w[j];
        }
    });
    return out;
}

Tensor gated_silu(const Tensor& gate, const Tensor& up) {
    inference_only("gated_silu", {&gate, &up});
    if (gate.shape() != up.shape()) {
        throw std::invalid_argument("gated_silu needs two tensors of one shape: " +
                                    gate.shape_str() + " and " + up.shape_str() + ".");
    }
    Tensor out(gate.shape(), 0.0f, false);
    if (cuda::ops::gated_silu(gate.storage(), up.storage(), out.storage())) return out;

    const float* ENGINE_RESTRICT g = gate.data();
    const float* ENGINE_RESTRICT u = up.data();
    float* ENGINE_RESTRICT to = out.data();
    parallel::parallel_for(out.size(), parallel::kElementsPerThread / 8,
                           [&](size_t first, size_t last) {
                               for (size_t i = first; i < last; ++i) {
                                   to[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
                               }
                           });
    return out;
}

Tensor rotary_table(size_t positions, size_t head_dim, double theta) {
    if (positions == 0 || head_dim == 0 || head_dim % 2 != 0) {
        throw std::invalid_argument("rotary_table needs positions and an even head, received " +
                                    std::to_string(positions) + " and " + std::to_string(head_dim) +
                                    ".");
    }
    const size_t half = head_dim / 2;
    Tensor out({positions, head_dim}, 0.0f, false);
    float* to = out.data();
    for (size_t i = 0; i < half; ++i) {
        // Rounded to float before it meets the position, because that is where the
        // reference rounds it. Position 1 000 multiplies whatever is lost here by
        // 1 000, so keeping the double would be more exact and further away.
        const auto frequency = static_cast<float>(
            1.0 / std::pow(theta, static_cast<double>(2 * i) / static_cast<double>(head_dim)));
        for (size_t p = 0; p < positions; ++p) {
            const float angle = static_cast<float>(p) * frequency;
            to[p * head_dim + i] = std::cos(angle);
            to[p * head_dim + half + i] = std::sin(angle);
        }
    }
    return out;
}

Tensor apply_rotary(const Tensor& x, const Tensor& table, const std::vector<size_t>& at) {
    inference_only("apply_rotary", {&x, &table});
    if (x.ndim() != 4 || table.ndim() != 2 || x.size() == 0 || table.shape()[1] != x.shape()[3] ||
        x.shape()[3] % 2 != 0 || at.size() != x.shape()[0]) {
        throw std::invalid_argument(
            "apply_rotary takes (rows, sequence, heads, head_dim), a (positions, head_dim) table "
            "and a position per row, received " +
            x.shape_str() + ", " + table.shape_str() + " and " + std::to_string(at.size()) +
            " positions.");
    }
    const size_t rows = x.shape()[0], seq = x.shape()[1], heads = x.shape()[2], dim = x.shape()[3];
    const size_t half = dim / 2;
    for (const size_t start : at) {
        if (start >= table.shape()[0] || seq > table.shape()[0] - start) {
            throw std::out_of_range("apply_rotary: positions " + std::to_string(start) + " to " +
                                    std::to_string(start + seq) + " of a table of " +
                                    std::to_string(table.shape()[0]) + ".");
        }
    }

    Tensor out(x.shape(), 0.0f, false);
    if (cuda::ops::apply_rotary(x.storage(), table.storage(), out.storage(), rows, seq, heads, dim,
                                at.data())) {
        return out;
    }

    const float* ENGINE_RESTRICT in = x.data();
    const float* ENGINE_RESTRICT turns = table.data();
    float* ENGINE_RESTRICT to = out.data();
    parallel::parallel_for(rows * seq, chunk_of(heads * dim), [&](size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) {
            const float* ENGINE_RESTRICT cosine = turns + (at[i / seq] + i % seq) * dim;
            const float* ENGINE_RESTRICT sine = cosine + half;
            for (size_t h = 0; h < heads; ++h) {
                const float* ENGINE_RESTRICT v = in + (i * heads + h) * dim;
                float* ENGINE_RESTRICT turned = to + (i * heads + h) * dim;
                for (size_t d = 0; d < half; ++d) {
                    turned[d] = v[d] * cosine[d] - v[d + half] * sine[d];
                    turned[d + half] = v[d + half] * cosine[d] + v[d] * sine[d];
                }
            }
        }
    });
    return out;
}

Tensor cached_attention(const Tensor& query, const Tensor& keys, const Tensor& values,
                        const std::vector<size_t>& slots, const std::vector<size_t>& at) {
    inference_only("cached_attention", {&query, &keys, &values});
    if (query.ndim() != 4 || keys.ndim() != 4 || keys.shape() != values.shape() ||
        query.size() == 0 || keys.size() == 0 || query.shape()[3] != keys.shape()[3] ||
        query.shape()[2] % keys.shape()[2] != 0) {
        throw std::invalid_argument(
            "cached_attention takes a (rows, sequence, heads, head_dim) query and two (slots, "
            "capacity, kv_heads, head_dim) caches whose heads divide the query's, received " +
            query.shape_str() + ", " + keys.shape_str() + " and " + values.shape_str() + ".");
    }
    const cuda::ops::AttentionShape shape{query.shape()[0], query.shape()[1], query.shape()[2],
                                          keys.shape()[2],  query.shape()[3], keys.shape()[1]};
    if (slots.size() != shape.rows || at.size() != shape.rows) {
        throw std::invalid_argument("cached_attention needs a slot and a position per row: " +
                                    std::to_string(slots.size()) + " and " +
                                    std::to_string(at.size()) + " for " +
                                    std::to_string(shape.rows) + ".");
    }
    for (size_t r = 0; r < shape.rows; ++r) {
        if (slots[r] >= keys.shape()[0]) {
            throw std::out_of_range("cached_attention: slot " + std::to_string(slots[r]) + " of " +
                                    std::to_string(keys.shape()[0]) + ".");
        }
        if (at[r] >= shape.capacity || shape.seq > shape.capacity - at[r]) {
            throw std::out_of_range("cached_attention: positions " + std::to_string(at[r]) +
                                    " to " + std::to_string(at[r] + shape.seq) + " of a cache of " +
                                    std::to_string(shape.capacity) + ".");
        }
    }

    const size_t dim = shape.head_dim;
    Tensor out({shape.rows, shape.seq, shape.heads * dim}, 0.0f, false);
    if (cuda::ops::cached_attention(query.storage(), keys.storage(), values.storage(),
                                    out.storage(), shape, slots.data(), at.data())) {
        return out;
    }

    const float* ENGINE_RESTRICT q = query.data();
    const float* ENGINE_RESTRICT k = keys.data();
    const float* ENGINE_RESTRICT v = values.data();
    float* ENGINE_RESTRICT to = out.data();
    const size_t sharing = shape.heads / shape.kv_heads;
    const size_t stride = shape.kv_heads * dim;  // from one position of a head to the next
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const size_t longest = *std::max_element(at.begin(), at.end()) + shape.seq;

    // By query and head, each of them computed by one thread from start to finish, so
    // the thread count does not change a bit of the answer.
    parallel::parallel_for(shape.rows * shape.seq * shape.heads, chunk_of(2 * longest * dim),
                           [&](size_t first, size_t last) {
                               std::vector<float> weight(longest);
                               for (size_t i = first; i < last; ++i) {
                                   const size_t head = i % shape.heads;
                                   const size_t row = i / shape.heads / shape.seq;
                                   const size_t visible = at[row] + i / shape.heads % shape.seq + 1;
                                   const size_t base =
                                       slots[row] * shape.capacity * stride + head / sharing * dim;

                                   const float* ENGINE_RESTRICT one = q + i * dim;
                                   float best = -INFINITY;
                                   for (size_t p = 0; p < visible; ++p) {
                                       const float* ENGINE_RESTRICT key = k + base + p * stride;
                                       float dot = 0.0f;
                                       for (size_t d = 0; d < dim; ++d) dot += one[d] * key[d];
                                       weight[p] = dot * scale;
                                       best = std::max(best, weight[p]);
                                   }
                                   float total = 0.0f;
                                   for (size_t p = 0; p < visible; ++p) {
                                       weight[p] = std::exp(weight[p] - best);
                                       total += weight[p];
                                   }
                                   float* ENGINE_RESTRICT sum = to + i * dim;
                                   for (size_t p = 0; p < visible; ++p) {
                                       const float share = weight[p] / total;
                                       const float* ENGINE_RESTRICT value = v + base + p * stride;
                                       for (size_t d = 0; d < dim; ++d) sum[d] += share * value[d];
                                   }
                               }
                           });
    return out;
}

}  // namespace nn
}  // namespace engine
