#ifndef ENGINE_DECODER_HPP
#define ENGINE_DECODER_HPP

#include "engine/tensor.hpp"

#include <cstddef>
#include <vector>

namespace engine {
namespace nn {

// ---------------------------------------------------------
// What a decoder of today is made of, where transformer.hpp has the one of 2017:
// RMSNorm for LayerNorm, a gated SiLU for the ReLU, a rotation of the queries and
// keys for the sinusoids added to the input, and fewer key/value heads than query
// heads.
//
// Inference only. Every function here refuses an input that would need a gradient,
// because none of them has a backward to give it.
//
// The layout is (rows, sequence, heads, head_dim) throughout, and that is a choice
// rather than an accident. It is how a projection comes out once its last axis is
// cut into heads, so nothing here needs an axis moved -- and moving them is two
// thirds of the copies transformer.hpp's attention makes.
// ---------------------------------------------------------

// The rows of `table` that `ids` name: (rows, sequence) into (rows, sequence, width).
Tensor embed(const Tensor& table, const Tensor& ids);

// x W^T, for a W saved as (out, in): (rows, in) by (out, in) into (rows, out).
//
// matmul() with the weight the way round a published file has it, and the output matrix
// too when it is the embedding. There is a kernel for it because of what decoding asks:
// a few rows by a matrix of megabytes, where the time is all in reading the matrix. Laid
// out like this an output is one row of it, end to end, and needs no other thread's sum.
Tensor project(const Tensor& x, const Tensor& weight);

// x * weight / sqrt(mean(x^2) + eps), over the last axis.
Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps);

// silu(gate) * up, with silu(v) = v / (1 + exp(-v)).
Tensor gated_silu(const Tensor& gate, const Tensor& up);

// The rotations of every position up to `positions`: (positions, head_dim), the
// cosines in the first half of a row and the sines in the second.
Tensor rotary_table(size_t positions, size_t head_dim, double theta);

// Rotates each head by its position. Row r of `x` starts at position at[r].
//
// The pairs are (i, i + head_dim / 2) and not (2i, 2i + 1). Both are called rotary
// embeddings and they are the same model with the weights in a different order; this
// is the one published checkpoints are saved for.
Tensor apply_rotary(const Tensor& x, const Tensor& table, const std::vector<size_t>& at);

// Attention over a cache, read where it lies.
//
//   query         (rows, sequence, query_heads, head_dim)
//   keys, values  (slots, capacity, kv_heads, head_dim)
//   returns       (rows, sequence, query_heads * head_dim)
//
// Row r reads slot slots[r]. Its query i is position at[r] + i, and sees that
// position and the ones before it, which must already be in the cache. That is the
// whole of the causal mask: there is none to build, and what a slot holds beyond the
// position asking cannot be reached.
//
// query_heads is a multiple of kv_heads, and each key/value head serves that many
// query heads in turn.
//
// It is one operation rather than a product, a scale, a mask, a softmax and another
// product because of what those five would have to be given. Serving a batch from a
// pool of slots, they need the batch's slots gathered into a tensor of their own and
// put back afterwards, which moves the cache four times to read it once.
Tensor cached_attention(const Tensor& query, const Tensor& keys, const Tensor& values,
                        const std::vector<size_t>& slots, const std::vector<size_t>& at);

}  // namespace nn
}  // namespace engine

#endif  // ENGINE_DECODER_HPP
