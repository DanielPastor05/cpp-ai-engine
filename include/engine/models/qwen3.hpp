#ifndef ENGINE_MODELS_QWEN3_HPP
#define ENGINE_MODELS_QWEN3_HPP

#include "engine/safetensors.hpp"
#include "engine/tensor.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace engine {
namespace models {

// The fields of a published config.json that decide what is computed.
struct Qwen3Config {
    size_t vocab = 0;
    size_t width = 0;         // hidden_size
    size_t feed_forward = 0;  // intermediate_size
    size_t layers = 0;
    size_t heads = 0;
    size_t kv_heads = 0;
    size_t head_dim = 0;  // not width / heads: Qwen3 0.6B has 16 heads of 128 over 1024
    size_t max_positions = 0;
    float norm_eps = 0.0f;
    double rope_theta = 0.0;
    bool tied_embeddings = false;

    // Throws std::runtime_error for a file this class would run wrongly: another
    // architecture, or a Qwen3 with scaled rotations, a sliding window or biases.
    static Qwen3Config from_file(const std::string& path);
};

// ---------------------------------------------------------
// Qwen3, for inference, from the files it is published as.
//
// The weights are widened from bfloat16 to float32, which is what this engine has:
// the 0.6B model is 1.5 GB on disk and 2.4 in memory. On a build with a card they go
// there as they are read and the host keeps no copy.
// ---------------------------------------------------------
class Qwen3 {
public:
    // Keys and values, one of each per layer: (slots, context, kv_heads, head_dim).
    //
    // It keeps no count of what has been written, because it is the caller that knows
    // which sequence a slot belongs to and how far that one has got.
    struct Cache {
        std::vector<Tensor> keys;
        std::vector<Tensor> values;
    };

    // From a directory holding config.json and model.safetensors. `context` is the
    // most positions a sequence will have; it sizes the caches and nothing else.
    Qwen3(const std::string& directory, size_t context);

    const Qwen3Config& config() const { return config_; }
    size_t context() const { return context_; }

    Cache make_cache(size_t slots) const;
    // What one slot costs, in bytes, over every layer.
    size_t cache_bytes_per_slot() const;

    // Runs `ids`, (rows, sequence), and returns the logits after the last real id of
    // each row, (rows, vocab). Rows are padded on the right to a common length and
    // lengths[r] says how much of row r is real; no row can see its own padding.
    //
    // `states`, when given, receives the embedding and then every layer's output,
    // which is what there is to compare with another implementation.
    Tensor forward(const Tensor& ids, const std::vector<size_t>& lengths,
                   std::vector<Tensor>* states = nullptr) const;

    // The same through a cache. Row r continues slot slots[r] from position at[r],
    // whose earlier positions have to be there already, and leaves its own behind.
    Tensor forward(const Tensor& ids, const std::vector<size_t>& lengths, Cache& cache,
                   const std::vector<size_t>& slots, const std::vector<size_t>& at,
                   std::vector<Tensor>* states = nullptr) const;

    // The final norm and the output matrix: (n, width) states of the last layer into
    // (n, vocab) logits. forward() applies it to one position of each row; this is for
    // whoever wants the others.
    Tensor logits(const Tensor& states) const;

private:
    struct Layer {
        Tensor attention_norm, query, key, value, query_norm, key_norm, out;
        Tensor feed_forward_norm, gate, up, down;
    };

    Tensor run(const Tensor& ids, const std::vector<size_t>& lengths, Cache* cache,
               const std::vector<size_t>& slots, const std::vector<size_t>& at,
               std::vector<Tensor>* states) const;

    Qwen3Config config_;
    size_t context_ = 0;
    Tensor embedding_;  // (vocab, width)
    Tensor head_;       // (vocab, width); the embedding itself when they are tied
    Tensor norm_;
    Tensor rotations_;
    std::vector<Layer> layers_;
};

}  // namespace models
}  // namespace engine

#endif  // ENGINE_MODELS_QWEN3_HPP
