#include "engine/models/qwen3.hpp"

#include "../json.hpp"
#include "engine/autograd.hpp"
#include "engine/cuda.hpp"
#include "engine/decoder.hpp"

#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace engine {
namespace models {

Qwen3Config Qwen3Config::from_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Could not open: " + path);
    std::ostringstream text;
    text << in.rdbuf();
    const json::Value document = json::parse(text.str());

    const auto refuse = [&](const std::string& why) {
        throw std::runtime_error("'" + path + "' describes a model this cannot run: " + why + ".");
    };
    const auto field = [&](const char* name) -> const json::Value& {
        const json::Value* found = document.find(name);
        if (found == nullptr) refuse(std::string("it has no ") + name);
        return *found;
    };
    const auto size = [&](const char* name) {
        const uint64_t value = field(name).as_uint();
        if (value == 0) refuse(std::string(name) + " is zero");
        return static_cast<size_t>(value);
    };
    // Absent and null both mean the feature is off.
    const auto is_on = [&](const char* name) {
        const json::Value* found = document.find(name);
        return found != nullptr && !found->is_null() && found->as_bool();
    };

    if (field("model_type").as_string() != "qwen3") {
        refuse("it is a " + field("model_type").as_string());
    }
    if (field("hidden_act").as_string() != "silu") refuse("its activation is not SiLU");
    if (is_on("attention_bias")) refuse("its projections have biases");
    if (is_on("use_sliding_window")) refuse("its attention has a sliding window");

    Qwen3Config config;
    config.vocab = size("vocab_size");
    config.width = size("hidden_size");
    config.feed_forward = size("intermediate_size");
    config.layers = size("num_hidden_layers");
    config.heads = size("num_attention_heads");
    config.kv_heads = size("num_key_value_heads");
    config.head_dim = size("head_dim");
    config.max_positions = size("max_position_embeddings");
    config.norm_eps = static_cast<float>(field("rms_norm_eps").as_double());
    config.tied_embeddings = is_on("tie_word_embeddings");
    if (config.heads % config.kv_heads != 0) refuse("its key/value heads do not divide its heads");
    if (config.head_dim % 2 != 0) refuse("its heads are of odd width");

    // Published files have rope_theta beside everything else, and a rope_scaling that
    // is null. Transformers 5 writes both into rope_parameters.
    const json::Value* scaling = document.find("rope_scaling");
    if (scaling != nullptr && !scaling->is_null()) refuse("its rotations are scaled");
    const json::Value* rope = document.find("rope_parameters");
    if (rope != nullptr && !rope->is_null()) {
        const json::Value* kind = rope->find("rope_type");
        if (kind != nullptr && kind->as_string() != "default") refuse("its rotations are scaled");
        const json::Value* theta = rope->find("rope_theta");
        if (theta == nullptr) refuse("rope_parameters has no rope_theta");
        config.rope_theta = theta->as_double();
    } else {
        config.rope_theta = field("rope_theta").as_double();
    }
    if (!(config.rope_theta > 0.0)) refuse("rope_theta is not positive");
    return config;
}

Qwen3::Qwen3(const std::string& directory, size_t context)
    : config_(Qwen3Config::from_file(directory + "/config.json")), context_(context) {
    if (context == 0 || context > config_.max_positions) {
        throw std::invalid_argument("a context of " + std::to_string(context) +
                                    ", where this model has " +
                                    std::to_string(config_.max_positions) + " positions.");
    }
    const autograd::NoGradGuard no_grad;
    const SafeTensors file(directory + "/model.safetensors");

    // Read, checked, and on the card before the next one is: what the host holds at
    // any moment is one tensor.
    const auto read = [&](const std::string& name, const std::vector<size_t>& shape) {
        Tensor tensor = file.read(name);
        if (tensor.shape() != shape) {
            throw std::runtime_error("'" + name + "' is " + tensor.shape_str() + " where " +
                                     directory + "/config.json needs " +
                                     Tensor(shape, 0.0f).shape_str() + ".");
        }
        return tensor;
    };
    const auto vector = [&](const std::string& name, size_t length) {
        Tensor tensor = read(name, {length});
        cuda::to_device(tensor);
        return tensor;
    };
    const auto projection = [&](const std::string& name, size_t from, size_t to) {
        Tensor tensor = read(name, {to, from});
        cuda::to_device(tensor);
        return tensor;
    };

    const Qwen3Config& c = config_;
    embedding_ = read("model.embed_tokens.weight", {c.vocab, c.width});
    cuda::to_device(embedding_);
    if (c.tied_embeddings) {
        head_ = embedding_;
    } else {
        head_ = read("lm_head.weight", {c.vocab, c.width});
        cuda::to_device(head_);
    }
    norm_ = vector("model.norm.weight", c.width);
    rotations_ = nn::rotary_table(context_, c.head_dim, c.rope_theta);
    cuda::to_device(rotations_);

    const size_t queries = c.heads * c.head_dim;
    const size_t pairs = c.kv_heads * c.head_dim;
    layers_.reserve(c.layers);
    for (size_t l = 0; l < c.layers; ++l) {
        const std::string at = "model.layers." + std::to_string(l) + ".";
        Layer layer;
        layer.attention_norm = vector(at + "input_layernorm.weight", c.width);
        layer.query = projection(at + "self_attn.q_proj.weight", c.width, queries);
        layer.key = projection(at + "self_attn.k_proj.weight", c.width, pairs);
        layer.value = projection(at + "self_attn.v_proj.weight", c.width, pairs);
        layer.query_norm = vector(at + "self_attn.q_norm.weight", c.head_dim);
        layer.key_norm = vector(at + "self_attn.k_norm.weight", c.head_dim);
        layer.out = projection(at + "self_attn.o_proj.weight", queries, c.width);
        layer.feed_forward_norm = vector(at + "post_attention_layernorm.weight", c.width);
        layer.gate = projection(at + "mlp.gate_proj.weight", c.width, c.feed_forward);
        layer.up = projection(at + "mlp.up_proj.weight", c.width, c.feed_forward);
        layer.down = projection(at + "mlp.down_proj.weight", c.feed_forward, c.width);
        layers_.push_back(std::move(layer));
    }
}

Qwen3::Cache Qwen3::make_cache(size_t slots) const {
    Cache cache;
    for (size_t l = 0; l < config_.layers; ++l) {
        for (std::vector<Tensor>* half : {&cache.keys, &cache.values}) {
            half->emplace_back(
                std::vector<size_t>{slots, context_, config_.kv_heads, config_.head_dim}, 0.0f,
                false);
            // It has to live there: scatter_rows and the attention both go where the
            // cache already is.
            cuda::to_device(half->back());
        }
    }
    return cache;
}

size_t Qwen3::cache_bytes_per_slot() const {
    return 2 * config_.layers * context_ * config_.kv_heads * config_.head_dim * sizeof(float);
}

Tensor Qwen3::forward(const Tensor& ids, const std::vector<size_t>& lengths,
                      std::vector<Tensor>* states) const {
    const size_t rows = ids.ndim() == 2 ? ids.shape()[0] : 0;
    std::vector<size_t> each(rows);
    std::iota(each.begin(), each.end(), size_t{0});
    return run(ids, lengths, nullptr, each, std::vector<size_t>(rows, 0), states);
}

Tensor Qwen3::forward(const Tensor& ids, const std::vector<size_t>& lengths, Cache& cache,
                      const std::vector<size_t>& slots, const std::vector<size_t>& at,
                      std::vector<Tensor>* states) const {
    return run(ids, lengths, &cache, slots, at, states);
}

Tensor Qwen3::run(const Tensor& ids, const std::vector<size_t>& lengths, Cache* cache,
                  const std::vector<size_t>& slots, const std::vector<size_t>& at,
                  std::vector<Tensor>* states) const {
    const autograd::NoGradGuard no_grad;
    const Qwen3Config& c = config_;
    if (ids.ndim() != 2 || ids.size() == 0 || lengths.size() != ids.shape()[0]) {
        throw std::invalid_argument(
            "Qwen3 takes (rows, sequence) ids and a length per row, "
            "received " +
            ids.shape_str() + " and " + std::to_string(lengths.size()) + " lengths.");
    }
    const size_t rows = ids.shape()[0];
    const size_t seq = ids.shape()[1];
    std::vector<size_t> last(rows);
    for (size_t r = 0; r < rows; ++r) {
        if (lengths[r] == 0 || lengths[r] > seq) {
            throw std::out_of_range("Qwen3: row " + std::to_string(r) + " has a length of " +
                                    std::to_string(lengths[r]) + " in a window of " +
                                    std::to_string(seq) + ".");
        }
        last[r] = r * seq + lengths[r] - 1;
    }
    if (cache != nullptr && (cache->keys.size() != c.layers || cache->values.size() != c.layers)) {
        throw std::invalid_argument("Qwen3: the cache is of another model.");
    }

    // One position per row of a matrix from here on. The projections are the same
    // matrix for all of them, and as (rows, sequence, width) they would be a batch of
    // small products instead of one large one.
    const size_t positions = rows * seq;
    Tensor h = nn::embed(embedding_, ids).reshape({positions, c.width});
    if (states != nullptr) states->push_back(h);

    for (size_t l = 0; l < c.layers; ++l) {
        const Layer& layer = layers_[l];
        const Tensor x = nn::rms_norm(h, layer.attention_norm, c.norm_eps);
        const auto split = [&](const Tensor& projected, size_t heads) {
            return projected.reshape({rows, seq, heads, c.head_dim});
        };
        const Tensor query = nn::apply_rotary(
            nn::rms_norm(split(nn::project(x, layer.query), c.heads), layer.query_norm, c.norm_eps),
            rotations_, at);
        const Tensor key = nn::apply_rotary(
            nn::rms_norm(split(nn::project(x, layer.key), c.kv_heads), layer.key_norm, c.norm_eps),
            rotations_, at);
        const Tensor value = split(nn::project(x, layer.value), c.kv_heads);

        Tensor attended;
        if (cache != nullptr) {
            // Written first, so that a position sees itself.
            cache->keys[l].scatter_rows(key, 1, slots, at);
            cache->values[l].scatter_rows(value, 1, slots, at);
            attended = nn::cached_attention(query, cache->keys[l], cache->values[l], slots, at);
        } else {
            // What a pass computes is laid out as a cache of exactly its own size.
            attended = nn::cached_attention(query, key, value, slots, at);
        }
        h = h + nn::project(attended.reshape({positions, c.heads * c.head_dim}), layer.out);

        const Tensor y = nn::rms_norm(h, layer.feed_forward_norm, c.norm_eps);
        h = h + nn::project(nn::gated_silu(nn::project(y, layer.gate), nn::project(y, layer.up)),
                            layer.down);
        if (states != nullptr) states->push_back(h);
    }

    // Only the positions somebody asked about: the whole vocabulary for each of the
    // others would be most of the work of a prompt, thrown away.
    return logits(h.select_rows(last));
}

Tensor Qwen3::logits(const Tensor& states) const {
    const autograd::NoGradGuard no_grad;
    return nn::project(nn::rms_norm(states, norm_, config_.norm_eps), head_);
}

}  // namespace models
}  // namespace engine
