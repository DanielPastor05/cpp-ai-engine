// Qwen3 against Transformers, and the operations it is made of against their
// definitions.
//
// tests/fixtures/qwen3_tiny is a Qwen3 of random weights and what Transformers
// computes from it; tools/generate_qwen3_fixture.py made both. On a CUDA build the
// model puts its weights on the card, so the same checks cover the kernels.

#include "test_support.hpp"

#include "engine/cuda.hpp"
#include "engine/decoder.hpp"
#include "engine/models/qwen3.hpp"
#include "engine/serialize.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>

using namespace testing;
using engine::models::Qwen3;
using engine::models::Qwen3Config;

namespace {

#ifndef ENGINE_FIXTURE_DIR
#define ENGINE_FIXTURE_DIR "tests/fixtures"
#endif

const std::string kFolder = std::string(ENGINE_FIXTURE_DIR) + "/qwen3_tiny";

std::map<std::string, Tensor> expected() {
    std::map<std::string, Tensor> out;
    for (auto& entry : engine::load_tensors(kFolder + "/expected.bin")) out.insert(entry);
    return out;
}

// The largest difference, over the largest value there should be.
float deviation(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return std::numeric_limits<float>::infinity();
    float worst = 0.0f, scale = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        worst = std::max(worst, difference(got[i], want[i]));
        scale = std::max(scale, std::fabs(want[i]));
    }
    return worst / std::max(scale, 1e-30f);
}

void check_near(const Tensor& got, const std::vector<float>& want, const std::string& what,
                float tolerance = 1e-5f) {
    const float off = deviation(got.to_vector(), want);
    std::ostringstream line;
    line << what << " (off by " << off << ")";
    check(off <= tolerance, line.str());
}

size_t argmax(const std::vector<float>& values, size_t from, size_t count) {
    const auto first = values.begin() + static_cast<std::ptrdiff_t>(from);
    return static_cast<size_t>(std::max_element(first, first + static_cast<std::ptrdiff_t>(count)) -
                               first);
}

Tensor ids_of(const std::vector<std::vector<size_t>>& rows) {
    size_t longest = 0;
    for (const auto& row : rows) longest = std::max(longest, row.size());
    Tensor out({rows.size(), longest}, 0.0f, false);
    for (size_t r = 0; r < rows.size(); ++r) {
        for (size_t i = 0; i < rows[r].size(); ++i) {
            out.data()[r * longest + i] = static_cast<float>(rows[r][i]);
        }
    }
    return out;
}

void test_operations() {
    section("Decoder operations");
    // mean(3^2, 4^2) = 12.5
    check_near(nn::rms_norm(Tensor({1, 2}, std::vector<float>{3, 4}, false),
                            Tensor({2}, std::vector<float>{2, 1}, false), 0.0f),
               {6 / std::sqrt(12.5f), 4 / std::sqrt(12.5f)}, "RMSNorm is x * w / rms(x)");
    check_near(nn::rms_norm(Tensor({1, 2}, 0.0f), Tensor({2}, 1.0f), 1e-6f), {0, 0},
               "and a row of zeros stays one");

    check_near(nn::gated_silu(Tensor({3}, std::vector<float>{0, 2, -200}, false),
                              Tensor({3}, std::vector<float>{5, 3, 7}, false)),
               {0, 3 * 2 / (1 + std::exp(-2.0f)), 0},
               "the gate is a SiLU, and does not overflow where it closes");

    const Tensor table({3, 2}, std::vector<float>{0, 1, 10, 11, 20, 21}, false);
    check_near(nn::embed(table, ids_of({{2, 0}, {1, 1}})), {20, 21, 0, 1, 10, 11, 10, 11},
               "embed takes the rows the ids name");
    check_throws([&] { nn::embed(table, ids_of({{3}})); }, "and refuses one that is not there");

    // theta 1 makes every frequency 1, so position p turns every pair by p radians.
    const Tensor rotations = nn::rotary_table(8, 4, 1.0);
    const Tensor x({2, 1, 1, 4}, std::vector<float>{1, 2, 3, 4, 1, 2, 3, 4}, false);
    const float c = std::cos(5.0f), s = std::sin(5.0f);
    check_near(nn::apply_rotary(x, rotations, {0, 5}),
               {1, 2, 3, 4, c - 3 * s, 2 * c - 4 * s, 3 * c + s, 4 * c + 2 * s},
               "a rotation is of the pairs half a head apart, by the row's own position");
    check_throws([&] { nn::apply_rotary(x, rotations, {0, 8}); },
                 "and past the end of the table is an error");

    // (2, 3) by the (2, 3) a file would hold: out[r][n] = x[r] . w[n]
    check_near(nn::project(Tensor({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, false),
                           Tensor({2, 3}, std::vector<float>{1, 0, -1, 2, 1, 0}, false)),
               {-2, 4, -2, 13}, "project applies a matrix saved as (out, in)");
    check_throws([&] { nn::project(Tensor({2, 3}, 1.0f), Tensor({3, 2}, 1.0f)); },
                 "and refuses one saved the other way");

    const Tensor trained({1, 2}, 1.0f, true);
    check_throws([&] { nn::rms_norm(trained, Tensor({2}, 1.0f), 0.0f); },
                 "none of them takes an input that wants a gradient");
}

// The definition, in double and with nothing shared: what the operation has to equal.
std::vector<float> attention_by_hand(const Tensor& query, const Tensor& keys, const Tensor& values,
                                     const std::vector<size_t>& slots,
                                     const std::vector<size_t>& at) {
    const size_t rows = query.shape()[0], seq = query.shape()[1], heads = query.shape()[2],
                 dim = query.shape()[3], capacity = keys.shape()[1], kv = keys.shape()[2];
    const std::vector<float> q = query.to_vector(), k = keys.to_vector(), v = values.to_vector();
    std::vector<float> out(q.size());
    for (size_t r = 0; r < rows; ++r) {
        for (size_t i = 0; i < seq; ++i) {
            for (size_t h = 0; h < heads; ++h) {
                const float* one = &q[((r * seq + i) * heads + h) * dim];
                const size_t base = slots[r] * capacity * kv + h / (heads / kv);
                std::vector<double> weight(at[r] + i + 1);
                double total = 0;
                for (size_t p = 0; p < weight.size(); ++p) {
                    double dot = 0;
                    for (size_t d = 0; d < dim; ++d)
                        dot += double(one[d]) * k[(base + p * kv) * dim + d];
                    weight[p] = std::exp(dot / std::sqrt(double(dim)));
                    total += weight[p];
                }
                for (size_t d = 0; d < dim; ++d) {
                    double sum = 0;
                    for (size_t p = 0; p < weight.size(); ++p) {
                        sum += weight[p] / total * v[(base + p * kv) * dim + d];
                    }
                    out[((r * seq + i) * heads + h) * dim + d] = static_cast<float>(sum);
                }
            }
        }
    }
    return out;
}

void test_attention() {
    section("Attention over a cache");
    engine::manual_seed(7);
    struct Case {
        size_t rows, seq, heads, kv, dim, slots, capacity;
        std::vector<size_t> into, at;
        const char* what;
    };
    const Case cases[] = {
        {1, 1, 4, 4, 8, 1, 5, {0}, {0}, "one position that sees only itself"},
        {2,
         1,
         6,
         2,
         16,
         5,
         40,
         {4, 1},
         {39, 3},
         "two rows at their own depths, three heads to one"},
        {2, 9, 4, 2, 16, 3, 32, {2, 0}, {0, 20}, "several positions at once, each seeing its past"},
        {1, 2, 2, 1, 128, 1, 700, {0}, {600}, "a cache longer than a block has threads"},
        {1, 3, 3, 1, 64, 1, 90, {0}, {50}, "nine queries of one key/value head"},
        {2, 3, 2, 1, 128, 2, 2600, {1, 0}, {2500, 3}, "a history of thousands beside a short one"},
        {1, 1, 4, 2, 32, 1, 8192, {0}, {8191}, "the longest history there is a kernel for"},
    };
    for (const Case& c : cases) {
        const Tensor q = Tensor::randn({c.rows, c.seq, c.heads, c.dim});
        Tensor k = Tensor::randn({c.slots, c.capacity, c.kv, c.dim});
        Tensor v = Tensor::randn({c.slots, c.capacity, c.kv, c.dim});
        const std::vector<float> want = attention_by_hand(q, k, v, c.into, c.at);
        engine::cuda::to_device(k);
        engine::cuda::to_device(v);
        check_near(nn::cached_attention(q, k, v, c.into, c.at), want, c.what);
    }

    const Tensor q({1, 2, 2, 4}, 1.0f), cache({2, 6, 2, 4}, 1.0f);
    check_throws([&] { nn::cached_attention(q, cache, cache, {2}, {0}); },
                 "a slot that is not there");
    check_throws([&] { nn::cached_attention(q, cache, cache, {0}, {5}); },
                 "a position past the end of the cache");
    check_throws([&] { nn::cached_attention(q, cache, cache, {0, 1}, {0, 0}); },
                 "more slots than rows");
    check_throws([&] { nn::cached_attention(Tensor({1, 1, 3, 4}, 1.0f), cache, cache, {0}, {0}); },
                 "query heads that do not divide among the key/value heads");
}

void test_against_transformers() {
    section("Qwen3 against Transformers");
    const auto want = expected();
    const Qwen3 model(kFolder, 64);
    const size_t vocab = model.config().vocab;
    const Tensor& ids = want.at("ids");
    const size_t seq = ids.shape()[1];

    std::vector<Tensor> states;
    const Tensor logits = model.forward(ids, {seq, seq}, &states);
    check(states.size() == model.config().layers + 1, "a state for the embedding and every layer");
    // The last state Transformers reports has been through the final norm and this
    // one has not, so it is covered by the logits instead.
    for (size_t i = 0; i + 1 < states.size(); ++i) {
        check_near(states[i], want.at("state." + std::to_string(i)).to_vector(),
                   i == 0 ? "the embedding" : "layer " + std::to_string(i));
    }

    const std::vector<float> all = want.at("logits").to_vector();
    std::vector<float> last;
    for (size_t r = 0; r < 2; ++r) {
        const auto from = all.begin() + static_cast<std::ptrdiff_t>(((r + 1) * seq - 1) * vocab);
        last.insert(last.end(), from, from + static_cast<std::ptrdiff_t>(vocab));
    }
    check(logits.shape() == std::vector<size_t>({2, vocab}), "one row of logits per sequence");
    check_near(logits, last, "the logits");

    check_near(model.logits(states.back()), all, "and at every position, from the last state");

    // Rows of different lengths, so that one of them is padded.
    std::vector<float> mixed(all.begin() + static_cast<std::ptrdiff_t>(4 * vocab),
                             all.begin() + static_cast<std::ptrdiff_t>(5 * vocab));
    mixed.insert(mixed.end(), last.begin() + static_cast<std::ptrdiff_t>(vocab), last.end());
    check_near(model.forward(ids, {5, seq}), mixed, "a shorter row does not see what follows it");
}

void test_cached_decoding() {
    section("Qwen3 through a cache");
    const auto want = expected();
    const Qwen3 model(kFolder, 64);
    const size_t vocab = model.config().vocab;

    std::vector<std::vector<size_t>> text(2);
    const Tensor& ids = want.at("ids");
    const size_t seq = ids.shape()[1];
    for (size_t i = 0; i < seq; ++i) text[0].push_back(size_t(ids.data()[i]));
    for (size_t i = 0; i < 7; ++i) text[1].push_back(size_t(ids.data()[seq + i]));

    // Two sequences in a pool of four slots, prefilled together and then decoded one
    // id at a time, against running each from the start on its own.
    Qwen3::Cache cache = model.make_cache(4);
    const std::vector<size_t> slots = {3, 1};
    std::vector<size_t> lengths = {text[0].size(), text[1].size()};
    Tensor logits = model.forward(ids_of(text), lengths, cache, slots, {0, 0});
    float worst = 0.0f;
    for (int step = 0; step < 24; ++step) {
        const std::vector<float> got = logits.to_vector();
        std::vector<std::vector<size_t>> next(2);
        for (size_t r = 0; r < 2; ++r) {
            const std::vector<float> alone =
                model.forward(ids_of({text[r]}), {text[r].size()}).to_vector();
            const auto from = got.begin() + static_cast<std::ptrdiff_t>(r * vocab);
            worst = std::max(worst,
                             deviation({from, from + static_cast<std::ptrdiff_t>(vocab)}, alone));
            next[r] = {argmax(got, r * vocab, vocab)};
        }
        const std::vector<size_t> at = {text[0].size(), text[1].size()};
        for (size_t r = 0; r < 2; ++r) text[r].push_back(next[r][0]);
        logits = model.forward(ids_of(next), {1, 1}, cache, slots, at);
    }
    std::ostringstream line;
    line << "24 steps from the cache match recomputing each row alone (off by " << worst << ")";
    check(worst <= 1e-5f, line.str());

    const std::vector<float> greedy = want.at("greedy").to_vector();
    bool same = greedy.size() <= text[0].size();
    for (size_t i = 0; same && i < greedy.size(); ++i) same = size_t(greedy[i]) == text[0][i];
    check(same, "and the ids are the ones Transformers generates");

    check_throws([&] { model.forward(ids_of({{1}}), {1}, cache, {0}, {64}); },
                 "a position past the context is an error");
    check_throws([&] { model.forward(ids_of({{1, 2}}), {3}); }, "and a length past the row");
    check_throws([&] { model.forward(ids_of({{1}, {1}}), {1, 1}, cache, {2, 2}, {0, 0}); },
                 "and two rows writing one slot");
    check(model.cache_bytes_per_slot() == 3u * 2 * 64 * 2 * 16 * 4, "a slot costs what it holds");
}

// A step works on the card from the ids to the logits. An operation that fell back to
// the host would give the same answer, and bring the cache down with it.
void test_what_a_step_transfers() {
    if (!engine::cuda::enabled()) return;
    section("What a decoding step moves over PCIe");
    const Qwen3 model(kFolder, 64);
    Qwen3::Cache cache = model.make_cache(4);
    model.forward(ids_of({{5, 6, 7}, {8, 9}}), {3, 2}, cache, {3, 1}, {0, 0});

    const Tensor ids = ids_of({{10}, {11}});
    engine::cuda::reset_transfer_stats();
    const Tensor logits = model.forward(ids, {1, 1}, cache, {3, 1}, {3, 2});
    const engine::cuda::TransferStats step = engine::cuda::transfer_stats();
    std::ostringstream line;
    line << "up, two ids (" << step.to_device_bytes << " bytes in " << step.to_device_count
         << " copies)";
    check(step.to_device_count == 1 && step.to_device_bytes == 2 * sizeof(float), line.str());
    check(step.to_host_count == 0, "down, nothing until the logits are read");
    check(logits.storage().resident_on_device(), "which are waiting on the card");
}

void test_config() {
    section("Qwen3's config.json");
    std::ifstream in(kFolder + "/config.json", std::ios::binary);
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string good = buffer.str();
    const Qwen3Config config = Qwen3Config::from_file(kFolder + "/config.json");
    check(config.width == 24 && config.heads == 6 && config.kv_heads == 2 &&
              config.head_dim == 16 && config.layers == 3 && config.feed_forward == 40 &&
              config.vocab == 96 && config.max_positions == 64 && config.tied_embeddings,
          "every size is read");
    check(config.rope_theta == 1e6 && config.norm_eps == 1e-6f, "and so are the constants");

    const char* path = "test_config.json";
    const auto with = [&](const std::string& from, const std::string& to) {
        std::string text = good;
        const size_t found = text.find(from);
        if (found == std::string::npos) throw std::logic_error("the fixture has no " + from);
        text.replace(found, from.size(), to);
        std::ofstream(path, std::ios::binary) << text;
        return Qwen3Config::from_file(path);
    };
    check(with("\"rope_theta\": 1000000.0",
               "\"rope_parameters\": {\"rope_theta\": 10000.0, \"rope_type\": \"default\"}")
                  .rope_theta == 1e4,
          "Transformers 5 writes the rotation's constants somewhere else");
    check_throws([&] { with("\"qwen3\"", "\"llama\""); }, "another architecture is refused");
    check_throws(
        [&] { with("\"rope_scaling\": null", "\"rope_scaling\": {\"type\": \"linear\"}"); },
        "and scaled rotations");
    check_throws([&] { with("\"attention_bias\": false", "\"attention_bias\": true"); },
                 "and projections with a bias");
    check_throws([&] { with("\"use_sliding_window\": false", "\"use_sliding_window\": true"); },
                 "and a sliding window");
    check_throws([&] { with("\"silu\"", "\"gelu\""); }, "and another activation");
    check_throws([&] { with("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 4"); },
                 "and heads that do not divide");
    check_throws([&] { with("\"head_dim\": 16", "\"head_dim\": 0"); }, "and a size of zero");
    std::remove(path);
}

}  // namespace

void run_qwen3_tests() {
    test_operations();
    test_attention();
    test_config();
    test_against_transformers();
    test_cached_decoding();
    test_what_a_step_transfers();
}
