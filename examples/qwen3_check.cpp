// Whether this engine's Qwen3 is the published one.
//
//   python3 tools/qwen3_reference.py <model directory> <text> reference.bin
//   qwen3_check <model directory> reference.bin
//
// The first runs the published weights in Transformers and writes down what comes out;
// this runs them here and compares: every layer for one prompt, the logits after a
// hundred prompts, a greedy continuation of each, and the perplexity of a text. The
// prompts go in batches of unequal lengths and through the cache, which is how a
// server runs them and is where the ways of being wrong are.
//
// Exit status 1 means a prompt whose next id differs, or a perplexity 0.05 away.

#include "engine/cuda.hpp"
#include "engine/models/qwen3.hpp"
#include "engine/serialize.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <string>
#include <vector>

using engine::Tensor;
using engine::models::Qwen3;

namespace {

constexpr size_t kBatch = 10;

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

size_t argmax(const float* row, size_t count) {
    return static_cast<size_t>(std::max_element(row, row + count) - row);
}

int run(const std::string& directory, const std::string& reference) {
    std::map<std::string, Tensor> want;
    for (auto& entry : engine::load_tensors(reference)) want.insert(entry);
    const Tensor& ids = want.at("ids");
    const size_t prompts = ids.shape()[0], widest = ids.shape()[1];
    const size_t steps = want.at("greedy").shape()[1];
    std::vector<size_t> lengths;
    for (const float length : want.at("lengths").to_vector()) lengths.push_back(size_t(length));

    auto start = std::chrono::steady_clock::now();
    const Qwen3 model(directory, 1024);
    const size_t vocab = model.config().vocab;
    engine::cuda::synchronize();
    const auto device = engine::cuda::device_info();
    std::printf("%s on %s, read in %.1f s\n\n", directory.c_str(),
                device ? device->name.c_str() : "the CPU", seconds_since(start));

    // --- Every layer, for one prompt
    {
        Tensor one({1, lengths[0]}, 0.0f);
        std::copy_n(ids.data(), lengths[0], one.data());
        std::vector<Tensor> states;
        (void)model.forward(one, {lengths[0]}, &states);
        double worst = 0.0;
        size_t worst_layer = 0;
        // The reference's last state has been through the final norm; the logits cover it.
        for (size_t l = 0; l + 1 < states.size(); ++l) {
            const std::vector<float> got = states[l].to_vector();
            const std::vector<float> expected = want.at("state." + std::to_string(l)).to_vector();
            double difference = 0.0, square = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                difference += std::pow(double(got[i]) - expected[i], 2);
                square += std::pow(double(expected[i]), 2);
            }
            const double relative = std::sqrt(difference / square);
            if (relative > worst) {
                worst = relative;
                worst_layer = l;
            }
        }
        std::printf("states     every layer within %.1e of its norm (the furthest is %zu)\n", worst,
                    worst_layer);
    }

    // --- The logits after each prompt, and a greedy continuation
    Qwen3::Cache cache = model.make_cache(kBatch);
    size_t same_next = 0, same_text = 0, same_ids = 0;
    double furthest = 0.0, total = 0.0;
    start = std::chrono::steady_clock::now();
    for (size_t from = 0; from < prompts; from += kBatch) {
        const size_t rows = std::min(kBatch, prompts - from);
        std::vector<size_t> slots(rows), at(rows, 0),
            length(lengths.begin() + from, lengths.begin() + from + rows);
        // Not in order, so that a slot is not its row.
        for (size_t r = 0; r < rows; ++r) slots[r] = (r * 3 + 1) % kBatch;
        const size_t seq = *std::max_element(length.begin(), length.end());
        Tensor window({rows, seq}, 0.0f);
        for (size_t r = 0; r < rows; ++r) {
            std::copy_n(std::as_const(ids).data() + (from + r) * widest, length[r],
                        window.data() + r * seq);
        }
        std::vector<float> got = model.forward(window, length, cache, slots, at).to_vector();

        for (size_t r = 0; r < rows; ++r) {
            const float* expected = std::as_const(want.at("logits")).data() + (from + r) * vocab;
            const float* mine = got.data() + r * vocab;
            for (size_t v = 0; v < vocab; ++v) {
                const double off = std::fabs(double(mine[v]) - expected[v]);
                furthest = std::max(furthest, off);
                total += off;
            }
            const size_t next = argmax(expected, vocab);
            if (argmax(mine, vocab) == next) {
                ++same_next;
            } else {
                std::printf("           prompt %zu: %zu where Transformers has %zu, %.4f below\n",
                            from + r, argmax(mine, vocab), next,
                            double(expected[next]) - expected[argmax(mine, vocab)]);
            }
        }

        std::vector<bool> together(rows, true);
        for (size_t step = 0; step < steps; ++step) {
            Tensor next({rows, 1}, 0.0f);
            for (size_t r = 0; r < rows; ++r) {
                const size_t id = argmax(got.data() + r * vocab, vocab);
                const size_t expected =
                    size_t(std::as_const(want.at("greedy")).data()[(from + r) * steps + step]);
                next.data()[r] = static_cast<float>(id);
                if (!together[r]) continue;
                if (id == expected) {
                    ++same_ids;
                } else {
                    together[r] = false;
                    // Where the two part, how far apart the candidates were says whether
                    // it is rounding.
                    std::printf(
                        "           prompt %zu parts at step %zu: %zu for %zu, whose "
                        "logits here are %.5f apart\n",
                        from + r, step, id, expected,
                        double(got[r * vocab + id]) - got[r * vocab + expected]);
                }
            }
            if (step + 1 == steps) break;
            for (size_t r = 0; r < rows; ++r) at[r] = length[r] + step;
            got = model.forward(next, std::vector<size_t>(rows, 1), cache, slots, at).to_vector();
        }
        for (const bool whole : together) same_text += whole;
    }
    std::printf("next id    %zu of %zu prompts\n", same_next, prompts);
    std::printf("logits     %.1e apart at most and %.1e on average, over %zu\n", furthest,
                total / double(prompts * vocab), prompts * vocab);
    std::printf("greedy     %zu of %zu continuations of %zu ids, %.1f s\n", same_text, prompts,
                steps, seconds_since(start));

    // --- Perplexity
    const Tensor& text = want.at("text");
    const size_t windows = text.shape()[0], length = text.shape()[1];
    double mine = 0.0, theirs = 0.0, apart = 0.0;
    start = std::chrono::steady_clock::now();
    for (size_t w = 0; w < windows; ++w) {
        Tensor window({1, length}, 0.0f);
        const float* row = text.data() + w * length;
        std::copy_n(row, length, window.data());
        std::vector<Tensor> states;
        (void)model.forward(window, {length}, &states);
        double nll = 0.0;
        constexpr size_t kAtOnce = 128;
        for (size_t from = 0; from + 1 < length; from += kAtOnce) {
            const size_t count = std::min(kAtOnce, length - 1 - from);
            const std::vector<float> scores =
                model.logits(states.back().slice(0, from, count)).to_vector();
            for (size_t i = 0; i < count; ++i) {
                const float* one = scores.data() + i * vocab;
                const float best = *std::max_element(one, one + vocab);
                double sum = 0.0;
                for (size_t v = 0; v < vocab; ++v) sum += std::exp(one[v] - best);
                nll += std::log(sum) - (one[size_t(row[from + i + 1])] - best);
            }
        }
        nll /= double(length - 1);
        const double expected = std::as_const(want.at("nll")).data()[w];
        mine += nll / double(windows);
        theirs += expected / double(windows);
        apart = std::max(apart, std::fabs(nll - expected));
    }
    std::printf(
        "perplexity %.4f where Transformers has %.4f, over %zu windows of %zu; no window's "
        "loss is further than %.1e; %.1f s\n",
        std::exp(mine), std::exp(theirs), windows, length, apart, seconds_since(start));
    std::printf("\nkernels    %zu launched, %zu failed\n", engine::cuda::kernels_launched(),
                engine::cuda::kernels_failed());
    return same_next == prompts && std::fabs(std::exp(mine) - std::exp(theirs)) < 0.05 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: qwen3_check <model directory> <reference.bin>\n");
        return 2;
    }
    try {
        return run(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
