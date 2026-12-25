// The cases that used to go wrong quietly.
//
// Every test here pins a defect that existed, compiled, and passed the rest of
// the suite. They are kept together because they share a shape: the input is
// legal, the engine accepted it, and the answer was wrong, or the process hung
// or died somewhere far from the cause.

#include "test_support.hpp"

#include "engine/data.hpp"
#include "engine/parallel.hpp"
#include "engine/serialize.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>

using namespace testing;

namespace {

// check_throws accepts any std::exception, and std::bad_alloc is one: a loader
// that tries to allocate 32 GB and fails would pass. These cases have to be
// *refused*, so the type matters.
void check_refused(const std::function<void()>& fn, const std::string& what) {
    ++g_checks;
    try {
        fn();
    } catch (const std::runtime_error&) {
        std::cout << "  [ ok ] " << what << "\n";
        return;
    } catch (const std::exception& e) {
        ++g_failures;
        std::cout << "  [FAIL] " << what << " (died instead: " << e.what() << ")\n";
        return;
    }
    ++g_failures;
    std::cout << "  [FAIL] " << what << " (threw nothing)\n";
}

// ---------------------------------------------------------
// Max pooling
// ---------------------------------------------------------

// The gradient of sum(pool(x) * weight), written as naively as possible.
std::vector<float> reference_pool_gradient(const Tensor& x, const nn::Window2d& w,
                                           const std::vector<float>& weight) {
    const size_t N = x.shape()[0], C = x.shape()[1], H = x.shape()[2], W = x.shape()[3];
    const size_t oH = w.out_h(H), oW = w.out_w(W);
    const float* v = x.data();
    std::vector<float> grad(x.size(), 0.0f);
    size_t out = 0;
    for (size_t p = 0; p < N * C; ++p) {
        for (size_t oh = 0; oh < oH; ++oh) {
            for (size_t ow = 0; ow < oW; ++ow, ++out) {
                size_t best = x.size();
                for (size_t i = 0; i < w.kernel_h; ++i) {
                    for (size_t j = 0; j < w.kernel_w; ++j) {
                        const long long h = (long long)(oh * w.stride + i) - (long long)w.padding;
                        const long long k = (long long)(ow * w.stride + j) - (long long)w.padding;
                        if (h < 0 || k < 0 || h >= (long long)H || k >= (long long)W) continue;
                        const size_t at = (p * H + (size_t)h) * W + (size_t)k;
                        if (best == x.size() || v[at] > v[best]) best = at;
                    }
                }
                grad[best] += weight[out];
            }
        }
    }
    return grad;
}

void test_maxpool_routes_gradient() {
    section("robustness: MaxPool2d sends each gradient to the pixel that won");

    engine::manual_seed(7);
    for (const nn::Window2d& w : {nn::Window2d(2, 2, 2, 0), nn::Window2d(3, 3, 2, 1),
                                  nn::Window2d(3, 2, 1, 1), nn::Window2d(2, 3, 3, 0)}) {
        Tensor x = Tensor::randn({2, 3, 9, 8});
        x.set_requires_grad(true);
        nn::MaxPool2d pool(w);
        Tensor y = pool(x);
        Tensor weight = Tensor::randn(y.shape());
        y.backward(weight);

        const std::vector<float> expected = reference_pool_gradient(x, w, weight.to_vector());
        const std::vector<float> actual = x.grad().to_vector();
        float worst = 0.0f;
        for (size_t i = 0; i < expected.size(); ++i) {
            worst = std::max(worst, std::fabs(expected[i] - actual[i]));
        }
        check(worst < 1e-6f, "overlap and padding, " + win_name(w));
    }
}

// The winning position used to be stored as a flat index in a float. Above 2^24
// a float cannot hold every integer, so an odd index rounded to its even
// neighbour: the gradient went to the wrong pixel, and when the winner was the
// last element it was written one past the end of the buffer.
void test_maxpool_above_2_to_24() {
    section("robustness: MaxPool2d above 2^24 elements");

    const size_t H = 4096, W = 4098;
    Tensor x({1, 1, H, W}, 0.0f, true);
    {
        // The bottom-right pixel of every 2x2 window wins, so every winning index
        // in the top half of the buffer is one a float cannot represent.
        float* v = x.data();
        for (size_t h = 1; h < H; h += 2) {
            for (size_t w = 1; w < W; w += 2) v[h * W + w] = 1.0f;
        }
    }
    nn::MaxPool2d pool(2, 2);
    Tensor y = pool(x);
    y.backward(Tensor(y.shape(), 1.0f));

    const Tensor grad = x.grad();
    const float* g = grad.data();
    size_t wrong = 0;
    for (size_t h = 0; h < H; ++h) {
        for (size_t w = 0; w < W; ++w) {
            const float expected = (h % 2 == 1 && w % 2 == 1) ? 1.0f : 0.0f;
            if (g[h * W + w] != expected) ++wrong;
        }
    }
    check(wrong == 0, "every gradient lands on its pixel (" + std::to_string(wrong) + " did not)");
    check(g[x.size() - 1] == 1.0f, "including the very last one");
}

// ---------------------------------------------------------
// Threads
// ---------------------------------------------------------

// Two threads calling into the engine at once used to overwrite each other's
// job in the pool: chunks were lost, and the usual outcome was a hang.
void test_concurrent_callers() {
    section("robustness: several threads can use the engine at once");

    const size_t before = engine::parallel::num_threads();
    engine::parallel::set_num_threads(4);

    engine::manual_seed(21);
    // Large enough for both operations to be split across the pool.
    const Tensor a = Tensor::randn({160, 128});
    const Tensor b = Tensor::randn({128, 160});
    const Tensor big = Tensor::randn({engine::parallel::kElementsPerThread * 3});
    const std::vector<float> product = a.matmul(b).to_vector();
    const std::vector<float> sum = (big + big).to_vector();

    constexpr size_t kCallers = 4;
    constexpr size_t kRounds = 60;
    std::vector<size_t> wrong(kCallers, 0);
    std::vector<std::thread> callers;
    for (size_t t = 0; t < kCallers; ++t) {
        callers.emplace_back([&, t] {
            for (size_t r = 0; r < kRounds; ++r) {
                if (a.matmul(b).to_vector() != product) ++wrong[t];
                if ((big + big).to_vector() != sum) ++wrong[t];
            }
        });
    }
    for (std::thread& caller : callers) caller.join();

    size_t total = 0;
    for (size_t w : wrong) total += w;
    check(total == 0, "four callers get the serial result, bit for bit");

    check_throws(
        [&] {
            engine::parallel::parallel_for(
                8, 1, [](size_t, size_t) { engine::parallel::set_num_threads(2); });
        },
        "resizing the pool from inside a parallel region throws instead of deadlocking");

    engine::parallel::set_num_threads(before);
}

// ---------------------------------------------------------
// The graph
// ---------------------------------------------------------

// topological_sort is iterative because a recursive one exhausts the stack.
// Destroying the graph was still recursive, one node inside the next.
void test_deep_graph_is_destroyed() {
    section("robustness: a very deep graph can be freed");

    Tensor x({1}, std::vector<float>{1.0f}, true);
    {
        Tensor y = x;
        for (size_t i = 0; i < 200000; ++i) y = y * 1.0f;
        y.backward();
    }
    check_close(x.grad().data()[0], 1.0f, "200 000 chained operations, built and freed");
}

// A tensor that requires no gradient may still be needed to compute somebody
// else's. Writing into it after the forward changed the gradient in silence.
void test_in_place_write_is_noticed() {
    section("robustness: writing in place into a value the graph still needs");

    const auto attempt = [](const std::function<Tensor(const Tensor&, const Tensor&)>& op) {
        Tensor w({2, 2}, 3.0f, true);
        Tensor x({2, 2}, 2.0f);
        Tensor loss = op(w, x).sum();
        x.copy_into(Tensor({2, 2}, 100.0f), 0, 0);
        loss.backward();
    };
    check_throws([&] { attempt([](const Tensor& w, const Tensor& x) { return w * x; }); },
                 "multiplication refuses to differentiate through it");
    check_throws([&] { attempt([](const Tensor& w, const Tensor& x) { return w / x; }); },
                 "so does division");
    check_throws([&] { attempt([](const Tensor& w, const Tensor& x) { return w.matmul(x); }); },
                 "and the matrix product");

    // Addition does not need the values, so there is nothing to refuse.
    Tensor w({2, 2}, 3.0f, true);
    Tensor x({2, 2}, 2.0f);
    Tensor loss = (w + x).sum();
    x.copy_into(Tensor({2, 2}, 100.0f), 0, 0);
    loss.backward();
    check_close(w.grad().data()[0], 1.0f, "addition never read them, and still works");
}

// ---------------------------------------------------------
// NaN
// ---------------------------------------------------------

void test_nan_is_not_hidden() {
    section("robustness: a NaN stays visible");

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    const Tensor activated = Tensor({4}, std::vector<float>{nan, -1.0f, 2.0f, -0.0f}).relu();
    check(std::isnan(activated.data()[0]), "relu(NaN) is NaN, not zero");
    check(activated.data()[1] == 0.0f && activated.data()[2] == 2.0f, "the rest is unchanged");
    check(activated.data()[3] == 0.0f, "relu(-0) is a zero");

    // The zero-skip in the product turned 0 * NaN into 0.
    for (size_t rows : {size_t(1), size_t(32)}) {
        const Tensor zeros({rows, 2}, 0.0f);
        const Tensor bad({2, 1}, std::vector<float>{nan, 1.0f});
        const Tensor worse({2, 1}, std::vector<float>{1.0f, inf});
        const std::string label = " with " + std::to_string(rows) + " rows";
        check(std::isnan(zeros.matmul(bad).data()[0]), "0 x NaN is NaN in a product" + label);
        check(std::isnan(zeros.matmul(worse).data()[0]), "0 x infinity is NaN too" + label);
    }

    // Nor from the suites that compare against a tolerance, which a NaN never exceeds.
    check(difference(nan, 1.0f) == inf && difference(1.0f, nan) == inf,
          "a NaN against a number is as far off as it gets");
    check(difference(nan, nan) == 0.0f && difference(inf, inf) == 0.0f,
          "and against itself, equal");
}

// ---------------------------------------------------------
// Sizes
// ---------------------------------------------------------

void test_sizes_cannot_wrap() {
    section("robustness: sizes that overflow are refused");

    const size_t huge = size_t(1) << (sizeof(size_t) * 4 + 1);
    check_throws([&] { (void)Tensor({huge, huge}); }, "a shape whose element count overflows");

    const size_t max = std::numeric_limits<size_t>::max();
    const Tensor t({4, 4}, 1.0f);
    check_throws([&] { (void)t.slice(0, max, 2); }, "slice with a start that wraps");
    check_throws([&] { (void)t.select_rows_window({0}, 1, max, 2); },
                 "select_rows_window likewise");
    Tensor dst({4, 4}, 0.0f);
    check_throws([&] { dst.copy_into(Tensor({2, 4}, 1.0f), 0, max); }, "copy_into likewise");
    check_throws([&] { dst.copy_into_rows(Tensor({4, 2}, 1.0f), 1, {max, 0, 0, 0}); },
                 "copy_into_rows likewise");
    check_throws([&] { dst.scatter_rows(Tensor({1, 2}, 1.0f), 1, {0}, {max}); },
                 "scatter_rows likewise");
}

// ---------------------------------------------------------
// Learning-rate schedules
// ---------------------------------------------------------

void test_warmup_starts_warm() {
    section("robustness: the warm-up covers the first epoch");

    Tensor w({1}, std::vector<float>{0.0f}, true);
    optim::SGD opt({w}, 1.0f);
    optim::WarmupCosineLR schedule(opt, 3, 7, 0.0f);

    // Read before each step(): the rate an epoch actually trains with. Epoch zero
    // used to run at the full base rate, which is what a warm-up exists to avoid.
    const std::vector<float> expected = {0.25f,     0.5f, 0.75f,     1.0f,
                                         0.853553f, 0.5f, 0.146447f, 0.0f};
    for (size_t epoch = 0; epoch < expected.size(); ++epoch) {
        check_close(opt.learning_rate(), expected[epoch], "rate of epoch " + std::to_string(epoch),
                    1e-5f);
        schedule.step();
    }
}

// ---------------------------------------------------------
// Files
// ---------------------------------------------------------

std::string craft_idx(const std::string& path, const std::vector<uint32_t>& header,
                      size_t payload) {
    std::ofstream out(path, std::ios::binary);
    for (uint32_t v : header) {
        for (int shift = 24; shift >= 0; shift -= 8)
            out.put(static_cast<char>((v >> shift) & 0xFF));
    }
    for (size_t i = 0; i < payload; ++i) out.put('\x01');
    return path;
}

void test_idx_headers_are_checked() {
    section("robustness: an IDX header cannot ask for more than the file holds");

    const uint32_t max = 0xFFFFFFFFu;
    const std::string images = craft_idx("hostile_images.idx", {0x803, max, 28, 28}, 16);
    check_refused([&] { (void)engine::data::load_idx_images(images); }, "four billion images");
    craft_idx(images, {0x803, 1, max, max}, 16);
    check_refused([&] { (void)engine::data::load_idx_images(images); }, "one image of 2^64 pixels");
    craft_idx(images, {0x803, 5, 0, 28}, 0);
    check_refused([&] { (void)engine::data::load_idx_images(images); }, "images with no pixels");
    // Found by tests/fuzz_idx.cpp: no samples always fit, and the row buffer was
    // allocated all the same.
    craft_idx(images, {0x803, 0, max, max}, 16);
    check_refused([&] { (void)engine::data::load_idx_images(images); },
                  "zero images of 2^64 pixels");
    const std::string labels = craft_idx("hostile_labels.idx", {0x801, max}, 16);
    check_refused([&] { (void)engine::data::load_idx_labels(labels); }, "four billion labels");

    craft_idx(images, {0x803, 3, 2, 2}, 12);
    check(engine::data::load_idx_images(images).shape() == std::vector<size_t>({3, 1, 2, 2}),
          "an honest header still loads");
    craft_idx(images, {0x803, 60000, 2, 2}, 8);
    check(engine::data::load_idx_images(images, 2).size() == 8,
          "and so do the first samples of a truncated download");
    std::remove(images.c_str());
    std::remove(labels.c_str());
}

void test_checkpoints_are_all_or_nothing() {
    section("robustness: a checkpoint is saved whole and loaded whole");

    using Params = std::vector<std::pair<std::string, Tensor>>;
    const std::string path = "atomic_test.bin";
    engine::save_parameters(Params{{"w", Tensor({2}, 1.0f)}}, path);

    // Something in the way of the temporary file: the save cannot finish.
    std::filesystem::create_directory(path + ".tmp");
    check_refused([&] { engine::save_parameters(Params{{"w", Tensor({2}, 9.0f)}}, path); },
                  "a save that cannot finish says so");
    check_close(engine::load_tensors(path)[0].second.data()[0], 1.0f,
                "and the previous checkpoint is untouched");
    std::filesystem::remove(path + ".tmp");

    engine::save_parameters(Params{{"w", Tensor({2}, 5.0f)}}, path);
    check_close(engine::load_tensors(path)[0].second.data()[0], 5.0f,
                "saving over an existing checkpoint replaces it");
    check(!std::filesystem::exists(path + ".tmp"), "and leaves no temporary behind");

    // Strict loading used to copy as it went and check at the end.
    engine::save_parameters(Params{{"a", Tensor({2}, 7.0f)}, {"extra", Tensor({2}, 7.0f)}}, path);
    Params model = {{"a", Tensor({2}, 0.0f)}};
    check_refused([&] { (void)engine::load_parameters(model, path); },
                  "strict loading rejects a file with an extra parameter");
    check_close(model[0].second.data()[0], 0.0f, "without having half-loaded the model");

    model = {{"a", Tensor({2}, 0.0f)}, {"extra", Tensor({3}, 0.0f)}};
    check_refused([&] { (void)engine::load_parameters(model, path, false); },
                  "a shape mismatch in the second parameter is rejected");
    check_close(model[0].second.data()[0], 0.0f, "and the first one was not written either");
    std::remove(path.c_str());
}

// ---------------------------------------------------------
// The host buffer pool
// ---------------------------------------------------------

// The pool had a cap and no eviction. A program whose shapes vary filled it with
// sizes nobody would ask for again, and from then on it recycled nothing.
void test_pool_evicts_dead_sizes() {
    section("robustness: the buffer pool forgets sizes nobody asks for");

    const size_t megabyte = (size_t(1) << 20) / sizeof(float);
    for (size_t i = 0; i < 160; ++i) (void)Tensor({megabyte + i}, 1.0f).to_vector();

    const engine::BufferPoolStats before = engine::buffer_pool_stats();
    for (size_t i = 0; i < 10; ++i) (void)Tensor({megabyte * 4}, 1.0f).to_vector();
    const engine::BufferPoolStats after = engine::buffer_pool_stats();

    check(after.recycled - before.recycled >= 9,
          "a repeated shape is recycled even when it is full");
    check(after.bytes_held <= (size_t(128) << 20), "and the cap still holds");
}

}  // namespace

void run_robustness_tests() {
    test_maxpool_routes_gradient();
    test_warmup_starts_warm();
    test_nan_is_not_hidden();
    test_sizes_cannot_wrap();
    test_idx_headers_are_checked();
    test_checkpoints_are_all_or_nothing();
    test_in_place_write_is_noticed();
    test_pool_evicts_dead_sizes();
    test_maxpool_above_2_to_24();
    test_deep_graph_is_destroyed();
    test_concurrent_callers();
}
