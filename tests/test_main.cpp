#include "test_support.hpp"

#include <cstring>

namespace {

struct Suite {
    const char* name;
    void (*run)();
};

constexpr Suite kSuites[] = {
    {"tensor", run_tensor_tests},
    {"autograd", run_autograd_tests},
    {"nn", run_nn_tests},
    {"conv", run_conv_tests},
    {"transformer", run_transformer_tests},
    {"reference", run_reference_tests},
    {"cuda_indexing", run_cuda_indexing_tests},
    {"cuda_parity", run_cuda_parity_tests},
    {"robustness", run_robustness_tests},
    {"safetensors", run_safetensors_tests},
    {"qwen3", run_qwen3_tests},
};

}  // namespace

// With no arguments, everything runs. With arguments, only the suites named:
// that is what lets ctest give each one its own process and run them in parallel.
int main(int argc, char** argv) {
    std::cout << "====================================================\n";
    std::cout << "  cpp-ai-engine test suite                          \n";
    std::cout << "====================================================\n";

    for (int a = 1; a < argc; ++a) {
        bool known = false;
        for (const Suite& suite : kSuites) known = known || std::strcmp(argv[a], suite.name) == 0;
        if (!known) {
            std::cerr << "unknown suite '" << argv[a] << "'; the suites are:";
            for (const Suite& suite : kSuites) std::cerr << ' ' << suite.name;
            std::cerr << "\n";
            return 2;
        }
    }

    for (const Suite& suite : kSuites) {
        bool wanted = argc == 1;
        for (int a = 1; a < argc; ++a) wanted = wanted || std::strcmp(argv[a], suite.name) == 0;
        if (wanted) suite.run();
    }

    std::cout << "\n====================================================\n";
    if (testing::g_failures == 0) {
        std::cout << "  ALL TESTS PASSED (" << testing::g_checks << " checks)\n";
    } else {
        std::cout << "  " << testing::g_failures << " OF " << testing::g_checks
                  << " CHECKS FAILED\n";
    }
    std::cout << "====================================================\n";

    return testing::g_failures == 0 ? 0 : 1;
}
