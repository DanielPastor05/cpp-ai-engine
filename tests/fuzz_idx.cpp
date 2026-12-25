// libFuzzer target for the IDX loaders, the engine's other file format.
//
// Same contract as tests/fuzz_serialize.cpp: a malformed file has to throw, and
// what is being looked for is a crash, a sanitiser report or an allocation the
// file does not justify. A header is sixteen bytes and declares three sizes; the
// loader used to believe them.
//
//   clang++ -std=c++17 -g -O1 -fsanitize=fuzzer,address,undefined \
//       -Iinclude tests/fuzz_idx.cpp src/*.cpp -o fuzz_idx
//   ./fuzz_idx -max_total_time=30 -rss_limit_mb=1024 corpus_idx/

#include "engine/data.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size > 64 * 1024) return 0;

    const std::string path = "fuzz_case.idx";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) return 0;
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    }

    // Rejecting the file is the documented outcome, not a finding. bad_alloc is a
    // finding: it means the header was believed.
    try {
        (void)engine::data::load_idx_images(path);
    } catch (const std::runtime_error&) {
    }
    try {
        (void)engine::data::load_idx_labels(path);
    } catch (const std::runtime_error&) {
    }

    std::remove(path.c_str());
    return 0;
}
