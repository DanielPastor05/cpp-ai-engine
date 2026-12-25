// libFuzzer target for the safetensors reader, and through it for the JSON parser.
//
// Same contract as tests/fuzz_serialize.cpp: a malformed file has to throw. This is the
// format of the files people download from strangers, and its header is a length the
// file chose followed by a JSON document of nested objects, sizes and offsets.
//
//   clang++ -std=c++17 -g -O1 -fsanitize=fuzzer,address,undefined \
//       -Iinclude tests/fuzz_safetensors.cpp src/*.cpp -o fuzz_safetensors
//   ./fuzz_safetensors -max_total_time=30 -rss_limit_mb=1024 corpus_safetensors/

#include "engine/safetensors.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size > 64 * 1024) return 0;

    const std::string path = "fuzz_case.safetensors";
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out) return 0;
        out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    }

    // Rejecting the file is the documented outcome, not a finding. bad_alloc is a
    // finding: it means the header was believed.
    try {
        const engine::SafeTensors file(path);
        for (const std::string& name : file.names()) {
            try {
                (void)file.read(name);
            } catch (const std::logic_error&) {
            } catch (const std::runtime_error&) {
            }
        }
    } catch (const std::logic_error&) {
    } catch (const std::runtime_error&) {
    }

    std::remove(path.c_str());
    return 0;
}
