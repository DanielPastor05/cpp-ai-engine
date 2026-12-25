// Reading the weight files other people publish.
//
// The files here are written byte by byte rather than taken from a library, for the
// same reason the CPPAIENG tests are: what is being checked is what the reader does
// with bytes, and most of the cases are bytes no library would write.

#include "test_support.hpp"

#include "engine/safetensors.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace testing;

namespace {

constexpr const char* kPath = "test_case.safetensors";

// A file is an eight-byte length, that many bytes of JSON, and the data.
void write_file(const std::string& header, const std::string& data,
                uint64_t claimed_length = UINT64_MAX) {
    const uint64_t length = claimed_length == UINT64_MAX ? header.size() : claimed_length;
    std::ofstream out(kPath, std::ios::binary | std::ios::trunc);
    for (int b = 0; b < 8; ++b) out.put(static_cast<char>((length >> (8 * b)) & 0xFF));
    out << header << data;
}

template <typename T>
std::string bytes_of(const std::vector<T>& values) {
    std::string out(values.size() * sizeof(T), '\0');
    std::memcpy(&out[0], values.data(), out.size());
    return out;
}

void rejects(const std::string& header, const std::string& data, const std::string& what,
             uint64_t claimed_length = UINT64_MAX) {
    write_file(header, data, claimed_length);
    check_throws([] { engine::SafeTensors file(kPath); }, what);
}

void test_reads_f32() {
    section("Safetensors: float32");
    write_file(R"({"__metadata__":{"format":"pt"},)"
               R"("w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
               R"("b":{"dtype":"F32","shape":[2],"data_offsets":[24,32]}}  )",
               bytes_of<float>({1, 2, 3, 4, 5, 6, -7, 8.5f}));
    const engine::SafeTensors file(kPath);

    check(file.names() == std::vector<std::string>({"b", "w"}),
          "the metadata entry is not a tensor, and the names come sorted");
    check(file.shape("w") == std::vector<size_t>({2, 3}), "the shape is the file's");

    const Tensor w = file.read("w");
    check(w.shape() == std::vector<size_t>({2, 3}) &&
              w.to_vector() == std::vector<float>({1, 2, 3, 4, 5, 6}),
          "a tensor holds the values at its own offsets");
    check(!w.requires_grad(), "what comes out of a file is not a trainable parameter");
    check(file.read("b").to_vector() == std::vector<float>({-7, 8.5f}),
          "and so does the one after it");
    check_throws([&] { file.read("absent"); }, "a name the file does not have is an error");
}

void test_widens_halves() {
    section("Safetensors: the two sixteen-bit formats");
    // bfloat16 is the top half of a float32, so the conversion is exact.
    //   0x3FC0 = 1.5   0xC000 = -2   0x7F80 = inf   0x0001 = the smallest subnormal
    write_file(R"({"w":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}})",
               bytes_of<uint16_t>({0x3FC0, 0xC000, 0x7F80, 0x0001}));
    std::vector<float> got = engine::SafeTensors(kPath).read("w").to_vector();
    check(got[0] == 1.5f && got[1] == -2.0f && std::isinf(got[2]) && got[2] > 0,
          "bfloat16 widens exactly");
    check(got[3] > 0.0f && got[3] == std::ldexp(1.0f, -133), "including a subnormal");

    // IEEE binary16: 0x3E00 = 1.5, 0xC000 = -2, 0x7C00 = inf, 0x0001 = 2^-24,
    // 0x03FF = the largest subnormal, 0x7BFF = 65504, 0x8000 = -0.
    write_file(R"({"w":{"dtype":"F16","shape":[7],"data_offsets":[0,14]}})",
               bytes_of<uint16_t>({0x3E00, 0xC000, 0x7C00, 0x0001, 0x03FF, 0x7BFF, 0x8000}));
    got = engine::SafeTensors(kPath).read("w").to_vector();
    check(got[0] == 1.5f && got[1] == -2.0f && std::isinf(got[2]) && got[5] == 65504.0f,
          "float16 widens exactly");
    check(got[3] == std::ldexp(1.0f, -24) && got[4] == 1023.0f * std::ldexp(1.0f, -24),
          "including its subnormals");
    check(got[6] == 0.0f && std::signbit(got[6]), "and the sign of a zero");
}

void test_refuses_what_it_cannot_represent() {
    section("Safetensors: a dtype this engine has no tensor for");
    write_file(R"({"ids":{"dtype":"I64","shape":[1],"data_offsets":[0,8]},)"
               R"("w":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}})",
               bytes_of<int64_t>({5}) + bytes_of<float>({3}));
    const engine::SafeTensors file(kPath);
    check(file.read("w").data()[0] == 3.0f, "does not stop the other tensors being read");
    check_throws([&] { file.read("ids"); }, "and is refused rather than converted");
}

void test_refuses_bad_files() {
    section("Safetensors: files that do not add up");
    const std::string four = bytes_of<float>({1, 2, 3, 4});

    rejects("", "", "a header length that is past the end of the file", 1u << 20);
    rejects(R"({})", "", "a header length near 2^64", UINT64_MAX - 1);
    rejects("", "", "an empty header", 0);
    rejects(R"([1,2])", "", "a header that is not an object");
    rejects(R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]})", four,
            "a header that stops in the middle");
    rejects(R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}} x)", four,
            "something after the header's closing brace");
    rejects(R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},)"
            R"("w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})",
            four, "the same name twice");
    rejects(R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,20]}})", four + "abcd",
            "offsets that hold more than the shape");
    rejects(R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[4,20]}})", four,
            "offsets past the end of the data");
    rejects(R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[16,0]}})", four,
            "offsets the wrong way round");
    rejects(R"({"w":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}})", "",
            "a shape whose element count wraps round to zero");
    rejects(R"({"w":{"dtype":"F32","shape":[-4],"data_offsets":[0,16]}})", four,
            "a negative dimension");
    rejects(R"({"w":{"dtype":"F32","shape":[4.5],"data_offsets":[0,18]}})", four + "ab",
            "a dimension that is not a whole number");
    rejects(R"({"w":{"dtype":"F32","shape":[4]}})", four, "an entry with no offsets");
    rejects(R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},)"
            R"("v":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}})",
            four, "two tensors over the same bytes");
    rejects(std::string(5000, '['), "", "a header nested deeper than any real one");
    check_throws([] { engine::SafeTensors file("no_such_file.safetensors"); },
                 "a file that is not there");
}

void test_names_with_escapes() {
    section("Safetensors: names are JSON strings");
    write_file("{\"a\\\"\\u00e9\\n\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]}}",
               bytes_of<float>({2}));
    const engine::SafeTensors file(kPath);
    check(file.names() == std::vector<std::string>({"a\"\xC3\xA9\n"}), "escapes are decoded");
    check(file.read("a\"\xC3\xA9\n").to_vector() == std::vector<float>({2}),
          "and a tensor with no dimensions holds one value");
}

}  // namespace

void run_safetensors_tests() {
    test_reads_f32();
    test_widens_halves();
    test_refuses_what_it_cannot_represent();
    test_refuses_bad_files();
    test_names_with_escapes();
    std::remove(kPath);
}
