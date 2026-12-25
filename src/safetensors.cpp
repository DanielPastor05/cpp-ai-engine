#include "engine/safetensors.hpp"

#include "engine/parallel.hpp"
#include "json.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace engine {

namespace {

// The format's own limit. A header is read into memory whole, and a file can be
// large enough to make its own length no limit at all.
constexpr uint64_t kMaxHeader = uint64_t{100} * 1000 * 1000;

// Bytes per element, or 0 for a dtype this has not heard of. Every dtype the format
// has is here and not only the ones read() takes, so that a file holding, say, a
// table of int64 can be opened and checked for the tensors around it.
uint64_t dtype_size(const std::string& dtype) {
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
    return 0;
}

float from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// The top half of a float32 is all a bfloat16 is.
float widen_bf16(uint16_t half) {
    return from_bits(static_cast<uint32_t>(half) << 16);
}

float widen_f16(uint16_t half) {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
    const uint32_t exponent = (half >> 10) & 0x1Fu;
    const uint32_t mantissa = half & 0x3FFu;
    if (exponent == 0) {
        // Zero, or a subnormal: the mantissa in units of 2^-24, which float32 holds
        // as an ordinary number.
        const float magnitude = static_cast<float>(mantissa) * from_bits(0x33800000u);
        return sign != 0 ? -magnitude : magnitude;
    }
    if (exponent == 0x1F) return from_bits(sign | 0x7F800000u | (mantissa << 13));
    return from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13));
}

template <float (*Widen)(uint16_t)>
void widen_all(const std::vector<uint16_t>& halves, float* out) {
    parallel::parallel_for(halves.size(), parallel::kElementsPerThread,
                           [&](size_t from, size_t to) {
                               for (size_t i = from; i < to; ++i) out[i] = Widen(halves[i]);
                           });
}

}  // namespace

SafeTensors::SafeTensors(const std::string& path) : path_(path) {
    const auto refuse = [&](const std::string& why) {
        throw std::runtime_error("'" + path + "' is not a usable safetensors file: " + why + ".");
    };

    std::error_code error;
    const uint64_t file_size = std::filesystem::file_size(path, error);
    std::ifstream in(path, std::ios::binary);
    if (error || !in) throw std::runtime_error("Could not open: " + path);

    unsigned char length_bytes[8] = {};
    in.read(reinterpret_cast<char*>(length_bytes), sizeof(length_bytes));
    if (!in) refuse("it is shorter than the length it starts with");
    uint64_t header_length = 0;
    for (int b = 7; b >= 0; --b) header_length = (header_length << 8) | length_bytes[b];

    // Against what is in the file before anything is allocated for it.
    if (header_length > file_size - 8) refuse("its header is longer than the file");
    if (header_length > kMaxHeader) refuse("its header is over 100 MB");

    std::string header(static_cast<size_t>(header_length), '\0');
    in.read(&header[0], static_cast<std::streamsize>(header.size()));
    if (!in) refuse("its header could not be read");
    data_start_ = 8 + header_length;
    const uint64_t data_size = file_size - data_start_;

    try {
        const json::Value document = json::parse(header);
        for (const auto& member : document.as_object()) {
            if (member.first == "__metadata__") continue;
            const auto field = [&](const char* name) -> const json::Value& {
                const json::Value* found = member.second.find(name);
                if (found == nullptr) refuse("'" + member.first + "' has no " + name);
                return *found;
            };

            Entry entry;
            entry.dtype = field("dtype").as_string();
            const uint64_t element = dtype_size(entry.dtype);
            if (element == 0) refuse("'" + member.first + "' has dtype " + entry.dtype);

            // Multiplied against the room there is, so that two dimensions of 2^32
            // are too many rather than none.
            uint64_t bytes = element;
            for (const json::Value& dimension : field("shape").as_array()) {
                const uint64_t length = dimension.as_uint();
                if (length != 0 && bytes > data_size / length) {
                    refuse("'" + member.first + "' has a shape larger than the file");
                }
                bytes *= length;
                entry.shape.push_back(static_cast<size_t>(length));
            }

            const std::vector<json::Value>& offsets = field("data_offsets").as_array();
            if (offsets.size() != 2) refuse("'" + member.first + "' does not have two offsets");
            entry.begin = offsets[0].as_uint();
            entry.end = offsets[1].as_uint();
            if (entry.begin > entry.end || entry.end > data_size) {
                refuse("'" + member.first + "' has offsets outside the data");
            }
            if (entry.end - entry.begin != bytes) {
                refuse("'" + member.first + "' has offsets that disagree with its shape");
            }
            entries_.emplace(member.first, std::move(entry));
        }
    } catch (const std::runtime_error& e) {
        const std::string why = e.what();
        if (why.compare(0, 5, "JSON:") != 0) throw;
        refuse(why);
    }

    std::vector<const Entry*> by_offset;
    for (const auto& named : entries_) {
        if (named.second.begin != named.second.end) by_offset.push_back(&named.second);
    }
    std::sort(by_offset.begin(), by_offset.end(),
              [](const Entry* a, const Entry* b) { return a->begin < b->begin; });
    for (size_t i = 1; i < by_offset.size(); ++i) {
        if (by_offset[i]->begin < by_offset[i - 1]->end) refuse("two tensors share bytes");
    }
}

std::vector<std::string> SafeTensors::names() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& named : entries_) out.push_back(named.first);
    return out;
}

const SafeTensors::Entry& SafeTensors::entry(const std::string& name) const {
    const auto found = entries_.find(name);
    if (found == entries_.end()) {
        throw std::runtime_error("'" + path_ + "' has no tensor called '" + name + "'.");
    }
    return found->second;
}

const std::vector<size_t>& SafeTensors::shape(const std::string& name) const {
    return entry(name).shape;
}

Tensor SafeTensors::read(const std::string& name) const {
    const Entry& wanted = entry(name);
    if (wanted.dtype != "F32" && wanted.dtype != "BF16" && wanted.dtype != "F16") {
        throw std::runtime_error("'" + name + "' is " + wanted.dtype +
                                 ", and this engine reads F32, BF16 and F16.");
    }

    // The same refusal as the CPPAIENG reader's, for the same reason.
    const uint16_t probe = 1;
    unsigned char first;
    std::memcpy(&first, &probe, 1);
    if (first != 1) {
        throw std::runtime_error("safetensors is little-endian and this machine is not.");
    }

    std::ifstream in(path_, std::ios::binary);
    in.seekg(static_cast<std::streamoff>(data_start_ + wanted.begin));
    const auto fill = [&](void* to, uint64_t bytes) {
        in.read(static_cast<char*>(to), static_cast<std::streamsize>(bytes));
        if (!in) throw std::runtime_error("Could not read '" + name + "' from " + path_ + ".");
    };

    Tensor out(wanted.shape.empty() ? std::vector<size_t>{1} : wanted.shape, 0.0f, false);
    const uint64_t bytes = wanted.end - wanted.begin;
    if (bytes == 0) return out;
    if (wanted.dtype == "F32") {
        fill(out.data(), bytes);
        return out;
    }
    std::vector<uint16_t> halves(static_cast<size_t>(bytes / 2));
    fill(halves.data(), bytes);
    if (wanted.dtype == "BF16") {
        widen_all<widen_bf16>(halves, out.data());
    } else {
        widen_all<widen_f16>(halves, out.data());
    }
    return out;
}

}  // namespace engine
