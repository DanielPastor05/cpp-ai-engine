#ifndef ENGINE_SAFETENSORS_HPP
#define ENGINE_SAFETENSORS_HPP

#include "engine/tensor.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace engine {

// ---------------------------------------------------------
// safetensors, the format published weights come in
//
//   header length   uint64, little-endian
//   header          that many bytes of JSON: a name for each tensor, and its dtype,
//                   its shape and the two offsets of its bytes within the data
//   data
//
// Opening a file reads and checks the header and nothing else. A checkpoint is
// larger than the memory a loader wants to hold twice, so each tensor is read when
// it is asked for, and the caller can put one where it belongs before the next.
//
// The engine stores float32 and nothing else. BF16 and F16 are widened, exactly;
// every other dtype is refused by read() and does not stop the file being opened.
// ---------------------------------------------------------
class SafeTensors {
public:
    // Throws std::runtime_error when the file is missing or does not add up: a
    // header longer than the file, offsets that disagree with a shape, two tensors
    // over the same bytes.
    explicit SafeTensors(const std::string& path);

    // Sorted.
    std::vector<std::string> names() const;
    bool contains(const std::string& name) const { return entries_.count(name) != 0; }
    const std::vector<size_t>& shape(const std::string& name) const;

    // The tensor as float32, with no gradient. One with no dimensions comes back
    // with a single one of length 1, which is this engine's scalar.
    Tensor read(const std::string& name) const;

private:
    struct Entry {
        std::string dtype;
        std::vector<size_t> shape;
        uint64_t begin = 0;  // from the start of the data
        uint64_t end = 0;
    };

    const Entry& entry(const std::string& name) const;

    std::string path_;
    uint64_t data_start_ = 0;
    std::map<std::string, Entry> entries_;
};

}  // namespace engine

#endif  // ENGINE_SAFETENSORS_HPP
