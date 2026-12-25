// A reader for the JSON that comes with published weights: a safetensors header and a
// model's config.json. Not part of the engine's API.
//
// It reads the whole grammar, because half a parser is the kind that accepts a file
// and gets it wrong, and nothing beyond it: no comments, no trailing commas, no
// repeated keys. RFC 8259 leaves a repeated key to the reader, and here it is an
// error, since the two entries would be two answers to where a tensor's bytes are.

#ifndef ENGINE_SRC_JSON_HPP
#define ENGINE_SRC_JSON_HPP

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace engine {
namespace json {

class Value {
public:
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Kind kind() const { return kind_; }
    bool is_null() const { return kind_ == Kind::Null; }

    // Each throws std::runtime_error when the value is of another kind.
    bool as_bool() const;
    double as_double() const;
    // A whole number written as one: digits and nothing else. 1e3 and 4.0 are
    // refused, and so is anything over 2^64 - 1, rather than being rounded.
    uint64_t as_uint() const;
    const std::string& as_string() const;
    const std::vector<Value>& as_array() const;
    // In the order the text has them.
    const std::vector<std::pair<std::string, Value>>& as_object() const;

    // The member of that name, or nullptr. Throws if this is not an object.
    const Value* find(const std::string& key) const;

private:
    friend class Parser;

    Kind kind_ = Kind::Null;
    bool bool_ = false;
    std::string text_;  // a string's characters, or a number's digits
    std::vector<Value> items_;
    std::vector<std::pair<std::string, Value>> members_;
};

// Parses one document. Spaces may follow it and nothing else may: a safetensors
// header is padded with them. Throws std::runtime_error saying at which byte.
Value parse(const std::string& text);

}  // namespace json
}  // namespace engine

#endif  // ENGINE_SRC_JSON_HPP
