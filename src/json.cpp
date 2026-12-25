#include "json.hpp"

#include <cstdlib>
#include <set>
#include <stdexcept>

namespace engine {
namespace json {

namespace {

// Deeper than any config or header, and shallow enough that a file of nothing but
// brackets is an error rather than a stack overflow.
constexpr int kMaxDepth = 64;

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

void append_utf8(std::string& out, uint32_t code) {
    if (code < 0x80) {
        out += static_cast<char>(code);
    } else if (code < 0x800) {
        out += static_cast<char>(0xC0 | (code >> 6));
        out += static_cast<char>(0x80 | (code & 0x3F));
    } else if (code < 0x10000) {
        out += static_cast<char>(0xE0 | (code >> 12));
        out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (code & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (code >> 18));
        out += static_cast<char>(0x80 | ((code >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((code >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (code & 0x3F));
    }
}

[[noreturn]] void wrong_kind(const char* wanted) {
    throw std::runtime_error(std::string("JSON: expected ") + wanted + ".");
}

}  // namespace

class Parser {
public:
    explicit Parser(const std::string& text) : text_(text) {}

    Value document() {
        Value value = parse_value(0);
        skip_space();
        if (at_ != text_.size()) fail("something after the end of the document");
        return value;
    }

private:
    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("JSON: " + what + " at byte " + std::to_string(at_) + ".");
    }

    // '\0' at the end, which no rule below accepts.
    char peek() const { return at_ < text_.size() ? text_[at_] : '\0'; }

    void skip_space() {
        while (at_ < text_.size() && (text_[at_] == ' ' || text_[at_] == '\n' ||
                                      text_[at_] == '\r' || text_[at_] == '\t')) {
            ++at_;
        }
    }

    void expect(char c) {
        if (peek() != c || at_ >= text_.size()) fail(std::string("expected '") + c + "'");
        ++at_;
    }

    void expect_word(const char* word) {
        for (const char* c = word; *c != '\0'; ++c) expect(*c);
    }

    Value parse_value(int depth) {
        if (depth > kMaxDepth) fail("nested too deeply");
        skip_space();
        Value value;
        switch (peek()) {
            case '{':
                parse_object(value, depth);
                break;
            case '[':
                parse_array(value, depth);
                break;
            case '"':
                value.kind_ = Value::Kind::String;
                value.text_ = parse_string();
                break;
            case 't':
                expect_word("true");
                value.kind_ = Value::Kind::Bool;
                value.bool_ = true;
                break;
            case 'f':
                expect_word("false");
                value.kind_ = Value::Kind::Bool;
                break;
            case 'n':
                expect_word("null");
                break;
            default:
                value.kind_ = Value::Kind::Number;
                value.text_ = parse_number();
        }
        return value;
    }

    void parse_object(Value& value, int depth) {
        value.kind_ = Value::Kind::Object;
        expect('{');
        skip_space();
        if (peek() == '}') {
            ++at_;
            return;
        }
        std::set<std::string> seen;
        for (;;) {
            skip_space();
            std::string key = parse_string();
            if (!seen.insert(key).second) fail("the key '" + key + "' for a second time");
            skip_space();
            expect(':');
            Value member = parse_value(depth + 1);
            value.members_.emplace_back(std::move(key), std::move(member));
            skip_space();
            if (peek() == '}') {
                ++at_;
                return;
            }
            expect(',');
        }
    }

    void parse_array(Value& value, int depth) {
        value.kind_ = Value::Kind::Array;
        expect('[');
        skip_space();
        if (peek() == ']') {
            ++at_;
            return;
        }
        for (;;) {
            value.items_.push_back(parse_value(depth + 1));
            skip_space();
            if (peek() == ']') {
                ++at_;
                return;
            }
            expect(',');
        }
    }

    std::string parse_number() {
        const size_t start = at_;
        if (peek() == '-') ++at_;
        if (peek() == '0') {
            ++at_;
        } else {
            digits();
        }
        if (peek() == '.') {
            ++at_;
            digits();
        }
        if (peek() == 'e' || peek() == 'E') {
            ++at_;
            if (peek() == '+' || peek() == '-') ++at_;
            digits();
        }
        return text_.substr(start, at_ - start);
    }

    void digits() {
        if (!is_digit(peek())) fail("expected a value");
        while (is_digit(peek())) ++at_;
    }

    uint32_t hex4() {
        uint32_t code = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = peek();
            uint32_t digit = 0;
            if (is_digit(c)) {
                digit = static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                digit = static_cast<uint32_t>(c - 'a') + 10;
            } else if (c >= 'A' && c <= 'F') {
                digit = static_cast<uint32_t>(c - 'A') + 10;
            } else {
                fail("expected four hexadecimal digits");
            }
            code = code * 16 + digit;
            ++at_;
        }
        return code;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        for (;;) {
            if (at_ >= text_.size()) fail("a string that does not end");
            const char c = text_[at_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) fail("a control character in a string");
            if (c != '\\') {
                out += c;
                continue;
            }
            const char escape = peek();
            ++at_;
            switch (escape) {
                case '"':
                    out += '"';
                    break;
                case '\\':
                    out += '\\';
                    break;
                case '/':
                    out += '/';
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u': {
                    uint32_t code = hex4();
                    // Above the first 65 536 a character is written as two escapes.
                    if (code >= 0xD800 && code < 0xDC00) {
                        expect('\\');
                        expect('u');
                        const uint32_t low = hex4();
                        if (low < 0xDC00 || low > 0xDFFF) fail("half a surrogate pair");
                        code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    } else if (code >= 0xDC00 && code < 0xE000) {
                        fail("half a surrogate pair");
                    }
                    append_utf8(out, code);
                    break;
                }
                default:
                    fail("an escape JSON does not have");
            }
        }
    }

    const std::string& text_;
    size_t at_ = 0;
};

bool Value::as_bool() const {
    if (kind_ != Kind::Bool) wrong_kind("true or false");
    return bool_;
}

double Value::as_double() const {
    if (kind_ != Kind::Number) wrong_kind("a number");
    return std::strtod(text_.c_str(), nullptr);
}

uint64_t Value::as_uint() const {
    if (kind_ != Kind::Number) wrong_kind("a number");
    uint64_t value = 0;
    for (const char c : text_) {
        if (!is_digit(c)) wrong_kind("a whole number");
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (value > (UINT64_MAX - digit) / 10) wrong_kind("a number below 2^64");
        value = value * 10 + digit;
    }
    return value;
}

const std::string& Value::as_string() const {
    if (kind_ != Kind::String) wrong_kind("a string");
    return text_;
}

const std::vector<Value>& Value::as_array() const {
    if (kind_ != Kind::Array) wrong_kind("an array");
    return items_;
}

const std::vector<std::pair<std::string, Value>>& Value::as_object() const {
    if (kind_ != Kind::Object) wrong_kind("an object");
    return members_;
}

const Value* Value::find(const std::string& key) const {
    for (const auto& member : as_object()) {
        if (member.first == key) return &member.second;
    }
    return nullptr;
}

Value parse(const std::string& text) {
    return Parser(text).document();
}

}  // namespace json
}  // namespace engine
