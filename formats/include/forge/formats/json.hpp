#pragma once

// Strict RFC 8259 JSON reader for untrusted model files (ADR 0011).
// Not a general JSON library: it only reads, and it rejects what RFC 8259
// leaves to the implementation (duplicate keys, lone surrogates, a byte
// order mark).

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace forge::formats {

// Base of every "this file is bad" error from formats/ and text/.
class ParseError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct JsonLimits {
  // Nesting of arrays and objects. Values above kMaxJsonDepth are a caller
  // error: copying and destroying a JsonValue recurses once per level.
  std::size_t max_depth = 64;
  std::size_t max_bytes = 16u << 20;
};

inline constexpr std::size_t kMaxJsonDepth = 256;

// Immutable tree; objects keep file order.
class JsonValue {
 public:
  enum class Kind { Null, Bool, Number, String, Array, Object };

  JsonValue() = default;  // null

  Kind kind() const;
  // Every as_* throws ParseError on the wrong kind.
  bool as_bool() const;
  // Only numbers written as integers (no fraction, no exponent) that fit in
  // int64. 1.0 and 1e3 throw.
  std::int64_t as_int() const;
  // Throws when the written number is too large for a finite double. A number
  // too small for a double reads as the nearest subnormal or zero.
  double as_double() const;
  const std::string& as_string() const;  // valid UTF-8, may contain NUL
  const std::vector<JsonValue>& as_array() const;
  const std::vector<std::pair<std::string, JsonValue>>& as_object() const;
  // Object only (throws otherwise); nullptr when absent. A binary search:
  // O(log n) comparisons, so lookups in a large object such as a vocabulary
  // are safe in a loop. To visit every member, iterate as_object().
  const JsonValue* find(std::string_view key) const;

 private:
  friend class JsonParser;

  struct Number {
    double real = 0;
    std::int64_t integer = 0;
    bool is_integer = false;
    bool is_finite = true;
  };
  struct Object;  // members plus a key-sorted index

  std::variant<std::monostate, bool, Number, std::string,
               std::vector<JsonValue>, std::shared_ptr<const Object>>
      data_;
};

// Parses exactly one JSON value surrounded by optional whitespace. Throws
// ParseError, with the byte offset in the message, on anything else, and
// std::invalid_argument when limits.max_depth exceeds kMaxJsonDepth.
//
// Memory: the tree is much larger than the text. Peak use measured up to 47
// times the input size (an array of one-digit numbers; arm64, Apple libc++),
// so max_bytes is what bounds memory.
JsonValue parse_json(std::string_view text, const JsonLimits& limits = {});

// Reads a whole regular file. Throws ParseError when the path cannot be
// opened or read, is not a regular file, or is larger than max_bytes.
std::string read_text_file(const std::filesystem::path& path,
                           std::size_t max_bytes);

}  // namespace forge::formats
