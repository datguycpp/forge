// Unicode support for the tokenizer: UTF-8, character classes and NFC, all as
// the reference tokenizer library behaves (ADR 0012).
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace forge::text::detail {

inline constexpr char32_t kReplacement = 0xFFFD;

struct Decoded {
  char32_t cp;        // kReplacement unless status is Valid
  std::size_t bytes;  // bytes consumed, at least 1
  enum Status { Valid, Invalid, Incomplete } status;
};

// Decodes the sequence that starts at s[pos] (pos < s.size()). An ill-formed
// sequence consumes its maximal subpart, as Python's "replace" handler and
// Rust's from_utf8_lossy do. Incomplete: a valid prefix that the end of s cuts.
Decoded decode_utf8(std::string_view s, std::size_t pos);

void append_utf8(std::string& out, char32_t cp);

// s with every ill-formed maximal subpart replaced by U+FFFD.
std::string to_valid_utf8(std::string_view s);

bool is_letter(char32_t c);  // \p{L}
bool is_number(char32_t c);  // \p{N}
bool is_space(char32_t c);   // \s

// Normalization Form C of valid UTF-8.
std::string nfc(std::string_view s);

}  // namespace forge::text::detail
