#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "forge/formats/json.hpp"

namespace forge::testing {

inline std::string data_file(const char* name) {
  return formats::read_text_file(
      std::string(FORGE_TOKENIZER_DATA_DIR) + "/" + name, 4u << 20);
}

inline formats::JsonValue data_json(const char* name) {
  return formats::parse_json(data_file(name));
}

// The sweeps over every code point and the megabyte inputs take half a minute
// each under ASan, so sanitizer builds check a sample and smaller inputs.
#ifdef FORGE_SANITIZED
inline constexpr bool kSanitized = true;
#else
inline constexpr bool kSanitized = false;
#endif

inline std::vector<char32_t> all_code_points() {
  std::vector<char32_t> out;
  for (char32_t c = 0; c <= 0x10FFFF; ++c) {
    if (c < 0xD800 || c > 0xDFFF) out.push_back(c);
  }
  return out;
}

// Edges of the reference's tables and a spread (make_tokenizer_fixture.py).
inline std::vector<char32_t> sample_code_points() {
  std::vector<char32_t> out;
  const formats::JsonValue file = data_json("unicode_digests.json");
  for (const auto& c : file.find("sample")->as_array()) {
    out.push_back(static_cast<char32_t>(c.as_int()));
  }
  return out;
}

// FNV-1a over chunks, each closed by a zero byte
// (tools/make_tokenizer_fixture.py).
class Digest {
 public:
  void add(std::string_view chunk) {
    for (const char c : chunk) byte(static_cast<unsigned char>(c));
    byte(0);
  }
  std::string hex() const {
    static const char* const kDigits = "0123456789abcdef";
    std::string out(16, '0');
    for (int i = 0; i < 16; ++i) out[i] = kDigits[(h_ >> (60 - 4 * i)) & 0xF];
    return out;
  }

 private:
  void byte(unsigned char b) { h_ = (h_ ^ b) * 0x100000001B3ull; }
  std::uint64_t h_ = 0xCBF29CE484222325ull;
};

}  // namespace forge::testing
