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
