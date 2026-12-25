// Byte-level byte pair encoding.
#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace forge::text::detail {

struct MergeRule {
  std::uint32_t rank;
  std::int32_t merged;
};

struct Merges {
  std::array<std::int32_t, 256> byte_ids{};  // the token of each single byte
  std::unordered_map<std::uint64_t, MergeRule> rules;

  static std::uint64_t key(std::int32_t left, std::int32_t right) {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left))
            << 32) |
           static_cast<std::uint32_t>(right);
  }
};

// Appends the tokens of one pre-tokenized piece to out. The lowest rank merges
// first, the leftmost pair among equal ranks. O(n log n) in the piece length.
void bpe_encode(const Merges& merges, std::string_view piece,
                std::vector<std::int32_t>& out);

}  // namespace forge::text::detail
