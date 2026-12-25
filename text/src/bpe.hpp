// Byte-level byte pair encoding.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace forge::text::detail {

struct MergeRule {
  std::int32_t left, right, merged;
  std::uint32_t rank;
};

// The merge rules, indexed by their left token and sorted by their right one.
// There is no hashing: the pairs come from a file, and a file can be written so
// that they all share a hash bucket. A lookup costs O(log n) whatever it says.
class Merges {
 public:
  std::array<std::int32_t, 256> byte_ids{};  // the token of each single byte

  // Replaces the rules. Token ids must be 0 to vocab_size-1. False, and no
  // rules, when a pair occurs twice.
  bool build(std::vector<MergeRule> rules, std::size_t vocab_size);

  // The rule for a pair, or nullptr. comparisons, when given, is increased by
  // the number of rules looked at (for tests).
  const MergeRule* find(std::int32_t left, std::int32_t right,
                        std::size_t* comparisons = nullptr) const;

 private:
  std::vector<MergeRule> rules_;  // by (left, right)
  std::vector<std::size_t>
      first_;  // rules_[first_[l], first_[l + 1]) has left == l
};

// Appends the tokens of one pre-tokenized piece to out. The lowest rank merges
// first, the leftmost pair among equal ranks. O(n log n) in the piece length.
void bpe_encode(const Merges& merges, std::string_view piece,
                std::vector<std::int32_t>& out);

}  // namespace forge::text::detail
