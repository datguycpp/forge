#include "bpe.hpp"

#include <cstddef>
#include <queue>
#include <tuple>

namespace forge::text::detail {
namespace {

struct Symbol {
  std::int32_t id;  // -1 once merged into its left neighbour
  std::size_t prev, next;
};

struct Candidate {
  std::uint32_t rank;
  std::size_t position;
  std::int32_t left, right, merged;

  // std::priority_queue keeps the greatest on top.
  bool operator<(const Candidate& o) const {
    return std::tie(o.rank, o.position) < std::tie(rank, position);
  }
};

}  // namespace

void bpe_encode(const Merges& merges, std::string_view piece,
                std::vector<std::int32_t>& out) {
  const std::size_t n = piece.size();
  if (n == 0) return;
  if (n == 1) {
    out.push_back(merges.byte_ids[static_cast<unsigned char>(piece[0])]);
    return;
  }
  std::vector<Symbol> symbols(n);
  for (std::size_t i = 0; i < n; ++i) {
    symbols[i] = {merges.byte_ids[static_cast<unsigned char>(piece[i])], i - 1,
                  i + 1};
  }

  std::priority_queue<Candidate> queue;
  const auto consider = [&](std::size_t i) {  // the pair that starts at i
    const std::size_t j = symbols[i].next;
    if (j >= n) return;
    const auto it =
        merges.rules.find(Merges::key(symbols[i].id, symbols[j].id));
    if (it != merges.rules.end()) {
      queue.push({it->second.rank, i, symbols[i].id, symbols[j].id,
                  it->second.merged});
    }
  };
  for (std::size_t i = 0; i + 1 < n; ++i) consider(i);

  while (!queue.empty()) {
    const Candidate c = queue.top();
    queue.pop();
    Symbol& left = symbols[c.position];
    // Stale: one of the two has merged since the pair was queued.
    if (left.id != c.left || left.next >= n || symbols[left.next].id != c.right)
      continue;
    const std::size_t gone = left.next;
    left.id = c.merged;
    left.next = symbols[gone].next;
    symbols[gone].id = -1;
    if (left.next < n) symbols[left.next].prev = c.position;
    if (c.position != 0) consider(left.prev);
    consider(c.position);
  }
  for (std::size_t i = 0; i < n; i = symbols[i].next)
    out.push_back(symbols[i].id);
}

}  // namespace forge::text::detail
