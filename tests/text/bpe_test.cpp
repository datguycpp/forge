#include "bpe.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include "test_util.hpp"

namespace {

using forge::text::detail::bpe_encode;
using forge::text::detail::MergeRule;
using forge::text::detail::Merges;

// Token b is byte b; merge results count up from 256.
struct Model {
  std::vector<MergeRule> rules;
  std::int32_t next = 256;

  std::int32_t add(std::int32_t left, std::int32_t right) {
    rules.push_back(
        {left, right, next, static_cast<std::uint32_t>(next - 256)});
    return next++;
  }
  std::vector<std::int32_t> encode(const std::string& s) const {
    Merges merges;
    for (int b = 0; b < 256; ++b) merges.byte_ids[b] = b;
    EXPECT_TRUE(merges.build(rules, static_cast<std::size_t>(next)));
    std::vector<std::int32_t> out;
    bpe_encode(merges, s, out);
    return out;
  }
};

using V = std::vector<std::int32_t>;

TEST(Bpe, EqualRanksMergeLeftmostFirst) {
  Model m;
  const auto aa = m.add('a', 'a');
  EXPECT_EQ(m.encode("aaa"), (V{aa, 'a'}));
  EXPECT_EQ(m.encode("aaaaa"), (V{aa, aa, 'a'}));
}

TEST(Bpe, LowerRankWinsOverPosition) {
  Model m;
  const auto bc = m.add('b', 'c');
  const auto ab = m.add('a', 'b');
  EXPECT_EQ(m.encode("abc"), (V{'a', bc}));
  EXPECT_EQ(m.encode("abab"), (V{ab, ab}));
}

TEST(Bpe, AMergeCanEnableAnEarlierRank) {
  Model m;
  const auto bc = m.add('b', 'c');
  const auto abc = m.add('a', bc);
  EXPECT_EQ(m.encode("abcabc"), (V{abc, abc}));
}

TEST(Bpe, EmptyAndSingle) {
  const Model m;
  EXPECT_TRUE(m.encode("").empty());
  EXPECT_EQ(m.encode("x"), (V{'x'}));
}

TEST(Bpe, RepeatedPairIsRefused) {
  Merges m;
  EXPECT_FALSE(m.build({{1, 2, 3, 0}, {1, 2, 4, 1}}, 5));
  EXPECT_EQ(m.find(1, 2), nullptr);
}

// Pairs written so that a hash of (left << 32 | right) puts all of them in one
// bucket, as std::unordered_map's integer hash did. Lookups stay logarithmic,
// counted rather than timed.
TEST(Bpe, CollidingPairsCannotSlowLookups) {
  constexpr std::size_t kRules = 1u << 16;
  std::unordered_map<std::uint64_t, int> probe;
  probe.reserve(kRules);
  const std::uint64_t buckets = probe.bucket_count();
  const std::uint64_t shift = (std::uint64_t{1} << 32) % buckets;

  // One left token with every partner, and many left tokens with one each.
  for (const bool one_left : {true, false}) {
    std::vector<MergeRule> rules;
    for (std::size_t i = 0; i < kRules; ++i) {
      const std::uint64_t left = one_left ? 1 : i;
      const std::uint64_t residue =
          (buckets - (left * shift) % buckets) % buckets;
      const std::uint64_t right = residue + (one_left ? i * buckets : buckets);
      if (right > 0x7FFFFFFF) break;
      ASSERT_EQ(((left << 32) | right) % buckets, 0u);
      rules.push_back({static_cast<std::int32_t>(left),
                       static_cast<std::int32_t>(right), 0,
                       static_cast<std::uint32_t>(i)});
    }
    ASSERT_GT(rules.size(), 10000u);
    std::size_t largest = 0;
    for (const MergeRule& r : rules) {
      largest = std::max(largest,
                         static_cast<std::size_t>(std::max(r.left, r.right)));
    }
    Merges m;
    // first_ is indexed by left ids only, so their bound is enough.
    ASSERT_TRUE(m.build(rules, one_left ? 2 : rules.size()));

    std::size_t comparisons = 0;
    for (const MergeRule& r : rules) {
      const MergeRule* found = m.find(r.left, r.right, &comparisons);
      ASSERT_NE(found, nullptr);
      ASSERT_EQ(found->rank, r.rank);
    }
    const double bound = std::log2(static_cast<double>(rules.size())) + 2;
    EXPECT_LE(static_cast<double>(comparisons),
              static_cast<double>(rules.size()) * bound);
  }
}

// A quadratic merge loop would take hours here.
TEST(Bpe, LongInputIsNotQuadratic) {
  const int doublings = forge::testing::kSanitized ? 17 : 20;
  Model m;
  std::int32_t t = 'a';
  for (int i = 0; i < doublings; ++i) t = m.add(t, t);
  EXPECT_EQ(m.encode(std::string(std::size_t{1} << doublings, 'a')), (V{t}));
}

}  // namespace
