#include "bpe.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using forge::text::detail::bpe_encode;
using forge::text::detail::Merges;

// Token b is byte b; merge results count up from 256.
struct Model {
  Merges merges;
  std::int32_t next = 256;

  Model() {
    for (int b = 0; b < 256; ++b) merges.byte_ids[b] = b;
  }
  std::int32_t add(std::int32_t left, std::int32_t right) {
    merges.rules.emplace(Merges::key(left, right),
                         forge::text::detail::MergeRule{
                             static_cast<std::uint32_t>(next - 256), next});
    return next++;
  }
  std::vector<std::int32_t> encode(const std::string& s) const {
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

// A quadratic merge loop would take hours here.
TEST(Bpe, LongInputIsNotQuadratic) {
  Model m;
  std::int32_t t = 'a';
  for (int i = 0; i < 20; ++i) t = m.add(t, t);
  EXPECT_EQ(m.encode(std::string(1u << 20, 'a')), (V{t}));
}

}  // namespace
