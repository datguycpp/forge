// Sampling (F-20, ADR 0013).
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <forge/sampling.hpp>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "sampling_cases.hpp"

namespace {

using forge::sampling::Candidate;
using forge::sampling::Rng;
using forge::sampling::Sampler;
using forge::sampling::SamplingParams;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

std::vector<Candidate> dist(const std::vector<float>& logits, SamplingParams p,
                            const std::vector<std::int32_t>& history = {}) {
  Sampler s(static_cast<std::int32_t>(logits.size()), p, 1);
  return s.distribution(logits, history);
}

std::vector<std::int32_t> ids(const std::vector<Candidate>& d) {
  std::vector<std::int32_t> out;
  for (const auto& c : d) out.push_back(c.id);
  return out;
}

using Ids = std::vector<std::int32_t>;

SamplingParams params(float temperature, int top_k = 0, float top_p = 1.0f,
                      float penalty = 1.0f, bool greedy = false) {
  return {temperature, top_k, top_p, penalty, greedy};
}

SamplingParams greedy(float penalty = 1.0f) {
  return params(1.0f, 0, 1.0f, penalty, true);
}

// Exact F32 values from integer arithmetic, the same on every platform.
std::vector<float> test_logits(std::size_t n, std::uint64_t seed) {
  Rng rng(seed);
  std::vector<float> x(n);
  for (float& v : x)
    v = static_cast<float>(static_cast<int>(rng.next_u64() % 20001) - 10000) /
        1024.0f;
  return x;
}

// --- RNG and exp -------------------------------------------------------------

// Seed 1234567: the values published for splitmix64.c (Rosetta Code,
// "Pseudo-random numbers/Splitmix64").
TEST(SamplingRng, KnownAnswers) {
  Rng rng(1234567);
  for (const std::uint64_t want :
       {6457827717110365317ULL, 3203168211198807973ULL, 9817491932198370423ULL,
        4593380528125082431ULL, 16408922859458223821ULL})
    EXPECT_EQ(rng.next_u64(), want);
}

TEST(SamplingRng, DoubleIsTheTop53Bits) {
  Rng rng(1234567);
  EXPECT_EQ(rng.next_double(),
            static_cast<double>(6457827717110365317ULL >> 11) * 0x1p-53);
}

TEST(SamplingExp, CloseToLibm) {
  EXPECT_EQ(forge::sampling::detail::exp_nonpositive(0.0), 1.0);
  EXPECT_EQ(forge::sampling::detail::exp_nonpositive(-0.0), 1.0);
  EXPECT_EQ(forge::sampling::detail::exp_nonpositive(-kInf), 0.0);
  EXPECT_EQ(forge::sampling::detail::exp_nonpositive(-1e300), 0.0);
  Rng rng(7);
  std::int64_t worst = 0;
  for (int i = 0; i < 200000; ++i) {
    // Half of the arguments near 0, half over the whole range down to the
    // subnormal results.
    const double x = -rng.next_double() * (i % 2 == 0 ? 2.0 : 745.0);
    const double got = forge::sampling::detail::exp_nonpositive(x);
    const auto diff = std::bit_cast<std::int64_t>(got) -
                      std::bit_cast<std::int64_t>(std::exp(x));
    worst = std::max(worst, diff < 0 ? -diff : diff);
  }
  RecordProperty("worst_ulp", std::to_string(worst));
  EXPECT_LE(worst, 2);
}

// --- Parameters and inputs ---------------------------------------------------

TEST(SamplingParamsTest, Rejected) {
  const auto bad = [](SamplingParams p) {
    EXPECT_THROW(Sampler(4, p, 1), std::invalid_argument);
  };
  for (const float t : {-1.0f, kInf, kNaN}) bad(params(t));
  bad(params(1.0f, -1));
  for (const float p : {0.0f, -0.5f, 1.5f, kNaN}) bad(params(1.0f, 0, p));
  for (const float r : {0.0f, -1.0f, kInf, kNaN}) bad(params(1.0f, 0, 1.0f, r));
  // Greedy does not excuse a bad value it would ignore.
  bad(params(kNaN, 0, 1.0f, 1.0f, true));
  EXPECT_THROW(Sampler(0, {}, 1), std::invalid_argument);
  EXPECT_THROW(Sampler(-3, {}, 1), std::invalid_argument);
}

TEST(SamplingParamsTest, TemperatureZeroIsGreedy) {
  const std::vector<float> x{1, 3, 2};
  for (const float t : {0.0f, -0.0f}) {
    const auto d = dist(x, params(t));
    ASSERT_EQ(d.size(), 1u);
    EXPECT_EQ(d[0].id, 1);
    EXPECT_EQ(d[0].probability, 1.0);
  }
}

TEST(SamplingInputs, ThrowingCallsLeaveTheSamplerUnchanged) {
  const std::vector<float> good{0, 1, 2, 3};
  const std::vector<float> nan_last{0, 1, 2, kNaN};
  const std::vector<float> none(4, -kInf);
  const std::vector<float> short_{0, 1};
  const SamplingParams p = params(1.5f, 3, 0.9f, 1.1f);
  Sampler a(4, p, 99);
  Sampler b(4, p, 99);
  const Ids history{1, 1, 2};
  for (int i = 0; i < 100; ++i) {
    EXPECT_THROW(a.sample(nan_last, history), std::invalid_argument);
    EXPECT_THROW(a.sample(none, {}), std::invalid_argument);
    EXPECT_THROW(a.sample(short_, {}), std::invalid_argument);
    EXPECT_THROW(a.sample(good, Ids{0, 4}), std::invalid_argument);
    EXPECT_THROW(a.sample(good, Ids{-1}), std::invalid_argument);
    a.distribution(good, {});  // does not advance the RNG either
    ASSERT_EQ(a.sample(good, history), b.sample(good, history)) << i;
  }
}

// The history is checked even when no penalty would read it.
TEST(SamplingInputs, HistoryIsCheckedWithoutAPenaltyAndInGreedy) {
  const std::vector<float> x{0, 1, 2, 3};
  for (const SamplingParams& p :
       {params(1.0f), greedy(), greedy(1.1f), params(0.0f)}) {
    Sampler s(4, p, 1);
    for (const std::int32_t id : {4, -1}) {
      EXPECT_THROW(s.sample(x, Ids{0, id}), std::invalid_argument) << id;
      EXPECT_THROW(s.distribution(x, Ids{id}), std::invalid_argument) << id;
    }
  }
}

TEST(SamplingInputs, Infinities) {
  EXPECT_EQ(ids(dist({1, -kInf, 2}, params(1.0f))), (Ids{2, 0}));
  // +Inf: the tokens at +Inf share all the mass.
  const auto d = dist({5, kInf, 7, kInf}, params(2.0f));
  EXPECT_EQ(ids(d), (Ids{1, 3}));
  EXPECT_EQ(d[0].probability, 0.5);
  EXPECT_EQ(dist({5, kInf, 7, kInf}, greedy())[0].id, 1);
  EXPECT_EQ(ids(dist({5, kInf, 7, kInf}, params(1.0f, 1))), (Ids{1}));
  // A penalised +Inf or -Inf stays what it is.
  EXPECT_EQ(dist({kInf, 1}, greedy(2.0f), {0})[0].id, 0);
  EXPECT_THROW(dist({-kInf, -kInf}, greedy()), std::invalid_argument);
}

// --- Filters -----------------------------------------------------------------

TEST(SamplingPenalty, AppliesOncePerDistinctId) {
  const auto once = dist({4, 1}, params(1.0f, 0, 1.0f, 2.0f), {0});
  const auto thrice = dist({4, 1}, params(1.0f, 0, 1.0f, 2.0f), {0, 0, 0});
  ASSERT_EQ(once.size(), 2u);
  EXPECT_EQ(once[0].probability, thrice[0].probability);
  // 4 / 2 = 2 against 1.
  EXPECT_NEAR(once[0].probability, std::exp(1.0) / (std::exp(1.0) + 1), 1e-15);
}

TEST(SamplingPenalty, DividesPositiveMultipliesNegative) {
  // 3 / 2 = 1.5 falls below 2.
  EXPECT_EQ(dist({3, 2}, greedy(2.0f), {0})[0].id, 1);
  // -1 * 2 = -2 falls below -1.5.
  EXPECT_EQ(dist({-1, -1.5f}, greedy(2.0f), {0})[0].id, 1);
  // Below 1 the penalty rewards: 1 / 0.5 = 2 beats 1.5.
  EXPECT_EQ(dist({1, 1.5f}, greedy(0.5f), {0})[0].id, 0);
}

TEST(SamplingPenalty, AppliesInGreedyAndBeforeTopK) {
  EXPECT_EQ(dist({3, 2, 1}, greedy(3.0f))[0].id, 0);
  EXPECT_EQ(dist({3, 2, 1}, greedy(3.0f), {0})[0].id, 1);
  EXPECT_EQ(ids(dist({3, 2, 1}, params(1.0f, 1, 1.0f, 3.0f), {0})), (Ids{1}));
  // Penalised to 1, token 0 ties token 2 and wins the second place by its id.
  EXPECT_EQ(ids(dist({3, 2, 1}, params(1.0f, 2, 1.0f, 3.0f), {0})),
            (Ids{1, 0}));
}

TEST(SamplingTies, LowerIdFirstEverywhere) {
  const std::vector<float> x(6, 2.5f);
  EXPECT_EQ(dist(x, greedy())[0].id, 0);
  EXPECT_EQ(ids(dist(x, params(1.0f))), (Ids{0, 1, 2, 3, 4, 5}));
  // Exactly k, not every token that ties with the k-th.
  EXPECT_EQ(ids(dist(x, params(1.0f, 2))), (Ids{0, 1}));
  EXPECT_EQ(ids(dist(x, params(1.0f, 0, 0.5f))), (Ids{0, 1, 2}));
  EXPECT_EQ(ids(dist({1, 3, 2, 3, 1}, params(1.0f, 3))), (Ids{1, 3, 2}));
}

TEST(SamplingTopP, KeepsTheTokenThatReachesP) {
  const std::vector<float> x(4, 0.0f);
  // Cumulative 0.25, 0.5, 0.75, 1: reaching p exactly is enough.
  EXPECT_EQ(dist(x, params(1.0f, 0, 0.25f)).size(), 1u);
  EXPECT_EQ(dist(x, params(1.0f, 0, 0.5f)).size(), 2u);
  EXPECT_EQ(dist(x, params(1.0f, 0, std::nextafter(0.5f, 1.0f))).size(), 3u);
  EXPECT_EQ(dist(x, params(1.0f, 0, 0.6f)).size(), 3u);
  EXPECT_EQ(dist(x, params(1.0f, 0, 1.0f)).size(), 4u);
  // At least one token, however small p is.
  EXPECT_EQ(ids(dist({1, 2, 3}, params(1.0f, 0, 1e-30f))), (Ids{2}));
  EXPECT_EQ(dist({1, 2, 3}, params(1.0f, 0, std::nextafter(0.0f, 1.0f))).size(),
            1u);
}

TEST(SamplingOrder, TemperatureBeforeTopP) {
  // e / (e + 3) = 0.475 at T = 1, e^2 / (e^2 + 3) = 0.71 at T = 0.5.
  const std::vector<float> x{1, 0, 0, 0};
  EXPECT_EQ(dist(x, params(1.0f, 0, 0.6f)).size(), 2u);
  EXPECT_EQ(dist(x, params(0.5f, 0, 0.6f)).size(), 1u);
}

TEST(SamplingOrder, TopKBeforeTopP) {
  // Of the top 3, two reach half the mass. Of all ten it takes four.
  const std::vector<float> x{2, 1.9f, 1, 1, 1, 1, 1, 1, 1, 1};
  EXPECT_EQ(dist(x, params(1.0f, 0, 0.5f)).size(), 4u);
  EXPECT_EQ(ids(dist(x, params(1.0f, 3, 0.5f))), (Ids{0, 1}));
}

TEST(SamplingEdges, VocabOfOne) {
  for (const SamplingParams& p :
       {params(1.0f), params(0.7f, 20, 0.8f, 1.1f), greedy()}) {
    Sampler s(1, p, 3);
    for (const float x : {0.0f, -1e30f, kInf}) {
      const std::vector<float> logits{x};
      EXPECT_EQ(s.sample(logits, Ids{0}), 0);
    }
  }
}

TEST(SamplingEdges, TopKAtAndAboveTheVocabIsOff) {
  const auto x = test_logits(50, 5);
  const auto off = dist(x, params(0.9f, 0, 0.9f));
  for (const int k : {50, 51, std::numeric_limits<int>::max()}) {
    const auto d = dist(x, params(0.9f, k, 0.9f));
    ASSERT_EQ(d.size(), off.size());
    for (std::size_t i = 0; i < d.size(); ++i) {
      EXPECT_EQ(d[i].id, off[i].id);
      EXPECT_EQ(d[i].probability, off[i].probability);
    }
  }
}

TEST(SamplingEdges, ExtremeTemperatureAndLogits) {
  const float big = std::numeric_limits<float>::max();
  const float tiny = std::numeric_limits<float>::denorm_min();
  const auto cold = dist({1, 2, 3}, params(tiny));
  ASSERT_EQ(cold.size(), 1u);
  EXPECT_EQ(cold[0].id, 2);
  EXPECT_EQ(cold[0].probability, 1.0);
  for (const auto& c : dist({1, 2, 3}, params(big)))
    EXPECT_NEAR(c.probability, 1.0 / 3, 1e-15);
  const auto wide = dist({big, -big, big}, params(tiny));
  EXPECT_EQ(ids(wide), (Ids{0, 2}));
  EXPECT_EQ(wide[0].probability, 0.5);
  EXPECT_EQ(dist({big, -big}, params(big)).size(), 2u);
}

TEST(SamplingEdges, DenormalProbabilities) {
  // e^-740 is subnormal, e^-750 rounds to 0 and cannot be drawn.
  const auto d = dist({0, -740, -750}, params(1.0f));
  ASSERT_EQ(ids(d), (Ids{0, 1}));
  EXPECT_GT(d[1].probability, 0.0);
  EXPECT_LT(d[1].probability, std::numeric_limits<double>::min());
  EXPECT_EQ(ids(dist({0, -740, -750}, params(1.0f, 0, 0.99f))), (Ids{0}));
}

// --- Draw --------------------------------------------------------------------

// One RNG number per draw, inverse CDF over the kept ids in ascending order.
TEST(SamplingDraw, InverseCdfInIdOrder) {
  for (const SamplingParams& p :
       {params(1.0f), params(0.8f, 5), params(1.3f, 0, 0.7f),
        params(0.7f, 20, 0.8f, 1.1f), params(1.0f, 1)}) {
    const auto x = test_logits(40, 11);
    const Ids history{3, 9, 9};
    Sampler s(40, p, 2024);
    Rng rng(2024);
    for (int step = 0; step < 500; ++step) {
      std::map<std::int32_t, double> by_id;
      for (const auto& c : s.distribution(x, history))
        by_id[c.id] = c.probability;
      const double u = rng.next_double();
      double mass = 0;
      std::int32_t want = -1;
      for (const auto& [id, prob] : by_id) {
        mass += prob;
        want = id;
        if (u < mass) break;
      }
      ASSERT_EQ(s.sample(x, history), want) << step;
    }
  }
}

// A draw with one token left still takes its number: otherwise every later
// token of a generation would move.
TEST(SamplingDraw, OneSurvivorStillTakesANumber) {
  const std::vector<float> one{-kInf, -kInf, 0, -kInf};
  const std::vector<float> flat(4, 0.0f);
  Sampler s(4, params(1.0f), 77);
  Rng rng(77);
  for (int i = 0; i < 200; ++i) {
    ASSERT_EQ(s.sample(one, {}), 2);
    rng.next_double();
    ASSERT_EQ(s.sample(flat, {}),
              static_cast<std::int32_t>(rng.next_double() * 4))
        << i;
  }
}

// Seeds found by inverting SplitMix64, for a chosen first number u. A token is
// taken when u times the total is strictly below its running sum.
TEST(SamplingDraw, EdgesOfTheUnitInterval) {
  const std::vector<float> flat(4, 0.0f);
  const auto draw = [&](std::uint64_t seed, double u) {
    EXPECT_EQ(Rng(seed).next_double(), u);
    return Sampler(4, params(1.0f), seed).sample(flat, {});
  };
  EXPECT_EQ(draw(0 - 0x9e3779b97f4a7c15ULL, 0.0), 0);
  EXPECT_EQ(draw(0x7d6c2e9076b45a87ULL, 0.25), 1);  // on the boundary
  EXPECT_EQ(draw(0x31628af67b2131abULL, 1.0 - 0x1p-53), 3);
}

TEST(SamplingDraw, SeedsAgreeAndDiffer) {
  const auto x = test_logits(1000, 1);
  Sampler a(1000, params(1.0f), 5), b(1000, params(1.0f), 5),
      c(1000, params(1.0f), 6);
  int same = 0;
  for (int i = 0; i < 200; ++i) {
    const auto t = a.sample(x, {});
    ASSERT_EQ(t, b.sample(x, {}));
    same += t == c.sample(x, {});
  }
  EXPECT_LT(same, 20);
}

// Fixed seed, so the statistic is one fixed number: it cannot flake.
TEST(SamplingDraw, ChiSquare) {
  const std::vector<float> x{0, 1, 2, 3, 0.5f, -1};
  constexpr int kDraws = 200000;
  Sampler s(6, params(0.7f), 42);
  std::vector<int> seen(x.size(), 0);
  for (int i = 0; i < kDraws; ++i)
    ++seen[static_cast<std::size_t>(s.sample(x, {}))];
  double z = 0;
  for (const float v : x) z += std::exp(v / static_cast<double>(0.7f));
  double chi2 = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double want = kDraws * std::exp(x[i] / static_cast<double>(0.7f)) / z;
    chi2 += (seen[i] - want) * (seen[i] - want) / want;
  }
  RecordProperty("chi2", std::to_string(chi2));
  EXPECT_LT(chi2, 20.515);  // 5 degrees of freedom, p = 0.001
}

// --- Fast paths --------------------------------------------------------------

// The definition written the slow way, with a full sort.
TEST(SamplingReference, AgreesWithAFullSort) {
  Rng rng(321);
  for (int trial = 0; trial < 400; ++trial) {
    const std::size_t n = 1 + rng.next_u64() % 300;
    std::vector<float> x(n);
    // Few distinct values, so ties are common.
    const std::uint64_t levels = trial % 2 == 0 ? 8 : 100000;
    for (float& v : x)
      v = static_cast<float>(rng.next_u64() % levels) /
          static_cast<float>(levels / 8);
    const int k = static_cast<int>(rng.next_u64() % (n + 2));
    const float p =
        trial % 3 == 0 ? 1.0f : static_cast<float>(rng.next_double()) + 1e-3f;
    const SamplingParams sp = params(0.8f, k, std::min(p, 1.0f));

    Ids order(n);
    for (std::size_t i = 0; i < n; ++i) order[i] = static_cast<std::int32_t>(i);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
      return x[static_cast<std::size_t>(a)] > x[static_cast<std::size_t>(b)];
    });
    if (k > 0 && static_cast<std::size_t>(k) < n)
      order.resize(static_cast<std::size_t>(k));
    const double top = x[static_cast<std::size_t>(order[0])];
    std::map<std::int32_t, double> w;
    for (const auto id : order)
      w[id] = forge::sampling::detail::exp_nonpositive(
          (x[static_cast<std::size_t>(id)] - top) /
          static_cast<double>(sp.temperature));
    double total = 0;
    for (const auto& [id, v] : w) total += v;
    if (sp.top_p < 1.0f) {
      double mass = 0;
      std::size_t m = 0;
      while (m < order.size() && mass < static_cast<double>(sp.top_p) * total)
        mass += w[order[m++]];
      order.resize(m);
    }
    const std::set<std::int32_t> set(order.begin(), order.end());
    double kept = 0;
    for (const auto id : set) kept += w[id];

    const auto d = dist(x, sp);
    ASSERT_EQ(ids(d), order) << "trial " << trial;
    for (const auto& c : d)
      ASSERT_EQ(c.probability, w[c.id] / kept) << "trial " << trial;
  }
}

// --- Golden bits -------------------------------------------------------------

std::uint64_t fnv1a(std::uint64_t h, std::uint64_t v) {
  for (int i = 0; i < 8; ++i)
    h = (h ^ ((v >> (8 * i)) & 0xff)) * 1099511628211ULL;
  return h;
}

struct Golden {
  SamplingParams params;
  std::size_t size;          // tokens in the distribution
  std::uint64_t first_prob;  // bits of the best token's probability
  std::uint64_t hash;        // FNV-1a over (id, probability bits), best first
  Ids tokens;                // the first draws with seed 1
};

// Committed bits: the same on every platform and compiler (CI checks Linux
// x86_64 and macOS arm64).
TEST(SamplingGolden, ProbabilitiesAndTokens) {
  const auto x = test_logits(4096, 123);
  const Ids history{5, 17, 17, 4000, 2048};
  const std::vector<Golden> golden{
      {params(1.0f),
       4096,
       0x3f7300b63ee62ef9,
       0x2255a52cd8a7ee5a,
       {2326, 3115, 3976, 1784, 1784, 3179, 3509, 2177}},
      {params(0.7f, 20, 0.8f, 1.1f),  // the target's generation_config
       16,
       0x3fb0fe76ef6218ac,
       0xb6a991e80397691c,
       {2817, 3071, 3999, 2231, 2231, 3293, 3976, 2684}},
      {params(1.7f, 0, 0.95f, 1.3f),
       1062,
       0x3f67c75704ab8c5d,
       0x27386fead76f7dc3,
       {2343, 3099, 3976, 1792, 1792, 3165, 3529, 2180}},
      {params(0.01f),
       1545,
       0x3fd66de0b75cb05c,
       0x88459594eabe46af,
       {3071, 3071, 3999, 2818, 2818, 3071, 3293, 3071}},
      {params(3.0f, 500),
       500,
       0x3f679052663ab30d,
       0x35b00e1550142229,
       {2396, 3128, 3976, 1790, 1790, 3206, 3530, 2211}},
  };
  for (std::size_t g = 0; g < golden.size(); ++g) {
    Sampler s(4096, golden[g].params, 1);
    const auto d = s.distribution(x, history);
    std::uint64_t h = 14695981039346656037ULL;
    for (const auto& c : d) {
      h = fnv1a(h, static_cast<std::uint64_t>(c.id));
      h = fnv1a(h, std::bit_cast<std::uint64_t>(c.probability));
    }
    Ids tokens;
    for (int i = 0; i < 8; ++i) tokens.push_back(s.sample(x, history));
    const auto first = std::bit_cast<std::uint64_t>(d.at(0).probability);
    EXPECT_EQ(d.size(), golden[g].size) << g;
    EXPECT_EQ(first, golden[g].first_prob) << g;
    EXPECT_EQ(h, golden[g].hash) << g;
    EXPECT_EQ(tokens, golden[g].tokens) << g;
  }
}

// --- Against transformers ----------------------------------------------------

// tests/data/sampling holds cases and the distributions transformers gave in
// F64 (written by tools/compare_sampling.py). Bound: ADR 0013.
TEST(SamplingTransformers, CommittedFixture) {
  std::ifstream in(std::string(FORGE_SAMPLING_DATA_DIR) +
                   "/transformers_cases.txt");
  ASSERT_TRUE(in) << "missing fixture";
  sampling_test::Case c;
  int cases = 0;
  while (sampling_test::read_case(in, c)) {
    SCOPED_TRACE("case " + std::to_string(cases++));
    const auto d = dist(c.logits, c.params, c.history);
    ASSERT_EQ(d.size(), c.expect.size());
    std::map<std::int32_t, double> got;
    for (const auto& x : d) got[x.id] = x.probability;
    for (const auto& [id, want] : c.expect) {
      ASSERT_TRUE(got.count(id)) << "id " << id;
      ASSERT_NEAR(got[id], want, 1e-10 * want + 1e-300) << "id " << id;
    }
  }
  EXPECT_EQ(cases, 49);
}

}  // namespace
