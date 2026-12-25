// The statistics behind every quality number in docs/benchmarks (F-32),
// against values worked out by hand.

#include "../../lab/logit_stats.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace forge::lab {
namespace {

TEST(LogitStats, MatchesHandComputedValues) {
  // Reference p = (1/2, 1/4, 1/4), shifted by 5: a constant changes nothing.
  // Other q = (1/4, 1/2, 1/4), shifted by -3.
  const std::vector<double> p{5 + std::log(0.5), 5 + std::log(0.25),
                              5 + std::log(0.25)};
  const std::vector<float> q{float(-3 + std::log(0.25)),
                             float(-3 + std::log(0.5)),
                             float(-3 + std::log(0.25))};
  LogitStats s;
  add_position<double>(s, p, q, 1);
  EXPECT_EQ(s.positions, 1u);
  EXPECT_EQ(s.same_top, 0u);
  // 1/2 ln 2 - 1/4 ln 2 + 0
  EXPECT_NEAR(s.mean_kl(), 0.25 * std::log(2.0), 1e-6);
  EXPECT_NEAR(s.perplexity_reference(), 4.0, 1e-9);
  EXPECT_NEAR(s.perplexity_other(), 2.0, 1e-6);
  const double d0 = 8 + std::log(2.0), d1 = 8 - std::log(2.0), d2 = 8;
  EXPECT_NEAR(s.max_abs, d0, 1e-6);
  EXPECT_NEAR(s.rms(), std::sqrt((d0 * d0 + d1 * d1 + d2 * d2) / 3), 1e-6);
  EXPECT_NEAR(s.max_relative, d0 / (5 + std::log(0.5)), 1e-6);

  // The same logits: no divergence, and no target changes no perplexity.
  add_position<float>(s, q, q, -1);
  EXPECT_EQ(s.positions, 2u);
  EXPECT_EQ(s.same_top, 1u);
  EXPECT_EQ(s.targets, 1u);
  EXPECT_NEAR(s.mean_kl(), 0.125 * std::log(2.0), 1e-6);
  EXPECT_EQ(s.kl_quantile(0), 0.0);
  EXPECT_NEAR(s.kl_quantile(1), 0.25 * std::log(2.0), 1e-6);
}

TEST(LogitStats, LargeLogitsDoNotOverflow) {
  const std::vector<float> a{2000.0f, 0.0f}, b{0.0f, 2000.0f};
  LogitStats s;
  add_position<float>(s, a, b, 0);
  EXPECT_DOUBLE_EQ(s.mean_kl(), 2000.0);
  EXPECT_DOUBLE_EQ(s.nll_reference, 0.0);
  EXPECT_DOUBLE_EQ(s.nll_other, 2000.0);
}

TEST(LogitStats, RefusesRowsOfDifferentSizes) {
  const std::vector<float> a{1.0f, 2.0f}, b{1.0f};
  LogitStats s;
  EXPECT_THROW(add_position<float>(s, a, b, -1), std::invalid_argument);
  EXPECT_THROW(add_position<float>(s, {}, {}, -1), std::invalid_argument);
}

}  // namespace
}  // namespace forge::lab
