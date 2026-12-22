// I-2: first test target. Placeholder for the framework wiring — asserts the
// platform assumptions that ADR 0002 (draft, F32-only M1 dtype) and ADR 0003
// (per-dtype tolerances) rest on, so any ubuntu/macos/sanitizer target that
// violates IEEE-754 binary32/binary64 fails loudly here rather than in
// Phase 3 when loaded model outputs go subtly wrong.

#include <gtest/gtest.h>

#include <limits>

namespace {

TEST(Platform, FloatIsIec559Binary32) {
  EXPECT_TRUE(std::numeric_limits<float>::is_iec559);
  EXPECT_EQ(std::numeric_limits<float>::digits, 24);
  EXPECT_EQ(sizeof(float), 4u);
}

TEST(Platform, DoubleIsIec559Binary64) {
  EXPECT_TRUE(std::numeric_limits<double>::is_iec559);
  EXPECT_EQ(std::numeric_limits<double>::digits, 53);
  EXPECT_EQ(sizeof(double), 8u);
}

TEST(Platform, CharIsEightBits) {
  EXPECT_EQ(std::numeric_limits<unsigned char>::digits, 8);
}

}  // namespace
