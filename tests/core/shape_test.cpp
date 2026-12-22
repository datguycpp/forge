#include <gtest/gtest.h>

#include <forge/shape.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {

TEST(Shape, NumelScalarIsOne) { EXPECT_EQ(numel({}), 1); }

TEST(Shape, NumelIsProductOfDims) { EXPECT_EQ(numel({2, 3, 4}), 24); }

TEST(Shape, NumelWithZeroDimIsZero) { EXPECT_EQ(numel({2, 0, 3}), 0); }

TEST(Shape, NumelRejectsNegativeDim) {
  EXPECT_THROW((void)numel({2, -1}), std::invalid_argument);
}

TEST(Shape, NumelRejectsOverflow) {
  const Dim big = std::numeric_limits<Dim>::max() / 2 + 1;
  EXPECT_THROW((void)numel({big, 4}), std::overflow_error);
}

TEST(Shape, RowMajorStrides) {
  EXPECT_EQ(row_major_strides({2, 3, 4}), (std::vector<Dim>{12, 4, 1}));
  EXPECT_EQ(row_major_strides({5}), (std::vector<Dim>{1}));
}

TEST(Shape, RowMajorStridesRankZeroIsEmpty) {
  EXPECT_TRUE(row_major_strides({}).empty());
}

TEST(Shape, RowMajorStridesWithZeroDim) {
  EXPECT_EQ(row_major_strides({2, 0, 3}), (std::vector<Dim>{0, 3, 1}));
}

TEST(Shape, RowMajorStridesRejectOverflow) {
  const Dim big = std::numeric_limits<Dim>::max() / 2 + 1;
  EXPECT_THROW((void)row_major_strides({big, 4}), std::overflow_error);
}

TEST(Shape, RequiredElementsContiguous) {
  EXPECT_EQ(required_elements({2, 3}, {3, 1}), 6);
  EXPECT_EQ(required_elements({}, {}), 1);
}

TEST(Shape, RequiredElementsTransposedView) {
  EXPECT_EQ(required_elements({3, 2}, {1, 3}), 6);
}

TEST(Shape, RequiredElementsIgnoresSizeOneStrides) {
  // A singleton dim contributes no offset, whatever its stride.
  EXPECT_EQ(required_elements({1, 3}, {99, 1}), 3);
}

TEST(Shape, RequiredElementsEmptyShapeIsZero) {
  EXPECT_EQ(required_elements({2, 0, 3}, {0, 3, 1}), 0);
  EXPECT_EQ(required_elements({0}, {1}), 0);
}

TEST(Shape, RequiredElementsRejectsBadStrides) {
  EXPECT_THROW((void)required_elements({2, 3}, {1}), std::invalid_argument);
  EXPECT_THROW((void)required_elements({2, 3}, {-1, 1}), std::invalid_argument);
  const Dim big = std::numeric_limits<Dim>::max() / 2 + 1;
  EXPECT_THROW((void)required_elements({2, 2}, {big, big}),
               std::overflow_error);
}

}  // namespace
}  // namespace forge
