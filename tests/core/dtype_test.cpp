#include <gtest/gtest.h>

#include <cstddef>
#include <forge/dtype.hpp>

namespace forge {
namespace {

TEST(DType, F32IsFourBytes) {
  EXPECT_EQ(dtype_size(DType::F32), 4u);
  EXPECT_EQ(dtype_size(DType::F32), sizeof(float));
  static_assert(dtype_size(DType::F32) == sizeof(float));
}

}  // namespace
}  // namespace forge
