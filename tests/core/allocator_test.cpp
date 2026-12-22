#include <gtest/gtest.h>

#include <cstdint>
#include <forge/allocator.hpp>
#include <stdexcept>

namespace forge {
namespace {

TEST(Allocator, DefaultAllocatorIsASingleStaticInstance) {
  EXPECT_EQ(&default_cpu_allocator(), &default_cpu_allocator());
}

TEST(Allocator, AllocateIsAlignedAndWritable) {
  Allocator& a = default_cpu_allocator();
  void* p = a.allocate(100, kTensorAlignment);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % kTensorAlignment, 0u);
  auto* f = static_cast<float*>(p);
  f[0] = 42.f;
  EXPECT_EQ(f[0], 42.f);
  a.deallocate(p, 100, kTensorAlignment);
}

TEST(Allocator, LargerAlignmentIsHonoured) {
  Allocator& a = default_cpu_allocator();
  void* p = a.allocate(64, 128);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % 128, 0u);
  a.deallocate(p, 64, 128);
}

TEST(Allocator, BadAlignmentThrows) {
  Allocator& a = default_cpu_allocator();
  EXPECT_THROW((void)a.allocate(64, 32), std::invalid_argument);
  EXPECT_THROW((void)a.allocate(64, 96), std::invalid_argument);
}

}  // namespace
}  // namespace forge
