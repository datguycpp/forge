#include <gtest/gtest.h>

#include <cstdint>
#include <forge/tensor.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {

// Counts allocations so the Allocator seam and the deallocate-on-last-ref
// contract can be observed.
class CountingAllocator final : public Allocator {
 public:
  void* allocate(std::size_t bytes, std::size_t alignment) override {
    ++allocations;
    last_bytes = bytes;
    last_alignment = alignment;
    return default_cpu_allocator().allocate(bytes, alignment);
  }

  void deallocate(void* ptr, std::size_t bytes,
                  std::size_t alignment) noexcept override {
    ++deallocations;
    last_dealloc_bytes = bytes;
    last_dealloc_alignment = alignment;
    default_cpu_allocator().deallocate(ptr, bytes, alignment);
  }

  int allocations = 0;
  int deallocations = 0;
  std::size_t last_bytes = 0;
  std::size_t last_alignment = 0;
  std::size_t last_dealloc_bytes = 0;
  std::size_t last_dealloc_alignment = 0;
};

TEST(Tensor, EmptyHasShapeStridesAndWritableStorage) {
  Tensor t = Tensor::empty({2, 3}, DType::F32);
  EXPECT_EQ(t.dtype(), DType::F32);
  EXPECT_EQ(t.device(), Device::CPU);
  EXPECT_EQ(t.numel(), 6);
  ASSERT_EQ(t.sizes().size(), 2u);
  EXPECT_EQ(t.sizes()[0], 2);
  EXPECT_EQ(t.sizes()[1], 3);
  ASSERT_EQ(t.strides().size(), 2u);
  EXPECT_EQ(t.strides()[0], 3);
  EXPECT_EQ(t.strides()[1], 1);
  EXPECT_TRUE(t.is_contiguous());
  EXPECT_FALSE(t.is_read_only());
  ASSERT_NE(t.data(), nullptr);

  auto* p = static_cast<float*>(t.data());
  p[0] = 1.5f;
  p[5] = -2.0f;
  const Tensor& ct = t;
  const auto* cp = static_cast<const float*>(ct.data());
  EXPECT_EQ(cp[0], 1.5f);
  EXPECT_EQ(cp[5], -2.0f);
}

TEST(Tensor, EmptyRankZeroScalar) {
  Tensor t = Tensor::empty({}, DType::F32);
  EXPECT_EQ(t.numel(), 1);
  EXPECT_TRUE(t.sizes().empty());
  EXPECT_TRUE(t.strides().empty());
  EXPECT_TRUE(t.is_contiguous());
  ASSERT_NE(t.data(), nullptr);
  static_cast<float*>(t.data())[0] = 7.0f;
  EXPECT_EQ(static_cast<const float*>(t.data())[0], 7.0f);
}

TEST(Tensor, EmptyWithZeroDimHasNoStorage) {
  Tensor t = Tensor::empty({2, 0, 3}, DType::F32);
  EXPECT_EQ(t.numel(), 0);
  EXPECT_TRUE(t.is_contiguous());
  EXPECT_EQ(t.data(), nullptr);
}

TEST(Tensor, CopySharesStorage) {
  Tensor a = Tensor::empty({4}, DType::F32);
  Tensor b = a;
  EXPECT_EQ(a.data(), b.data());
  static_cast<float*>(a.data())[1] = 3.0f;
  EXPECT_EQ(static_cast<const float*>(b.data())[1], 3.0f);
}

TEST(Tensor, UsesInjectedAllocatorAndFreesOnLastRef) {
  CountingAllocator alloc;
  {
    Tensor a = Tensor::empty({4}, DType::F32, &alloc);
    Tensor copy = a;
    EXPECT_EQ(alloc.allocations, 1);
    EXPECT_EQ(alloc.last_bytes, 16u);
    EXPECT_EQ(alloc.last_alignment, kTensorAlignment);
    EXPECT_EQ(alloc.deallocations, 0);
  }
  EXPECT_EQ(alloc.deallocations, 1);
}

TEST(Tensor, EmptyRejectsInvalidShapes) {
  EXPECT_THROW(Tensor::empty({-1, 2}, DType::F32), std::invalid_argument);
  const Dim big = std::numeric_limits<Dim>::max() / 2 + 1;
  EXPECT_THROW(Tensor::empty({big, 2}, DType::F32), std::overflow_error);
  // numel fits in Dim but numel * dtype_size does not fit in size_t.
  const Dim huge = std::numeric_limits<Dim>::max() / 2 + 2;
  EXPECT_THROW(Tensor::empty({huge}, DType::F32), std::overflow_error);
}

TEST(Tensor, ViewRejectsStrideSpanOverflow) {
  float buf[4] = {};
  const Dim big = std::numeric_limits<Dim>::max() / 2 + 1;
  // {2, 2} with near-Dim::max strides: the strided span overflows Dim.
  EXPECT_THROW(Tensor::view(buf, {2, 2}, DType::F32, {big, big}),
               std::overflow_error);
}

TEST(Tensor, DeallocateReceivesMatchingAllocationArguments) {
  CountingAllocator alloc;
  {
    Tensor t = Tensor::empty({5, 4}, DType::F32, &alloc);
    ASSERT_EQ(alloc.allocations, 1);
    EXPECT_EQ(alloc.last_bytes, 80u);
    EXPECT_EQ(alloc.last_alignment, kTensorAlignment);
  }
  EXPECT_EQ(alloc.deallocations, 1);
  EXPECT_EQ(alloc.last_dealloc_bytes, alloc.last_bytes);
  EXPECT_EQ(alloc.last_dealloc_alignment, alloc.last_alignment);
}

TEST(Tensor, ViewOverExternalMemorySharesBuffer) {
  std::vector<float> buf = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  Tensor v = Tensor::view(buf.data(), {2, 3}, DType::F32);
  EXPECT_EQ(v.numel(), 6);
  EXPECT_EQ(v.strides()[0], 3);
  EXPECT_EQ(v.strides()[1], 1);
  EXPECT_TRUE(v.is_contiguous());
  EXPECT_FALSE(v.is_read_only());
  static_cast<float*>(v.data())[4] = 42.f;
  EXPECT_EQ(buf[4], 42.f);
}

TEST(Tensor, ReadOnlyViewRefusesMutableAccess) {
  const std::vector<float> buf = {1.f, 2.f};
  Tensor v = Tensor::view(buf.data(), {2}, DType::F32);
  EXPECT_TRUE(v.is_read_only());
  EXPECT_THROW((void)v.data(), std::invalid_argument);
  const Tensor& cv = v;
  const auto* p = static_cast<const float*>(cv.data());
  EXPECT_EQ(p[0], 1.f);
  EXPECT_EQ(p[1], 2.f);
}

TEST(Tensor, ContiguousMaterialisesStridedView) {
  // Transposed [3, 2] view over a row-major [2, 3] buffer.
  std::vector<float> buf = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  Tensor t = Tensor::view(buf.data(), {3, 2}, DType::F32, {1, 3});
  EXPECT_FALSE(t.is_contiguous());
  Tensor c = t.contiguous();
  EXPECT_TRUE(c.is_contiguous());
  EXPECT_FALSE(c.is_read_only());
  ASSERT_EQ(c.sizes().size(), 2u);
  EXPECT_EQ(c.sizes()[0], 3);
  EXPECT_EQ(c.sizes()[1], 2);
  const auto* p = static_cast<const float*>(c.data());
  const std::vector<float> want = {1.f, 4.f, 2.f, 5.f, 3.f, 6.f};
  for (std::size_t i = 0; i < want.size(); ++i) {
    EXPECT_EQ(p[i], want[i]) << "index " << i;
  }
  // The copy owns new memory: writing it does not touch the source buffer.
  static_cast<float*>(c.data())[0] = 99.f;
  EXPECT_EQ(buf[0], 1.f);
}

TEST(Tensor, ReadOnlyNonContiguousViewCopiesToWritableTensor) {
  const std::vector<float> buf = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
  Tensor t = Tensor::view(buf.data(), {3, 2}, DType::F32, {1, 3});
  EXPECT_TRUE(t.is_read_only());
  EXPECT_FALSE(t.is_contiguous());
  Tensor c = t.contiguous();
  EXPECT_FALSE(c.is_read_only());
  const auto* p = static_cast<const float*>(c.data());
  const std::vector<float> want = {1.f, 4.f, 2.f, 5.f, 3.f, 6.f};
  for (std::size_t i = 0; i < want.size(); ++i) {
    EXPECT_EQ(p[i], want[i]) << "index " << i;
  }
}

TEST(Tensor, ContiguousReturnsSelfWhenAlreadyContiguous) {
  Tensor t = Tensor::empty({2, 2}, DType::F32);
  Tensor c = t.contiguous();
  EXPECT_EQ(c.data(), t.data());
}

TEST(Tensor, SizeOneDimsDoNotAffectContiguity) {
  std::vector<float> buf = {1.f, 2.f, 3.f};
  Tensor t = Tensor::view(buf.data(), {1, 3}, DType::F32, {99, 1});
  EXPECT_TRUE(t.is_contiguous());
}

TEST(Tensor, ViewRejectsBadArguments) {
  float buf[6] = {};
  EXPECT_THROW(Tensor::view(static_cast<void*>(nullptr), {2}, DType::F32),
               std::invalid_argument);
  EXPECT_THROW(Tensor::view(buf, {-1}, DType::F32), std::invalid_argument);
  EXPECT_THROW(Tensor::view(buf, {2, 3}, DType::F32, {1}),
               std::invalid_argument);
  EXPECT_THROW(Tensor::view(buf, {2, 3}, DType::F32, {-1, 1}),
               std::invalid_argument);
}

}  // namespace
}  // namespace forge
