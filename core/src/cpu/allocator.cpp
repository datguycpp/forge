#include <forge/allocator.hpp>
#include <new>
#include <stdexcept>

namespace forge {

namespace {

// Aligned operator new/delete: 64-byte aligned host memory for SIMD-friendly
// tensor buffers (ADR 0002 §4).
class CpuAllocator final : public Allocator {
 public:
  void* allocate(std::size_t bytes, std::size_t alignment) override {
    if (alignment < kTensorAlignment || (alignment & (alignment - 1)) != 0) {
      throw std::invalid_argument(
          "CpuAllocator::allocate: alignment must be a power of two >= 64");
    }
    return ::operator new(bytes, std::align_val_t(alignment));
  }

  void deallocate(void* ptr, std::size_t bytes,
                  std::size_t alignment) noexcept override {
    ::operator delete(ptr, bytes, std::align_val_t(alignment));
  }
};

}  // namespace

Allocator& default_cpu_allocator() {
  static CpuAllocator allocator;
  return allocator;
}

}  // namespace forge
