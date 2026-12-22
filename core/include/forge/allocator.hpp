#pragma once

#include <cstddef>

namespace forge {

// Default alignment for tensor buffers (ADR 0002 §4).
inline constexpr std::size_t kTensorAlignment = 64;

// Memory source for tensor storage. An allocator is borrowed by the storage
// it serves: the caller must keep it alive longer than every Storage created
// from it (ADR 0002 §4).
class Allocator {
 public:
  virtual ~Allocator() = default;

  // Returns a buffer of `bytes` bytes aligned to `alignment` (a power of two,
  // >= kTensorAlignment). Throws std::bad_alloc on allocation failure and
  // std::invalid_argument on a bad alignment.
  virtual void* allocate(std::size_t bytes, std::size_t alignment) = 0;

  virtual void deallocate(void* ptr, std::size_t bytes,
                          std::size_t alignment) noexcept = 0;
};

// Process-wide default CPU allocator (function-local static; ADR 0002 §4).
Allocator& default_cpu_allocator();

}  // namespace forge
