#pragma once

#include <cstddef>
#include <cstdint>
#include <forge/allocator.hpp>
#include <forge/dtype.hpp>
#include <forge/shape.hpp>
#include <memory>
#include <span>
#include <vector>

namespace forge {

// Device tag on a tensor's storage (ADR 0002 §1). CPU is the only device in M1.
enum class Device : std::uint8_t { CPU };

class Storage;  // opaque; defined in core/src/tensor.cpp

// A typed, strided handle over reference-counted storage (ADR 0002 §1).
// Copying a Tensor shares storage and never copies data. Metadata is
// immutable after construction.
class Tensor {
 public:
  // Allocates a contiguous tensor from `allocator` (default_cpu_allocator()
  // when nullptr). The buffer is uninitialized: callers must not read it
  // before writing. Throws std::invalid_argument on invalid shapes (a block
  // dtype needs rank 2) and std::bad_alloc on allocation failure.
  static Tensor empty(std::vector<Dim> sizes, DType dtype,
                      Allocator* allocator = nullptr);

  // Non-owning writable view over caller-managed memory. The caller guarantees
  // the buffer outlives the tensor. Strides default to row-major when empty; a
  // block dtype takes no others.
  static Tensor view(void* data, std::vector<Dim> sizes, DType dtype,
                     std::vector<Dim> strides = {},
                     Device device = Device::CPU);

  // Non-owning read-only view (e.g. mmap'd weights). Mutable data() throws.
  static Tensor view(const void* data, std::vector<Dim> sizes, DType dtype,
                     std::vector<Dim> strides = {},
                     Device device = Device::CPU);

  // Note: a literal `nullptr` is ambiguous between the two view overloads
  // (compile error); pass a typed pointer.
  DType dtype() const { return dtype_; }
  Device device() const;
  std::span<const Dim> sizes() const { return sizes_; }
  std::span<const Dim> strides() const { return strides_; }
  Dim numel() const;
  // Bytes of a contiguous tensor of this shape and dtype, block formats and
  // their padding included.
  std::size_t byte_size() const;
  bool is_contiguous() const;
  bool is_read_only() const;

  // Base pointer with the byte offset applied. The mutable accessor throws
  // std::invalid_argument on a read-only tensor.
  void* data();
  const void* data() const;

  // Copy to a contiguous owning tensor. Returns *this (sharing storage) when
  // already contiguous; otherwise allocates from `allocator` (default CPU
  // allocator when nullptr).
  Tensor contiguous(Allocator* allocator = nullptr) const;

 private:
  Tensor(std::shared_ptr<Storage> storage, std::size_t byte_offset, DType dtype,
         std::vector<Dim> sizes, std::vector<Dim> strides);

  static Tensor make_view(void* data, std::vector<Dim> sizes, DType dtype,
                          std::vector<Dim> strides, Device device,
                          bool read_only);

  std::shared_ptr<Storage> storage_;
  std::size_t byte_offset_ = 0;
  DType dtype_ = DType::F32;
  std::vector<Dim> sizes_;
  std::vector<Dim> strides_;
};

}  // namespace forge
