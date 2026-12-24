#pragma once

// Internal shared validation for op kernels (not part of the public API).
// Every check throws std::invalid_argument and runs before any output write,
// so the ADR 0002 §5 promise (a throwing call leaves out untouched) holds by
// construction. F-5/F-6 kernels consume the same helpers instead of
// re-deriving the contract checks.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <forge/dtype.hpp>
#include <forge/tensor.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::ops_internal {

// Element-wise shape equality (std::span has no comparison operators).
inline bool same_shape(std::span<const Dim> x, std::span<const Dim> y) {
  return x.size() == y.size() && std::equal(x.begin(), x.end(), y.begin());
}

// Contiguous F32 input pointer; `what` names the argument in diagnostics.
inline const float* require_f32_contiguous(const Tensor& t, const char* what) {
  if (t.dtype() != DType::F32) {
    throw std::invalid_argument(std::string(what) + ": dtype is not F32");
  }
  if (!t.is_contiguous()) {
    throw std::invalid_argument(std::string(what) +
                                ": tensor is not contiguous");
  }
  return static_cast<const float*>(t.data());
}

// Writable contiguous F32 output with the exact expected shape. Takes
// Tensor& because the mutable data() accessor is the point of the check.
inline float* require_writable_f32_out(Tensor& out, std::span<const Dim> sizes,
                                       const char* op) {
  if (out.dtype() != DType::F32) {
    throw std::invalid_argument(std::string(op) + ": out dtype is not F32");
  }
  if (!same_shape(sizes, out.sizes())) {
    throw std::invalid_argument(std::string(op) + ": out shape mismatch");
  }
  if (!out.is_contiguous()) {
    throw std::invalid_argument(std::string(op) + ": out is not contiguous");
  }
  if (out.is_read_only()) {
    throw std::invalid_argument(std::string(op) + ": out is read-only");
  }
  return static_cast<float*>(out.data());
}

// ADR 0002 §6: out's byte range must not overlap any input's. Empty tensors
// (nullptr data, zero span) can never alias. Assumes contiguity has already
// been validated, so the byte span is numel * element size from data().
inline void require_out_disjoint(const Tensor& out, const Tensor* const* inputs,
                                 std::size_t n, const char* op) {
  const char* out_begin = static_cast<const char*>(out.data());
  const std::size_t out_len =
      static_cast<std::size_t>(out.numel()) * dtype_size(out.dtype());
  if (out_len == 0) return;
  for (std::size_t i = 0; i < n; ++i) {
    const Tensor& in = *inputs[i];
    const char* in_begin = static_cast<const char*>(in.data());
    const std::size_t in_len =
        static_cast<std::size_t>(in.numel()) * dtype_size(in.dtype());
    if (in_len != 0 && out_begin < in_begin + in_len &&
        in_begin < out_begin + out_len) {
      throw std::invalid_argument(std::string(op) +
                                  ": out overlaps an input's byte range");
    }
  }
}

// Byte-range overlap of two contiguous F32 tensors (both validated contiguous
// by the caller). Empty tensors (zero bytes) never overlap anything, so an
// empty tensor may share a data pointer with a live one without tripping the
// check. Used for rope's scratch members (ops.hpp rope section).
inline bool byte_ranges_overlap(const Tensor& a, const Tensor& b) {
  const std::size_t la =
      static_cast<std::size_t>(a.numel()) * dtype_size(a.dtype());
  const std::size_t lb =
      static_cast<std::size_t>(b.numel()) * dtype_size(b.dtype());
  if (la == 0 || lb == 0) return false;
  const auto a0 = reinterpret_cast<std::uintptr_t>(a.data());
  const auto b0 = reinterpret_cast<std::uintptr_t>(b.data());
  return a0 < b0 + lb && b0 < a0 + la;
}

}  // namespace forge::ops_internal
