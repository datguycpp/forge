#pragma once

#include <forge/tensor.hpp>

// Internal models-layer view helpers: a head slice of a head-major
// [H, S, d] tensor is the contiguous [S, d] block at offset h*S*d.
// Read-only views read via the const data pointer (never writable);
// writable views are only ever taken over caller-validated writable tensors.

namespace forge::models::detail {

inline Tensor head_ro_view(const Tensor& t, Dim h, Dim s, Dim d) {
  const float* base = static_cast<const float*>(t.data());
  return Tensor::view(base + h * s * d, {s, d}, DType::F32, {d, 1});
}

inline Tensor head_rw_view(Tensor& t, Dim h, Dim s, Dim d) {
  float* base = static_cast<float*>(t.data());
  return Tensor::view(base + h * s * d, {s, d}, DType::F32, {d, 1});
}

}  // namespace forge::models::detail
