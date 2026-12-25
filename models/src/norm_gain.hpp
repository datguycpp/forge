#pragma once

#include <forge/shape.hpp>

// Internal models-layer helper: the RMSNorm gain (ADR 0010), shared by the
// block and the decoder's final norm.

namespace forge::models::detail {

// In place on a contiguous [rows, width] buffer: one F32 multiply per element,
// applied to the norm the kernel has already stored. A lone multiply, so
// there is nothing for the compiler to fuse.
inline void mul_gain_rows(float* m, Dim rows, Dim width, const float* gain) {
  for (Dim i = 0; i < rows; ++i) {
    float* row = m + i * width;
    for (Dim j = 0; j < width; ++j) {
      row[j] = row[j] * gain[j];
    }
  }
}

}  // namespace forge::models::detail
