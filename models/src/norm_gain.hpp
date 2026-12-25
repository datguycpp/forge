#pragma once

#include <forge/shape.hpp>

// Internal models-layer row helpers, shared by the block, the decoder and the
// cached decoder: the RMSNorm gain (ADR 0010) and the q/k/v bias (ADR 0008 §3).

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

// Row-wise bias add on a contiguous [rows, width] buffer: one F32 add per
// element, applied after the matmul has rounded its output. ops::add has no
// broadcasting (ADR 0002 §6), so the row add lives here. A plain add with no
// multiply: the matmul result is already stored in `m`.
inline void add_bias_rows(float* m, Dim rows, Dim width, const float* bias) {
  for (Dim i = 0; i < rows; ++i) {
    float* row = m + i * width;
    for (Dim j = 0; j < width; ++j) {
      row[j] = row[j] + bias[j];
    }
  }
}

}  // namespace forge::models::detail
