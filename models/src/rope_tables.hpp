#pragma once

#include <cmath>
#include <forge/models/decoder.hpp>

// Internal models-layer helper: the RoPE tables, shared by the decoder and the
// cached decoder.

namespace forge::models::detail {

// cos and sin, each [positions, d_head / 2], for positions 0 .. positions-1.
// Table-generation contract (ADR 0005 §1.4): F64, then cast once. A row does
// not depend on `positions`.
inline void fill_rope_tables(const DecoderConfig& config, Dim positions,
                             float* cos, float* sin) {
  const Dim half = config.d_head / 2;
  for (Dim j = 0; j < half; ++j) {
    const double theta =
        std::pow(config.rope_base, -2.0 * static_cast<double>(j) /
                                       static_cast<double>(config.d_head));
    for (Dim pos = 0; pos < positions; ++pos) {
      const double angle = static_cast<double>(pos) * theta;
      cos[pos * half + j] = static_cast<float>(std::cos(angle));
      sin[pos * half + j] = static_cast<float>(std::sin(angle));
    }
  }
}

}  // namespace forge::models::detail
