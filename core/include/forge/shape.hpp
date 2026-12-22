#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace forge {

// Signed element counts, never bytes (ADR 0002 §2).
using Dim = std::int64_t;

// Element count of `sizes`: product of the dims, 1 for a rank-0 scalar.
// Throws std::invalid_argument on a negative dim and std::overflow_error when
// the product does not fit in Dim.
inline Dim numel(const std::vector<Dim>& sizes) {
  Dim n = 1;
  for (const Dim d : sizes) {
    if (d < 0) throw std::invalid_argument("shape: negative dimension");
    if (d != 0 && n > std::numeric_limits<Dim>::max() / d) {
      throw std::overflow_error("shape: element count overflows Dim");
    }
    n *= d;
  }
  return n;
}

// Row-major (C-order) strides for `sizes`: strides[i] = prod(sizes[i+1:]).
inline std::vector<Dim> row_major_strides(const std::vector<Dim>& sizes) {
  std::vector<Dim> strides(sizes.size());
  Dim stride = 1;
  for (std::size_t i = sizes.size(); i-- > 0;) {
    if (sizes[i] < 0) throw std::invalid_argument("shape: negative dimension");
    strides[i] = stride;
    if (sizes[i] != 0 && stride > std::numeric_limits<Dim>::max() / sizes[i]) {
      throw std::overflow_error("shape: stride overflows Dim");
    }
    stride *= sizes[i];
  }
  return strides;
}

// Smallest number of elements a strided tensor with `sizes` / `strides` can
// address: the largest element offset + 1, or 0 for an empty shape. Strides
// are in elements and must be non-negative. Throws std::invalid_argument on a
// rank mismatch or negative stride, and std::overflow_error when the span does
// not fit in Dim. Consumers that know their buffer size (`byte_len`) compare
// this against it before constructing a view (ADR 0003 §4).
inline Dim required_elements(const std::vector<Dim>& sizes,
                             const std::vector<Dim>& strides) {
  if (strides.size() != sizes.size()) {
    throw std::invalid_argument(
        "shape: strides rank does not match sizes rank");
  }
  for (const Dim s : strides) {
    if (s < 0) throw std::invalid_argument("shape: negative stride");
  }
  if (numel(sizes) == 0) return 0;
  constexpr Dim kMax = std::numeric_limits<Dim>::max();
  Dim span = 1;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    const Dim extent = sizes[i] - 1;
    if (strides[i] != 0 && extent > (kMax - span) / strides[i]) {
      throw std::overflow_error("shape: strided span overflows Dim");
    }
    span += extent * strides[i];
  }
  return span;
}

}  // namespace forge
