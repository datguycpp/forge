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

}  // namespace forge
