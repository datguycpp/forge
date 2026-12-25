// The block formats of forge/quant.hpp (ADR 0018). Built with
// -ffp-contract=off: the header names every rounding.

#include <forge/quant.hpp>
#include <limits>
#include <stdexcept>

namespace forge::quant {

std::size_t matrix_bytes(DType dtype, Dim in, Dim out) {
  if (in < 0 || out < 0) {
    throw std::invalid_argument("quant: negative matrix size");
  }
  std::size_t rows = static_cast<std::size_t>(in);
  std::size_t cols = static_cast<std::size_t>(out);
  std::size_t unit = 0;
  if (is_block_dtype(dtype)) {
    rows = static_cast<std::size_t>(blocks_of(in));
    cols = static_cast<std::size_t>(panels_of(out));
    unit = block_bytes(dtype);
  } else {
    unit = dtype_size(dtype);
  }
  if (rows == 0 || cols == 0) return 0;
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  if (rows > kMax / cols || rows * cols > kMax / unit) {
    throw std::overflow_error("quant: matrix size overflows size_t");
  }
  return rows * cols * unit;
}

}  // namespace forge::quant
