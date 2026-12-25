#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <forge/formats/convert.hpp>
#include <forge/quant.hpp>
#include <limits>
#include <stdexcept>
#include <string>

namespace forge::formats {
namespace {

// Elements move as bit patterns, so no NaN is ever quieted on the way.
// BF16 is the upper half of an IEEE binary32.
struct FromBF16 {
  static constexpr std::size_t kSize = 2;
  static void load(const std::byte* src, float* dst) {
    std::uint16_t half;
    std::memcpy(&half, src, sizeof(half));
    const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16;
    std::memcpy(dst, &bits, sizeof(bits));
  }
};

struct FromF32 {
  static constexpr std::size_t kSize = 4;
  static void load(const std::byte* src, float* dst) {
    std::memcpy(dst, src, 4);
  }
};

struct FromBF16ToBF16 {
  static constexpr std::size_t kSize = 2;
  static void load(const std::byte* src, std::uint16_t* dst) {
    std::memcpy(dst, src, 2);
  }
};

struct FromF32ToBF16 {
  static constexpr std::size_t kSize = 4;
  static void load(const std::byte* src, std::uint16_t* dst) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, src, sizeof(bits));
    const std::uint16_t half = quant::f32_to_bf16(std::bit_cast<float>(bits));
    if ((bits & 0x7F800000u) != 0x7F800000u && (half & 0x7F80u) == 0x7F80u) {
      throw std::overflow_error("transpose to BF16: value overflows BF16");
    }
    std::memcpy(dst, &half, sizeof(half));
  }
};

template <class From>
void convert(const std::byte* src, float* out, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    From::load(src + i * From::kSize, out + i);
  }
}

// Square blocks keep both the source rows and the destination rows of one
// block in cache.
constexpr std::size_t kBlock = 32;

template <class From, class Out>
void transpose(const std::byte* src_rows, Out* out, std::size_t rows,
               std::size_t cols, std::size_t row_begin, std::size_t row_end) {
  for (std::size_t r0 = row_begin; r0 < row_end; r0 += kBlock) {
    const std::size_t r1 = std::min(r0 + kBlock, row_end);
    for (std::size_t c0 = 0; c0 < cols; c0 += kBlock) {
      const std::size_t c1 = std::min(c0 + kBlock, cols);
      for (std::size_t c = c0; c < c1; ++c) {
        for (std::size_t r = r0; r < r1; ++r) {
          From::load(src_rows + ((r - row_begin) * cols + c) * From::kSize,
                     out + c * rows + r);
        }
      }
    }
  }
}

std::size_t element_size(StoredDType dtype) {
  if (dtype != StoredDType::BF16 && dtype != StoredDType::F32) {
    throw std::invalid_argument(std::string("convert to F32: unsupported ") +
                                stored_dtype_name(dtype));
  }
  return stored_dtype_size(dtype);
}

void check_sizes(std::size_t src_bytes, std::size_t elem, std::size_t n) {
  if (src_bytes % elem != 0 || src_bytes / elem != n) {
    throw std::invalid_argument(
        "convert to F32: source and output element counts differ");
  }
}

std::size_t check_transpose_args(Dim rows, Dim cols, Dim row_begin, Dim row_end,
                                 std::size_t out_size) {
  if (rows < 0 || cols < 0 ||
      (cols != 0 && rows > std::numeric_limits<Dim>::max() / cols)) {
    throw std::invalid_argument("transpose to F32: bad matrix size");
  }
  if (row_begin < 0 || row_begin > row_end || row_end > rows) {
    throw std::invalid_argument("transpose to F32: bad row range");
  }
  const auto n = static_cast<std::size_t>(rows * cols);
  if (out_size != n) {
    throw std::invalid_argument("transpose to F32: wrong output size");
  }
  return n;
}

}  // namespace

void convert_to_f32(StoredDType dtype, std::span<const std::byte> src,
                    std::span<float> out) {
  check_sizes(src.size(), element_size(dtype), out.size());
  if (dtype == StoredDType::BF16) {
    convert<FromBF16>(src.data(), out.data(), out.size());
  } else {
    convert<FromF32>(src.data(), out.data(), out.size());
  }
}

void transpose_to_f32(StoredDType dtype, std::span<const std::byte> src,
                      Dim rows, Dim cols, Dim row_begin, Dim row_end,
                      std::span<float> out) {
  const std::size_t elem = element_size(dtype);
  const std::size_t n =
      check_transpose_args(rows, cols, row_begin, row_end, out.size());
  check_sizes(src.size(), elem, n);
  if (n == 0 || row_begin == row_end) return;
  const auto r = static_cast<std::size_t>(rows);
  const auto c = static_cast<std::size_t>(cols);
  const auto begin = static_cast<std::size_t>(row_begin);
  const auto end = static_cast<std::size_t>(row_end);
  const std::byte* src_rows = src.data() + begin * c * elem;
  if (dtype == StoredDType::BF16) {
    transpose<FromBF16>(src_rows, out.data(), r, c, begin, end);
  } else {
    transpose<FromF32>(src_rows, out.data(), r, c, begin, end);
  }
}

void transpose_rows_to_f32(StoredDType dtype,
                           std::span<const std::byte> src_rows, Dim rows,
                           Dim cols, Dim row_begin, Dim row_end,
                           std::span<float> out) {
  const std::size_t elem = element_size(dtype);
  const std::size_t n =
      check_transpose_args(rows, cols, row_begin, row_end, out.size());
  const auto row_elems = static_cast<std::size_t>((row_end - row_begin) * cols);
  check_sizes(src_rows.size(), elem, row_elems);
  if (n == 0 || row_begin == row_end) return;
  const auto r = static_cast<std::size_t>(rows);
  const auto c = static_cast<std::size_t>(cols);
  const auto begin = static_cast<std::size_t>(row_begin);
  const auto end = static_cast<std::size_t>(row_end);
  if (dtype == StoredDType::BF16) {
    transpose<FromBF16>(src_rows.data(), out.data(), r, c, begin, end);
  } else {
    transpose<FromF32>(src_rows.data(), out.data(), r, c, begin, end);
  }
}

void transpose_rows_to_bf16(StoredDType dtype,
                            std::span<const std::byte> src_rows, Dim rows,
                            Dim cols, Dim row_begin, Dim row_end,
                            std::span<std::uint16_t> out) {
  const std::size_t elem = element_size(dtype);
  const std::size_t n =
      check_transpose_args(rows, cols, row_begin, row_end, out.size());
  const auto row_elems = static_cast<std::size_t>((row_end - row_begin) * cols);
  check_sizes(src_rows.size(), elem, row_elems);
  if (n == 0 || row_begin == row_end) return;
  const auto r = static_cast<std::size_t>(rows);
  const auto c = static_cast<std::size_t>(cols);
  const auto begin = static_cast<std::size_t>(row_begin);
  const auto end = static_cast<std::size_t>(row_end);
  if (dtype == StoredDType::BF16) {
    transpose<FromBF16ToBF16>(src_rows.data(), out.data(), r, c, begin, end);
  } else {
    transpose<FromF32ToBF16>(src_rows.data(), out.data(), r, c, begin, end);
  }
}

}  // namespace forge::formats
