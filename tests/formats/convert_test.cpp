#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <forge/formats/convert.hpp>
#include <limits>
#include <random>
#include <vector>

namespace {

using forge::Dim;
using forge::formats::convert_to_f32;
using forge::formats::StoredDType;
using forge::formats::transpose_rows_to_bf16;
using forge::formats::transpose_rows_to_f32;
using forge::formats::transpose_to_f32;

std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }

// Source bytes starting one byte past an allocation boundary, so a typed load
// would be misaligned (UBSan reports it).
template <class T>
class Unaligned {
 public:
  explicit Unaligned(const std::vector<T>& values)
      : storage_(values.size() * sizeof(T) + 1) {
    if (!values.empty()) {
      std::memcpy(storage_.data() + 1, values.data(),
                  values.size() * sizeof(T));
    }
  }
  std::span<const std::byte> bytes() const {
    return std::span<const std::byte>(storage_).subspan(1);
  }

 private:
  std::vector<std::byte> storage_;
};

TEST(Convert, EveryBF16Value) {
  std::vector<std::uint16_t> all(65536);
  for (std::size_t i = 0; i < all.size(); ++i) {
    all[i] = static_cast<std::uint16_t>(i);
  }
  std::vector<float> out(all.size());
  convert_to_f32(StoredDType::BF16, Unaligned<std::uint16_t>(all).bytes(), out);
  for (std::size_t i = 0; i < all.size(); ++i) {
    // The value by the definition of bfloat16 (1 sign, 8 exponent, 7
    // fraction bits, bias 127), independent of the bit shift.
    const int exponent = (i >> 7) & 0xFF;
    const int fraction = i & 0x7F;
    const float sign = (i & 0x8000) != 0 ? -1.0f : 1.0f;
    if (exponent == 0xFF && fraction != 0) {
      ASSERT_TRUE(std::isnan(out[i])) << i;
      ASSERT_EQ(std::signbit(out[i]), sign < 0) << i;
    } else {
      const float value =
          exponent == 0xFF ? std::numeric_limits<float>::infinity()
          : exponent == 0
              ? std::ldexp(static_cast<float>(fraction), -133)
              : std::ldexp(static_cast<float>(128 + fraction), exponent - 134);
      ASSERT_EQ(bits(out[i]), bits(sign * value)) << i;
    }
    // Exactness, NaN payload and signalling bit included.
    ASSERT_EQ(bits(out[i]), static_cast<std::uint32_t>(i) << 16) << i;
  }
}

TEST(Convert, F32CopiesBits) {
  const std::vector<std::uint32_t> in = {0x00000000, 0x80000000, 0x00000001,
                                         0x7F800000, 0x7F800001, 0xFFC12345,
                                         0x3F800000};
  std::vector<float> out(in.size());
  convert_to_f32(StoredDType::F32, Unaligned<std::uint32_t>(in).bytes(), out);
  for (std::size_t i = 0; i < in.size(); ++i) EXPECT_EQ(bits(out[i]), in[i]);
}

template <class T>
void check_transpose(StoredDType dtype, Dim rows, Dim cols,
                     std::mt19937_64& rng) {
  const auto n = static_cast<std::size_t>(rows * cols);
  std::vector<T> in(n);
  for (T& v : in) v = static_cast<T>(rng());
  const Unaligned<T> src(in);
  std::vector<float> linear(n);
  convert_to_f32(dtype, src.bytes(), linear);

  std::vector<float> expected(n);
  for (Dim r = 0; r < rows; ++r) {
    for (Dim c = 0; c < cols; ++c) {
      expected[static_cast<std::size_t>(c * rows + r)] =
          linear[static_cast<std::size_t>(r * cols + c)];
    }
  }

  std::vector<float> out(n, -1.0f);
  transpose_to_f32(dtype, src.bytes(), rows, cols, 0, rows, out);
  ASSERT_EQ(0, n == 0 ? 0 : std::memcmp(out.data(), expected.data(), n * 4))
      << rows << "x" << cols;

  // A range writes the cells of its own source rows and no others (another
  // thread may own those).
  for (const auto& [begin, end] : {std::pair<Dim, Dim>{0, rows / 2},
                                   {rows / 3, rows - rows / 3},
                                   {rows / 2, rows}}) {
    std::vector<float> part(n, -1.0f);
    transpose_to_f32(dtype, src.bytes(), rows, cols, begin, end, part);
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(T);
    const std::size_t slice_off = static_cast<std::size_t>(begin) * row_bytes;
    const std::size_t slice_len =
        static_cast<std::size_t>(end - begin) * row_bytes;
    const std::vector<std::byte> slice(
        src.bytes().data() + slice_off,
        src.bytes().data() + slice_off + slice_len);
    std::vector<float> row_part(n, -1.0f);
    transpose_rows_to_f32(dtype, slice, rows, cols, begin, end, row_part);
    ASSERT_EQ(0, n == 0 ? 0 : std::memcmp(row_part.data(), part.data(), n * 4))
        << rows << "x" << cols << " rows [" << begin << ", " << end << ")";
    for (std::size_t i = 0; i < n; ++i) {
      const Dim r = static_cast<Dim>(i) % rows;  // out is [cols, rows]
      const float want = r >= begin && r < end ? expected[i] : -1.0f;
      ASSERT_EQ(bits(part[i]), bits(want))
          << rows << "x" << cols << " rows [" << begin << ", " << end
          << ") cell " << i;
    }
  }

  // In uneven pieces, out of order, the result is the same.
  std::vector<float> split(n, -1.0f);
  const Dim a = rows / 3;
  const Dim b = rows - rows / 5;
  transpose_to_f32(dtype, src.bytes(), rows, cols, b, rows, split);
  transpose_to_f32(dtype, src.bytes(), rows, cols, 0, a, split);
  transpose_to_f32(dtype, src.bytes(), rows, cols, a, b, split);
  ASSERT_EQ(0, n == 0 ? 0 : std::memcmp(split.data(), expected.data(), n * 4))
      << rows << "x" << cols;
}

TEST(Convert, TransposesInBlocksAndRanges) {
  std::mt19937_64 rng(7);
  const std::pair<Dim, Dim> shapes[] = {{1, 1},    {1, 40},  {40, 1},  {2, 3},
                                        {31, 33},  {32, 32}, {33, 31}, {100, 7},
                                        {65, 129}, {0, 5},   {5, 0}};
  for (const auto& [rows, cols] : shapes) {
    check_transpose<std::uint16_t>(StoredDType::BF16, rows, cols, rng);
    check_transpose<std::uint32_t>(StoredDType::F32, rows, cols, rng);
  }
}

TEST(Convert, AnEmptyRangeWritesNothing) {
  const std::vector<std::byte> src(12);
  std::vector<float> out(6, -1.0f);
  transpose_to_f32(StoredDType::BF16, src, 2, 3, 1, 1, out);
  transpose_rows_to_f32(StoredDType::BF16, {}, 2, 3, 1, 1, out);
  EXPECT_EQ(out, std::vector<float>(6, -1.0f));
}

TEST(Convert, RejectsBadArgumentsBeforeWriting) {
  const std::vector<std::byte> src(12);  // 6 BF16
  const std::vector<std::byte> odd(13);
  std::vector<float> out(6, -1.0f);
  std::vector<float> small(5, -1.0f);
  const auto bf16 = StoredDType::BF16;
  EXPECT_THROW(convert_to_f32(bf16, src, small), std::invalid_argument);
  EXPECT_THROW(convert_to_f32(bf16, odd, out), std::invalid_argument);
  EXPECT_THROW(convert_to_f32(StoredDType::F32, src, out),
               std::invalid_argument);
  EXPECT_THROW(convert_to_f32(StoredDType::F16, src, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_to_f32(bf16, src, 2, 3, 0, 3, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_to_f32(bf16, src, 2, 3, -1, 2, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_to_f32(bf16, src, 2, 3, 2, 1, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_to_f32(bf16, src, -2, -3, 0, 0, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_to_f32(bf16, src, Dim{1} << 62, 4, 0, 1, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_to_f32(bf16, src, 2, 3, 0, 2, small),
               std::invalid_argument);
  EXPECT_THROW(transpose_to_f32(bf16, odd, 2, 3, 0, 2, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_to_f32(StoredDType::I64, src, 2, 3, 0, 2, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(bf16, src, 2, 3, 0, 3, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(bf16, src, 2, 3, -1, 2, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(bf16, src, 2, 3, 2, 1, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(bf16, src, -2, -3, 0, 0, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(bf16, src, Dim{1} << 62, 4, 0, 1, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(bf16, src, 2, 3, 0, 2, small),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(bf16, src, 2, 3, 0, 1, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(bf16, odd, 2, 3, 0, 2, out),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_f32(StoredDType::I64, src, 2, 3, 0, 2, out),
               std::invalid_argument);
  EXPECT_EQ(out, std::vector<float>(6, -1.0f));
  EXPECT_EQ(small, std::vector<float>(5, -1.0f));
}

std::uint16_t ref_f32_to_bf16(float value) {
  const auto b = bits(value);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<std::uint16_t>((b >> 16) | 0x40u);
  }
  return static_cast<std::uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

template <class T>
void check_transpose_bf16(StoredDType dtype, Dim rows, Dim cols,
                          std::mt19937_64& rng) {
  const auto n = static_cast<std::size_t>(rows * cols);
  std::vector<T> in(n);
  for (T& v : in) {
    if constexpr (sizeof(T) == 2) {
      v = static_cast<T>(rng());
    } else {
      // Keep finite values inside the representable BF16 range.
      std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);
      const float f = dist(rng);
      v = bits(f);
    }
  }
  const Unaligned<T> src(in);
  std::vector<std::uint16_t> expected(n);
  for (Dim r = 0; r < rows; ++r) {
    for (Dim c = 0; c < cols; ++c) {
      const std::size_t si = static_cast<std::size_t>(r * cols + c);
      const std::size_t di = static_cast<std::size_t>(c * rows + r);
      if constexpr (sizeof(T) == 2) {
        expected[di] = in[si];
      } else {
        expected[di] = ref_f32_to_bf16(std::bit_cast<float>(in[si]));
      }
    }
  }

  for (const auto& [begin, end] : {std::pair<Dim, Dim>{0, rows},
                                   {0, rows / 2},
                                   {rows / 3, rows - rows / 3},
                                   {rows / 2, rows}}) {
    const std::size_t row_bytes = static_cast<std::size_t>(cols) * sizeof(T);
    const std::size_t slice_off = static_cast<std::size_t>(begin) * row_bytes;
    const std::size_t slice_len =
        static_cast<std::size_t>(end - begin) * row_bytes;
    const std::vector<std::byte> slice(
        src.bytes().data() + slice_off,
        src.bytes().data() + slice_off + slice_len);
    std::vector<std::uint16_t> out(n, 0xABCDu);
    transpose_rows_to_bf16(dtype, slice, rows, cols, begin, end, out);
    for (std::size_t i = 0; i < n; ++i) {
      const Dim r = static_cast<Dim>(i) % rows;
      const std::uint16_t want = r >= begin && r < end ? expected[i] : 0xABCDu;
      ASSERT_EQ(out[i], want) << rows << "x" << cols << " rows [" << begin
                              << ", " << end << ") cell " << i;
    }
  }
}

TEST(Convert, TransposesRowsToBF16) {
  std::mt19937_64 rng(11);
  const std::pair<Dim, Dim> shapes[] = {{1, 1},    {1, 40},  {40, 1},  {2, 3},
                                        {31, 33},  {32, 32}, {33, 31}, {100, 7},
                                        {65, 129}, {0, 5},   {5, 0}};
  for (const auto& [rows, cols] : shapes) {
    check_transpose_bf16<std::uint16_t>(StoredDType::BF16, rows, cols, rng);
    check_transpose_bf16<std::uint32_t>(StoredDType::F32, rows, cols, rng);
  }
}

TEST(Convert, TransposeRowsToBF16ChecksOverflowAndBadArgs) {
  const auto bytes_of = [](std::uint32_t w) {
    std::vector<std::byte> b(4);
    std::memcpy(b.data(), &w, 4);
    return b;
  };
  std::vector<std::uint16_t> out(1, 0x1234u);
  // Largest F32 that still rounds to finite BF16 (0x7F7F7FFFu -> 0x7F7Fu).
  transpose_rows_to_bf16(StoredDType::F32, bytes_of(0x7F7F7FFFu), 1, 1, 0, 1,
                         out);
  EXPECT_EQ(out[0], 0x7F7Fu);
  transpose_rows_to_bf16(StoredDType::F32, bytes_of(0xFF7F7FFFu), 1, 1, 0, 1,
                         out);
  EXPECT_EQ(out[0], 0xFF7Fu);
  // Smallest finite F32 magnitudes that round up to BF16 infinity.
  EXPECT_THROW(transpose_rows_to_bf16(StoredDType::F32, bytes_of(0x7F7F8000u),
                                      1, 1, 0, 1, out),
               std::overflow_error);
  EXPECT_THROW(transpose_rows_to_bf16(StoredDType::F32, bytes_of(0xFF7F8000u),
                                      1, 1, 0, 1, out),
               std::overflow_error);

  // Bad arguments throw before writing.
  const std::vector<std::byte> src(12);
  const std::vector<std::byte> odd(13);
  std::vector<std::uint16_t> six(6, 0xBEEFu);
  std::vector<std::uint16_t> small(5, 0xBEEFu);
  EXPECT_THROW(transpose_rows_to_bf16(StoredDType::BF16, src, 2, 3, 0, 3, six),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_bf16(StoredDType::BF16, src, 2, 3, -1, 2, six),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_bf16(StoredDType::BF16, src, 2, 3, 2, 1, six),
               std::invalid_argument);
  EXPECT_THROW(
      transpose_rows_to_bf16(StoredDType::BF16, src, 2, 3, 0, 2, small),
      std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_bf16(StoredDType::BF16, src, 2, 3, 0, 1, six),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_bf16(StoredDType::BF16, odd, 2, 3, 0, 2, six),
               std::invalid_argument);
  EXPECT_THROW(transpose_rows_to_bf16(StoredDType::F16, src, 2, 3, 0, 2, six),
               std::invalid_argument);
  EXPECT_EQ(six, std::vector<std::uint16_t>(6, 0xBEEFu));
  EXPECT_EQ(small, std::vector<std::uint16_t>(5, 0xBEEFu));

  transpose_rows_to_bf16(StoredDType::BF16, {}, 2, 3, 1, 1, six);
  EXPECT_EQ(six, std::vector<std::uint16_t>(6, 0xBEEFu));
}

}  // namespace
