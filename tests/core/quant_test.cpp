// Tests for Q8 and Q4 block formats, BF16 conversion, quantize_outputs,
// read_column, dequantize, matrix_bytes and Tensor block-dtype handling
// (ADR 0018). Built with -ffp-contract=off.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <forge/dtype.hpp>
#include <forge/quant.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace forge::quant {
namespace {

std::uint16_t ref_f32_to_bf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
  }
  const std::uint32_t high = bits >> 16;
  const std::uint32_t low = bits & 0xFFFFu;
  std::uint32_t out = high;
  if (low > 0x8000u || (low == 0x8000u && (high & 1u) != 0)) {
    ++out;
  }
  return static_cast<std::uint16_t>(out);
}

// Rounds away from zero to the nearest BF16 value not smaller in magnitude.
std::uint16_t ref_up_bf16(float value) {
  if (value == 0.0f) return 0;
  const auto bits = std::bit_cast<std::uint32_t>(value);
  const std::uint32_t sign = bits & 0x80000000u;
  const std::uint32_t mag = bits & 0x7FFFFFFFu;
  std::uint32_t high = mag >> 16;
  if ((mag & 0xFFFFu) != 0) ++high;
  return static_cast<std::uint16_t>((sign >> 16) | high);
}

std::vector<std::byte> ref_quantize(DType dtype, const std::vector<float>& rows,
                                    Dim in, Dim out) {
  const Dim blocks = blocks_of(in);
  const Dim panels = panels_of(out);
  const std::size_t bbytes = block_bytes(dtype);
  const std::size_t gb = group_bytes(dtype);
  std::vector<std::byte> dst(matrix_bytes(dtype, in, out), std::byte{0});
  for (Dim o = 0; o < out; ++o) {
    const Dim p = o / kPanelOut;
    const Dim ol = o % kPanelOut;
    for (Dim b = 0; b < blocks; ++b) {
      float w[kBlockIn] = {};
      for (Dim i = 0; i < kBlockIn && b * kBlockIn + i < in; ++i) {
        w[i] = rows[static_cast<std::size_t>(o) * static_cast<std::size_t>(in) +
                    static_cast<std::size_t>(b * kBlockIn + i)];
      }
      float m = 0.0f;
      double max_abs = -1.0;
      for (Dim i = 0; i < kBlockIn; ++i) {
        const double a = std::fabs(static_cast<double>(w[i]));
        if (a > max_abs) {
          max_abs = a;
          m = w[i];
        }
      }
      std::byte* blk = dst.data() + (static_cast<std::size_t>(p) *
                                         static_cast<std::size_t>(blocks) +
                                     static_cast<std::size_t>(b)) *
                                        bbytes;
      if (max_abs < static_cast<double>(kTiny)) continue;
      const std::uint16_t s_bits = dtype == DType::Q8
                                       ? ref_up_bf16(std::fabs(m) / 127.0f)
                                       : ref_up_bf16(m / -8.0f);
      std::memcpy(blk + static_cast<std::size_t>(ol) * 2, &s_bits, 2);
      const float s = bf16_to_f32(s_bits);
      for (Dim i = 0; i < kBlockIn; ++i) {
        int q = static_cast<int>(std::rint(w[i] / s));
        if (dtype == DType::Q4 && q > 7) q = 7;
        const Dim g = i / kGroupIn;
        const Dim k = i % kGroupIn;
        std::byte* grp = blk + kScaleBytes + static_cast<std::size_t>(g) * gb;
        if (dtype == DType::Q8) {
          grp[static_cast<std::size_t>(ol * 4 + k)] =
              static_cast<std::byte>(static_cast<std::int8_t>(q));
        } else {
          const std::size_t byte_idx = static_cast<std::size_t>(ol * 2 + k / 2);
          const unsigned nibble = static_cast<unsigned>(q) & 0x0Fu;
          const unsigned prev = std::to_integer<unsigned>(grp[byte_idx]);
          grp[byte_idx] = static_cast<std::byte>(
              (k % 2 == 0) ? (prev | nibble) : (prev | (nibble << 4)));
        }
      }
    }
  }
  return dst;
}

TEST(DType, BlockDTypesAndSize) {
  EXPECT_TRUE(is_block_dtype(DType::Q8));
  EXPECT_TRUE(is_block_dtype(DType::Q4));
  EXPECT_FALSE(is_block_dtype(DType::F32));
  EXPECT_FALSE(is_block_dtype(DType::BF16));
  EXPECT_EQ(dtype_size(DType::BF16), 2u);
  EXPECT_THROW((void)dtype_size(DType::Q8), std::invalid_argument);
  EXPECT_THROW((void)dtype_size(DType::Q4), std::invalid_argument);
}

TEST(Quant, MatrixBytesAndTensorChecks) {
  EXPECT_EQ(block_bytes(DType::Q8), 128u + 2048u);
  EXPECT_EQ(block_bytes(DType::Q4), 128u + 1024u);
  EXPECT_EQ(matrix_bytes(DType::Q8, 0, 64), 0u);
  EXPECT_EQ(matrix_bytes(DType::Q4, 32, 0), 0u);
  EXPECT_EQ(matrix_bytes(DType::Q8, 32, 64), 2176u);
  EXPECT_EQ(matrix_bytes(DType::Q4, 32, 64), 1152u);
  EXPECT_EQ(matrix_bytes(DType::Q8, 33, 65), 2u * 2u * 2176u);
  EXPECT_EQ(matrix_bytes(DType::Q4, 33, 65), 2u * 2u * 1152u);
  EXPECT_EQ(matrix_bytes(DType::BF16, 3, 5), 30u);
  EXPECT_THROW(matrix_bytes(DType::Q8, -1, 64), std::invalid_argument);
  EXPECT_THROW(matrix_bytes(DType::Q4, 32, -1), std::invalid_argument);
  const Dim huge = std::numeric_limits<Dim>::max();
  EXPECT_THROW(matrix_bytes(DType::Q8, huge, huge), std::overflow_error);
  EXPECT_THROW(matrix_bytes(DType::Q4, huge, huge), std::overflow_error);

  for (const DType dt : {DType::Q8, DType::Q4}) {
    Tensor t = Tensor::empty({33, 65}, dt);
    EXPECT_EQ(t.byte_size(), matrix_bytes(dt, 33, 65));
    Tensor v = Tensor::view(t.data(), {33, 65}, dt);
    EXPECT_EQ(v.byte_size(), matrix_bytes(dt, 33, 65));
    EXPECT_THROW(Tensor::empty({33}, dt), std::invalid_argument);
    EXPECT_THROW(Tensor::empty({1, 33, 65}, dt), std::invalid_argument);
    EXPECT_THROW(Tensor::view(t.data(), {33}, dt), std::invalid_argument);
    EXPECT_THROW(Tensor::view(t.data(), {33, 65}, dt, {1, 33}),
                 std::invalid_argument);
    EXPECT_THROW(Tensor::view(t.data(), {33, 65}, dt, {128, 1}),
                 std::invalid_argument);
  }
}

TEST(Quant, HandWrittenQ8AndQ4BlockLayout) {
  // in = 6, out = 2: one block, one panel. Only outputs 0 and 1 are filled;
  // outputs 2..63 and inputs 6..31 must be zero.
  const Dim in = 6;
  const Dim out = 2;

  // Q8: output 0 has max 127 -> scale = 1.0 (0x3F80), codes [1, -2, 127, -127,
  // 0, 3]. Output 1 has max 254 -> scale = 2.0 (0x4000), codes [2, -1, 0, 127,
  // -3, 4].
  std::vector<float> rows_q8 = {
      1.0f, -2.0f, 127.0f, -127.0f, 0.0f,  3.0f,
      4.0f, -2.0f, 0.0f,   254.0f,  -6.0f, 8.0f,
  };
  std::vector<std::byte> got_q8(matrix_bytes(DType::Q8, in, out),
                                std::byte{0xAA});
  quantize_outputs(DType::Q8, rows_q8, in, out, 0, out, got_q8.data());

  std::vector<std::byte> exp_q8(block_bytes(DType::Q8), std::byte{0});
  const std::uint16_t s0_q8 = 0x3F80;
  const std::uint16_t s1_q8 = 0x4000;
  std::memcpy(exp_q8.data(), &s0_q8, 2);
  std::memcpy(exp_q8.data() + 2, &s1_q8, 2);
  // Group 0: outputs 0 and 1, inputs 0..3.
  const std::int8_t g0_o0[4] = {1, -2, 127, -127};
  const std::int8_t g0_o1[4] = {2, -1, 0, 127};
  std::memcpy(exp_q8.data() + kScaleBytes + 0, g0_o0, 4);
  std::memcpy(exp_q8.data() + kScaleBytes + 4, g0_o1, 4);
  // Group 1: outputs 0 and 1, inputs 4..5 (6..7 padded to 0).
  const std::int8_t g1_o0[4] = {0, 3, 0, 0};
  const std::int8_t g1_o1[4] = {-3, 4, 0, 0};
  std::memcpy(exp_q8.data() + kScaleBytes + 256 + 0, g1_o0, 4);
  std::memcpy(exp_q8.data() + kScaleBytes + 256 + 4, g1_o1, 4);
  EXPECT_EQ(got_q8, exp_q8);

  // Q4: output 0 has m = -8 -> s = up(-8 / -8) = +1.0 (0x3F80), codes
  // [-8, 7, 1, -2, 3, 8->7].
  // Output 1 has m = +16 -> s = up(16 / -8) = -2.0 (0xC000), codes
  // [16/-2=-8, -16/-2=8->7, -2/-2=1, 6/-2=-3, 0, 14/-2=-7].
  std::vector<float> rows_q4 = {
      -8.0f, 7.0f,   1.0f,  -2.0f, 3.0f, 8.0f,
      16.0f, -16.0f, -2.0f, 6.0f,  0.0f, 14.0f,
  };
  std::vector<std::byte> got_q4(matrix_bytes(DType::Q4, in, out),
                                std::byte{0xAA});
  quantize_outputs(DType::Q4, rows_q4, in, out, 0, out, got_q4.data());

  std::vector<std::byte> exp_q4(block_bytes(DType::Q4), std::byte{0});
  const std::uint16_t s0_q4 = 0x3F80;
  const std::uint16_t s1_q4 = 0xC000;
  std::memcpy(exp_q4.data(), &s0_q4, 2);
  std::memcpy(exp_q4.data() + 2, &s1_q4, 2);
  // Nibble packing: earlier input in low nibble, later in high nibble.
  // Output 0 group 0: (-8, 7) -> 0x78, (1, -2) -> 0xE1.
  exp_q4[kScaleBytes + 0] = std::byte{0x78};
  exp_q4[kScaleBytes + 1] = std::byte{0xE1};
  // Output 1 group 0: (-8, 7) -> 0x78, (1, -3) -> 0xD1.
  exp_q4[kScaleBytes + 2] = std::byte{0x78};
  exp_q4[kScaleBytes + 3] = std::byte{0xD1};
  // Output 0 group 1: (3, 7) -> 0x73, (0, 0) -> 0x00.
  exp_q4[kScaleBytes + 128 + 0] = std::byte{0x73};
  exp_q4[kScaleBytes + 128 + 1] = std::byte{0x00};
  // Output 1 group 1: (0, -7) -> 0x90, (0, 0) -> 0x00.
  exp_q4[kScaleBytes + 128 + 2] = std::byte{0x90};
  exp_q4[kScaleBytes + 128 + 3] = std::byte{0x00};
  EXPECT_EQ(got_q4, exp_q4);
}

TEST(Quant, QuantizerMatchesReferenceAndErrorBound) {
  std::mt19937_64 rng{0x123456789ABCDEF0ull};
  auto uniform = [&] {
    return static_cast<float>(rng() >> 40) * (2.0f / 16777216.0f) - 1.0f;
  };
  const float scales[] = {1e-30f, 1e-20f, 1e-5f, 1.0f, 1e5f, 1e20f, 1e30f};
  const Dim in = 99;    // 4 blocks, last partial
  const Dim out = 130;  // 3 panels, last partial

  std::vector<float> rows(static_cast<std::size_t>(in * out), 0.0f);
  for (Dim o = 0; o < out; ++o) {
    const float sc = scales[o % std::size(scales)];
    for (Dim i = 0; i < in; ++i) {
      rows[static_cast<std::size_t>(o * in + i)] = uniform() * sc;
    }
  }
  // Edge cases in dedicated output rows:
  // Output 0: all zero.
  std::fill_n(rows.data(), in, 0.0f);
  // Output 1: single non-zero value.
  std::fill_n(rows.data() + in, in, 0.0f);
  rows[in + 17] = 3.5f;
  // Output 2: around kTiny (block 0 below, block 1 at, block 2 above).
  std::fill_n(rows.data() + 2 * in, in, 0.0f);
  rows[2 * in + 0] = std::nextafter(kTiny, 0.0f);
  rows[2 * in + 32] = kTiny;
  rows[2 * in + 64] = -kTiny * 2.0f;
  // Output 3: exact-half ties (scale = 1.0 for Q8 when max = 127).
  std::fill_n(rows.data() + 3 * in, in, 0.0f);
  rows[3 * in + 0] = 127.0f;
  rows[3 * in + 1] = 0.5f;
  rows[3 * in + 2] = 1.5f;
  rows[3 * in + 3] = 2.5f;
  rows[3 * in + 4] = -0.5f;
  rows[3 * in + 5] = -1.5f;
  rows[3 * in + 6] = -2.5f;
  // Output 4: +m before -m (tie picks first).
  std::fill_n(rows.data() + 4 * in, in, 0.0f);
  rows[4 * in + 1] = 8.0f;
  rows[4 * in + 5] = -8.0f;
  rows[4 * in + 3] = 3.0f;
  // Output 5: -m before +m (tie picks first, Q4 value cut to 7).
  std::fill_n(rows.data() + 5 * in, in, 0.0f);
  rows[5 * in + 1] = -8.0f;
  rows[5 * in + 5] = 8.0f;
  rows[5 * in + 3] = 3.0f;
  // Output 6: denormals and the largest accepted value in separate blocks.
  std::fill_n(rows.data() + 6 * in, in, 0.0f);
  rows[6 * in + 0] = std::numeric_limits<float>::denorm_min();
  rows[6 * in + 1] = -1e-41f;
  rows[6 * in + 32] = 0x1p127f;
  rows[6 * in + 33] = -0x1p127f;
  rows[6 * in + 34] = 0x1p125f;

  for (const DType dt : {DType::Q8, DType::Q4}) {
    const auto want = ref_quantize(dt, rows, in, out);
    std::vector<std::byte> got(matrix_bytes(dt, in, out), std::byte{0xCC});
    quantize_outputs(dt, rows, in, out, 0, out, got.data());
    EXPECT_EQ(got, want) << dtype_name(dt);

    // Split into panel ranges gives identical bytes.
    std::vector<std::byte> split(matrix_bytes(dt, in, out), std::byte{0xDD});
    const Dim cuts[] = {0, 64, 128, out};
    for (std::size_t c = 0; c + 1 < std::size(cuts); ++c) {
      const Dim ob = cuts[c];
      const Dim oe = cuts[c + 1];
      const std::span<const float> part(
          rows.data() + static_cast<std::size_t>(ob * in),
          static_cast<std::size_t>((oe - ob) * in));
      quantize_outputs(dt, part, in, out, ob, oe, split.data());
    }
    EXPECT_EQ(split, got) << dtype_name(dt);

    // Check header's error bound in double for every weight.
    std::vector<float> dq(static_cast<std::size_t>(in * out));
    dequantize(dt, got.data(), in, out, dq);
    const Dim blocks = blocks_of(in);
    const std::size_t bbytes = block_bytes(dt);
    const std::size_t gb = group_bytes(dt);
    for (Dim o = 0; o < out; ++o) {
      for (Dim b = 0; b < blocks; ++b) {
        const std::byte* blk =
            got.data() + (static_cast<std::size_t>(o / kPanelOut) *
                              static_cast<std::size_t>(blocks) +
                          static_cast<std::size_t>(b)) *
                             bbytes;
        std::uint16_t s_bits = 0;
        std::memcpy(&s_bits, blk + static_cast<std::size_t>(o % kPanelOut) * 2,
                    2);
        const float sf = bf16_to_f32(s_bits);
        const double s = static_cast<double>(sf);
        double max_abs = 0.0;
        for (Dim i = 0; i < kBlockIn && b * kBlockIn + i < in; ++i) {
          max_abs = std::max(
              max_abs,
              std::fabs(static_cast<double>(rows[o * in + b * kBlockIn + i])));
        }
        for (Dim i = 0; i < kBlockIn && b * kBlockIn + i < in; ++i) {
          const Dim g = i / kGroupIn;
          const Dim k = i % kGroupIn;
          const std::byte* grp =
              blk + kScaleBytes + static_cast<std::size_t>(g) * gb;
          int code = 0;
          if (dt == DType::Q8) {
            code = static_cast<std::int8_t>(grp[(o % kPanelOut) * 4 + k]);
          } else {
            const unsigned byte =
                std::to_integer<unsigned>(grp[(o % kPanelOut) * 2 + k / 2]);
            const unsigned nib = (k % 2 == 0) ? (byte & 0x0Fu) : (byte >> 4);
            code = static_cast<int>(nib) - ((nib & 8u) ? 16 : 0);
          }
          const double w = static_cast<double>(rows[o * in + b * kBlockIn + i]);
          const double wp = static_cast<double>(code) * s;
          const float dq_val = dq[(b * kBlockIn + i) * out + o];
          ASSERT_EQ(
              std::bit_cast<std::uint32_t>(dq_val),
              std::bit_cast<std::uint32_t>(static_cast<float>(code) * sf));
          const double err = std::fabs(w - wp);
          if (max_abs < static_cast<double>(kTiny)) {
            ASSERT_EQ(err, std::fabs(w));
          } else {
            const bool cut = dt == DType::Q4 && w / s > 7.5;
            const double bound =
                cut ? std::fabs(s)
                    : 0.5 * std::fabs(s) * (1.0 + std::ldexp(1.0, -16));
            ASSERT_TRUE(std::isfinite(dq_val));
            ASSERT_LE(err, bound * (1.0 + 1e-12))
                << dtype_name(dt) << " o=" << o << " b=" << b << " i=" << i
                << " w=" << w << " wp=" << wp << " s=" << s;
          }
        }
      }
    }
  }
}

TEST(Quant, NonFiniteAndBadArgumentsThrow) {
  const Dim in = 35;
  const Dim out = 2;
  const float bads[] = {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(),
                        std::nextafter(0x1p127f, FLT_MAX), -FLT_MAX};
  const Dim positions[] = {0, in / 2, in - 1};
  for (const DType dt : {DType::Q8, DType::Q4}) {
    std::vector<std::byte> dst(matrix_bytes(dt, in, out), std::byte{0x5A});
    for (const float bad : bads) {
      for (const Dim pos : positions) {
        std::vector<float> rows(static_cast<std::size_t>(in * out), 1.0f);
        rows[static_cast<std::size_t>(pos)] = bad;
        EXPECT_THROW(quantize_outputs(dt, rows, in, out, 0, out, dst.data()),
                     std::invalid_argument)
            << dtype_name(dt) << " pos=" << pos;
      }
    }
    // Bad arguments throw before writing dst.
    std::vector<std::byte> guard(matrix_bytes(dt, 32, 64), std::byte{0x5A});
    const std::vector<float> ok(32 * 64, 1.0f);
    EXPECT_THROW(quantize_outputs(DType::F32, ok, 32, 64, 0, 64, guard.data()),
                 std::invalid_argument);
    const std::span<const float> fewer(ok.data(), 32 * 63);
    EXPECT_THROW(quantize_outputs(dt, fewer, 32, 64, 1, 64, guard.data()),
                 std::invalid_argument);
    EXPECT_THROW(quantize_outputs(dt, fewer, 32, 64, 0, 63, guard.data()),
                 std::invalid_argument);
    EXPECT_THROW(quantize_outputs(dt, std::span<const float>(ok.data(), 10), 32,
                                  64, 0, 64, guard.data()),
                 std::invalid_argument);
    for (const std::byte b : guard) EXPECT_EQ(b, std::byte{0x5A});
  }
}

TEST(Quant, ReadColumnAndDequantizeMatchExactly) {
  const Dim in = 37;
  const Dim out = 70;
  std::mt19937_64 rng{42};
  std::vector<float> rows(static_cast<std::size_t>(in * out));
  for (float& x : rows) {
    x = static_cast<float>(rng() >> 40) * (4.0f / 16777216.0f) - 2.0f;
  }

  // F32
  std::vector<float> f32_mat(static_cast<std::size_t>(in * out));
  for (Dim i = 0; i < in; ++i) {
    for (Dim o = 0; o < out; ++o) f32_mat[i * out + o] = rows[o * in + i];
  }
  std::vector<float> f32_dq(static_cast<std::size_t>(in * out));
  dequantize(DType::F32, f32_mat.data(), in, out, f32_dq);
  EXPECT_EQ(f32_dq, f32_mat);
  for (const Dim col : {Dim{0}, Dim{1}, Dim{31}, Dim{63}, Dim{64}, out - 1}) {
    std::vector<float> got(static_cast<std::size_t>(in));
    read_column(DType::F32, f32_mat.data(), in, out, col, got.data());
    for (Dim i = 0; i < in; ++i) {
      EXPECT_EQ(std::bit_cast<std::uint32_t>(got[i]),
                std::bit_cast<std::uint32_t>(f32_mat[i * out + col]));
    }
  }

  // BF16
  std::vector<std::uint16_t> bf16_mat(static_cast<std::size_t>(in * out));
  for (std::size_t i = 0; i < bf16_mat.size(); ++i) {
    bf16_mat[i] = f32_to_bf16(f32_mat[i]);
  }
  std::vector<float> bf16_dq(static_cast<std::size_t>(in * out));
  dequantize(DType::BF16, bf16_mat.data(), in, out, bf16_dq);
  for (std::size_t i = 0; i < bf16_dq.size(); ++i) {
    EXPECT_EQ(std::bit_cast<std::uint32_t>(bf16_dq[i]),
              std::bit_cast<std::uint32_t>(bf16_to_f32(bf16_mat[i])));
  }
  for (const Dim col : {Dim{0}, Dim{1}, Dim{31}, Dim{63}, Dim{64}, out - 1}) {
    std::vector<float> got(static_cast<std::size_t>(in));
    read_column(DType::BF16, bf16_mat.data(), in, out, col, got.data());
    for (Dim i = 0; i < in; ++i) {
      EXPECT_EQ(std::bit_cast<std::uint32_t>(got[i]),
                std::bit_cast<std::uint32_t>(bf16_dq[i * out + col]));
    }
  }

  // Q8 and Q4: exact equality with code * scale.
  for (const DType dt : {DType::Q8, DType::Q4}) {
    std::vector<std::byte> packed(matrix_bytes(dt, in, out));
    quantize_outputs(dt, rows, in, out, 0, out, packed.data());
    std::vector<float> dq(static_cast<std::size_t>(in * out));
    dequantize(dt, packed.data(), in, out, dq);
    EXPECT_THROW(dequantize(dt, packed.data(), in, out,
                            std::span<float>(dq.data(), dq.size() - 1)),
                 std::invalid_argument);
    const Dim blocks = blocks_of(in);
    const std::size_t bbytes = block_bytes(dt);
    const std::size_t gb = group_bytes(dt);
    for (Dim col = 0; col < out; ++col) {
      std::vector<float> got_col(static_cast<std::size_t>(in));
      read_column(dt, packed.data(), in, out, col, got_col.data());
      for (Dim i = 0; i < in; ++i) {
        const Dim b = i / kBlockIn;
        const Dim rem = i % kBlockIn;
        const Dim g = rem / kGroupIn;
        const Dim k = rem % kGroupIn;
        const std::byte* blk =
            packed.data() + (static_cast<std::size_t>(col / kPanelOut) *
                                 static_cast<std::size_t>(blocks) +
                             static_cast<std::size_t>(b)) *
                                bbytes;
        std::uint16_t s_bits = 0;
        std::memcpy(&s_bits,
                    blk + static_cast<std::size_t>(col % kPanelOut) * 2, 2);
        const float s = bf16_to_f32(s_bits);
        const std::byte* grp =
            blk + kScaleBytes + static_cast<std::size_t>(g) * gb;
        int code = 0;
        if (dt == DType::Q8) {
          code = static_cast<std::int8_t>(grp[(col % kPanelOut) * 4 + k]);
        } else {
          const unsigned byte =
              std::to_integer<unsigned>(grp[(col % kPanelOut) * 2 + k / 2]);
          const unsigned nib = (k % 2 == 0) ? (byte & 0x0Fu) : (byte >> 4);
          code = static_cast<int>(nib) - ((nib & 8u) ? 16 : 0);
        }
        const float want = static_cast<float>(code) * s;
        EXPECT_EQ(std::bit_cast<std::uint32_t>(dq[i * out + col]),
                  std::bit_cast<std::uint32_t>(want));
        EXPECT_EQ(std::bit_cast<std::uint32_t>(got_col[i]),
                  std::bit_cast<std::uint32_t>(want));
      }
    }
  }
}

TEST(Quant, Bf16RoundTripAndAllPatterns) {
  for (std::uint32_t h = 0; h <= 0xFFFFu; ++h) {
    const auto h16 = static_cast<std::uint16_t>(h);
    const float exact = bf16_to_f32(h16);
    const bool is_nan = (h & 0x7FFFu) > 0x7F80u;
    if (!is_nan) {
      EXPECT_EQ(f32_to_bf16(exact), h16) << "h=" << h;
    } else {
      const float back = bf16_to_f32(f32_to_bf16(exact));
      EXPECT_TRUE(std::isnan(back));
    }
    const std::uint32_t base = h << 16;
    const std::uint32_t offsets[] = {0u,      1u,      0x7FFFu,
                                     0x8000u, 0x8001u, 0xFFFFu};
    for (const std::uint32_t off : offsets) {
      const float v = std::bit_cast<float>(base | off);
      const std::uint16_t got = f32_to_bf16(v);
      const std::uint16_t want = ref_f32_to_bf16(v);
      if (std::isnan(v)) {
        EXPECT_TRUE(std::isnan(bf16_to_f32(got)));
      } else {
        EXPECT_EQ(got, want) << "h=" << h << " off=" << off;
      }
    }
  }
}

}  // namespace
}  // namespace forge::quant
