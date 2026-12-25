// Bit-exactness, boundary, canary, extreme, error-bound and concurrency tests
// for the CPU Q8 and Q4 matmul kernels (ADR 0018). Built with
// -ffp-contract=off.

#include "cpu/quant_kernels.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <forge/quant.hpp>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace forge::cpu {
namespace {

std::vector<int> thread_counts() {
  const int cores = static_cast<int>(std::thread::hardware_concurrency());
  return {1, 2, 3, cores + 3};
}

std::vector<float> random_floats(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng{seed};
  std::vector<float> v(n);
  for (float& x : v) {
    x = static_cast<float>(rng() >> 40) * (4.0f / 16777216.0f) - 2.0f;
  }
  return v;
}

std::vector<std::byte> make_packed_weights(DType dtype,
                                           const std::vector<float>& rows,
                                           Dim in, Dim out) {
  std::vector<std::byte> w(quant::matrix_bytes(dtype, in, out), std::byte{0});
  quant::quantize_outputs(dtype, rows, in, out, 0, out, w.data());
  return w;
}

// Straightforward reference from steps 1 and 2 of quant_kernels.hpp.
std::vector<float> ref_quant_matmul(DType dtype, const float* a, Dim lda,
                                    const std::byte* w, Dim m, Dim in,
                                    Dim out) {
  const Dim blocks = quant::blocks_of(in);
  const std::size_t bbytes = quant::block_bytes(dtype);
  const std::size_t gb = quant::group_bytes(dtype);
  std::vector<float> c(static_cast<std::size_t>(m * out), 0.0f);
  if (in == 0) return c;

  std::vector<std::int8_t> xq(static_cast<std::size_t>(blocks * 32), 0);
  std::vector<float> xs(static_cast<std::size_t>(blocks), 0.0f);

  for (Dim r = 0; r < m; ++r) {
    const float* row = a + static_cast<std::size_t>(r * lda);
    for (Dim b = 0; b < blocks; ++b) {
      float mx = 0.0f;
      bool nonfinite = false;
      for (Dim i = 0; i < quant::kBlockIn; ++i) {
        const Dim idx = b * quant::kBlockIn + i;
        const float v = idx < in ? row[idx] : 0.0f;
        if (!std::isfinite(v)) {
          nonfinite = true;
        } else {
          mx = std::max(mx, std::fabs(v));
        }
      }
      if (nonfinite) {
        xs[b] = std::numeric_limits<float>::quiet_NaN();
        std::fill_n(xq.data() + b * 32, 32, std::int8_t{0});
      } else if (mx < quant::kTiny) {
        xs[b] = 0.0f;
        std::fill_n(xq.data() + b * 32, 32, std::int8_t{0});
      } else {
        xs[b] = mx / 127.0f;
        const float inv = 127.0f / mx;
        for (Dim i = 0; i < quant::kBlockIn; ++i) {
          const Dim idx = b * quant::kBlockIn + i;
          const float v = idx < in ? row[idx] : 0.0f;
          xq[b * 32 + i] = static_cast<std::int8_t>(std::rint(v * inv));
        }
      }
    }

    for (Dim o = 0; o < out; ++o) {
      float acc = 0.0f;
      const Dim p = o / quant::kPanelOut;
      const Dim ol = o % quant::kPanelOut;
      for (Dim b = 0; b < blocks; ++b) {
        const std::byte* blk = w + (static_cast<std::size_t>(p) *
                                        static_cast<std::size_t>(blocks) +
                                    static_cast<std::size_t>(b)) *
                                       bbytes;
        std::uint16_t s_bits = 0;
        std::memcpy(&s_bits, blk + static_cast<std::size_t>(ol) * 2, 2);
        const float sw = quant::bf16_to_f32(s_bits);
        std::int32_t sum = 0;
        for (Dim i = 0; i < quant::kBlockIn; ++i) {
          const Dim g = i / quant::kGroupIn;
          const Dim k = i % quant::kGroupIn;
          const std::byte* grp =
              blk + quant::kScaleBytes + static_cast<std::size_t>(g) * gb;
          int wc = 0;
          if (dtype == DType::Q8) {
            wc = static_cast<std::int8_t>(grp[ol * 4 + k]);
          } else {
            const unsigned byte =
                std::to_integer<unsigned>(grp[ol * 2 + k / 2]);
            const unsigned nib = (k % 2 == 0) ? (byte & 0x0Fu) : (byte >> 4);
            wc = static_cast<int>(nib) - ((nib & 8u) ? 16 : 0);
          }
          sum += static_cast<std::int32_t>(xq[b * 32 + i]) * wc;
        }
        acc = std::fma(static_cast<float>(sum) * xs[b], sw, acc);
      }
      c[static_cast<std::size_t>(r * out + o)] = acc;
    }
  }
  return c;
}

Dim first_diff(const float* got, const float* want, Dim n) {
  for (Dim i = 0; i < n; ++i) {
    if (std::isnan(got[i]) && std::isnan(want[i])) continue;
    if (std::bit_cast<std::uint32_t>(got[i]) !=
        std::bit_cast<std::uint32_t>(want[i])) {
      return i;
    }
  }
  return -1;
}

TEST(QuantKernels, ListIsUsable) {
  const auto kernels = quant_kernels();
  ASSERT_FALSE(kernels.empty());
  for (const QuantKernel& k : kernels) {
    std::printf("quant kernel %s%s\n", k.name,
                k.streaming ? " (streaming)" : "");
    EXPECT_NE(k.row_q8, nullptr);
    EXPECT_NE(k.row_q4, nullptr);
    EXPECT_NE(k.tile_q8, nullptr);
    EXPECT_NE(k.tile_q4, nullptr);
  }
}

TEST(QuantKernels, ScratchBytesMonotonic) {
  EXPECT_EQ(quant_scratch_bytes(0, 32), 0u);
  EXPECT_EQ(quant_scratch_bytes(1, 0), 0u);
  const Dim ms[] = {1, 2, 15, 16, 17, 32, 33, 64};
  const Dim ins[] = {1, 31, 32, 33, 64, 65, 200, 896};
  for (const Dim in : ins) {
    std::size_t prev = 0;
    for (const Dim m : ms) {
      const std::size_t cur = quant_scratch_bytes(m, in);
      EXPECT_EQ(cur % 64u, 0u);
      EXPECT_GE(cur, prev);
      prev = cur;
    }
  }
  for (const Dim m : ms) {
    std::size_t prev = 0;
    for (const Dim in : ins) {
      const std::size_t cur = quant_scratch_bytes(m, in);
      EXPECT_GE(cur, prev);
      prev = cur;
    }
  }
}

TEST(QuantKernels, MatchesReferenceBitForBit) {
  const Dim shapes[][2] = {
      {1, 1},   {3, 3},   {31, 31},  {32, 64},  {33, 63},
      {33, 65}, {65, 33}, {64, 200}, {200, 64}, {200, 200},
  };
  const Dim ms[] = {1, 2, 3, 15, 16, 17, 33};
  const auto threads_list = thread_counts();

  for (const DType dt : {DType::Q8, DType::Q4}) {
    for (const auto& sh : shapes) {
      const Dim in = sh[0];
      const Dim out = sh[1];
      const auto w_rows =
          random_floats(static_cast<std::size_t>(in * out), 10 + in * 97 + out);
      const auto w = make_packed_weights(dt, w_rows, in, out);
      for (const Dim m : ms) {
        const Dim lda = in + 5;
        const Dim ldc = out + 7;
        const auto a_raw =
            random_floats(static_cast<std::size_t>(m * in), 20 + m * 31 + in);
        std::vector<float> a(static_cast<std::size_t>(m * lda), 99.0f);
        for (Dim r = 0; r < m; ++r) {
          std::copy_n(a_raw.data() + r * in, in, a.data() + r * lda);
        }
        const auto want =
            ref_quant_matmul(dt, a.data(), lda, w.data(), m, in, out);
        std::vector<std::byte> scratch(quant_scratch_bytes(m, in));
        for (const QuantKernel& k : quant_kernels()) {
          for (const int t : threads_list) {
            std::vector<float> c(static_cast<std::size_t>(m * ldc), -77.0f);
            quant_matmul_run(k, dt, a.data(), lda, w.data(), c.data(), ldc, m,
                             in, out, t, scratch.data(), 1);
            for (Dim r = 0; r < m; ++r) {
              ASSERT_EQ(
                  first_diff(c.data() + r * ldc, want.data() + r * out, out),
                  -1)
                  << k.name << " " << dtype_name(dt) << " m=" << m
                  << " in=" << in << " out=" << out << " t=" << t << " r=" << r;
            }
          }
        }
      }
    }
  }
}

TEST(QuantKernels, LargeShapeAndDispatchThresholds) {
  const Dim in = 896;
  const Dim out = 1000;
  const auto w_rows = random_floats(static_cast<std::size_t>(in * out), 777);
  for (const DType dt : {DType::Q8, DType::Q4}) {
    const auto w = make_packed_weights(dt, w_rows, in, out);
    for (const Dim m : {1, 2, 16, 17}) {
      const auto a = random_floats(static_cast<std::size_t>(m * in), 888 + m);
      const auto want =
          ref_quant_matmul(dt, a.data(), in, w.data(), m, in, out);
      std::vector<std::byte> scratch(quant_scratch_bytes(m, in));
      std::vector<float> c(static_cast<std::size_t>(m * out), 0.0f);
      // The same kernel at every thread count: SME2 where there is one.
      for (const int t : {1, 2, 4, 8}) {
        quant_matmul_dispatch(dt, a.data(), in, w.data(), c.data(), out, m, in,
                              out, t, scratch.data());
        ASSERT_EQ(first_diff(c.data(), want.data(), m * out), -1)
            << dtype_name(dt) << " m=" << m << " t=" << t;
      }
    }
  }
  // Tiny shape below SME2 streaming threshold (4096 * 16).
  const Dim tin = 33, tout = 65;
  const auto tw_rows = random_floats(static_cast<std::size_t>(tin * tout), 999);
  for (const DType dt : {DType::Q8, DType::Q4}) {
    const auto tw = make_packed_weights(dt, tw_rows, tin, tout);
    const auto ta = random_floats(static_cast<std::size_t>(3 * tin), 1001);
    const auto want =
        ref_quant_matmul(dt, ta.data(), tin, tw.data(), 3, tin, tout);
    std::vector<std::byte> scratch(quant_scratch_bytes(3, tin));
    std::vector<float> c(static_cast<std::size_t>(3 * tout), 0.0f);
    quant_matmul_dispatch(dt, ta.data(), tin, tw.data(), c.data(), tout, 3, tin,
                          tout, 1, scratch.data());
    EXPECT_EQ(first_diff(c.data(), want.data(), 3 * tout), -1);
  }
}

TEST(QuantKernels, ZeroInAndRowDivisionAndCanaries) {
  constexpr std::byte kScratchGuard{0xA5};
  constexpr float kOutGuard = -12345.5f;
  const Dim m = 33, in = 67, out = 69;
  const Dim ldc = out + 11;
  const auto w_rows = random_floats(static_cast<std::size_t>(in * out), 501);
  const auto a = random_floats(static_cast<std::size_t>(m * in), 502);

  for (const DType dt : {DType::Q8, DType::Q4}) {
    const auto w = make_packed_weights(dt, w_rows, in, out);
    const std::size_t need = quant_scratch_bytes(m, in);
    const std::size_t pad = 128;
    std::vector<std::byte> scratch(need + 2 * pad, kScratchGuard);
    const std::size_t c_pad = 64;
    std::vector<float> c(c_pad + static_cast<std::size_t>(m * ldc) + c_pad,
                         kOutGuard);
    float* out_ptr = c.data() + c_pad;

    for (const QuantKernel& k : quant_kernels()) {
      std::fill(c.begin(), c.end(), kOutGuard);
      std::fill(scratch.begin(), scratch.end(), kScratchGuard);
      quant_matmul_run(k, dt, a.data(), in, w.data(), out_ptr, ldc, m, in, out,
                       3, scratch.data() + pad, 1);

      // Scratch canaries untouched.
      for (std::size_t i = 0; i < pad; ++i) {
        ASSERT_EQ(scratch[i], kScratchGuard);
        ASSERT_EQ(scratch[pad + need + i], kScratchGuard);
      }
      // Output canaries before, after and between strided rows untouched.
      for (std::size_t i = 0; i < c_pad; ++i) {
        ASSERT_EQ(c[i], kOutGuard);
        ASSERT_EQ(c[c_pad + static_cast<std::size_t>(m * ldc) + i], kOutGuard);
      }
      for (Dim r = 0; r < m; ++r) {
        for (Dim col = out; col < ldc; ++col) {
          ASSERT_EQ(out_ptr[r * ldc + col], kOutGuard);
        }
      }

      // Dividing m rows into separate calls gives identical bits.
      std::vector<float> split(static_cast<std::size_t>(m * ldc), kOutGuard);
      const Dim cuts[] = {0, 1, 2, 17, 18, m};
      for (std::size_t i = 0; i + 1 < std::size(cuts); ++i) {
        const Dim r0 = cuts[i];
        const Dim mr = cuts[i + 1] - r0;
        quant_matmul_run(k, dt, a.data() + r0 * in, in, w.data(),
                         split.data() + r0 * ldc, ldc, mr, in, out, 2,
                         scratch.data() + pad, 1);
      }
      for (Dim r = 0; r < m; ++r) {
        ASSERT_EQ(first_diff(split.data() + r * ldc, out_ptr + r * ldc, out),
                  -1)
            << k.name << " " << dtype_name(dt) << " r=" << r;
      }

      // in == 0 gives positive zeros.
      std::vector<float> z(static_cast<std::size_t>(m * ldc), -1.0f);
      quant_matmul_run(k, dt, nullptr, 0, w.data(), z.data(), ldc, m, 0, out, 2,
                       scratch.data() + pad, 1);
      for (Dim r = 0; r < m; ++r) {
        for (Dim col = 0; col < out; ++col) {
          EXPECT_EQ(std::bit_cast<std::uint32_t>(z[r * ldc + col]), 0u);
        }
      }
    }
  }
}

TEST(QuantKernels, ExtremesAndNonFiniteRows) {
  const Dim m = 17;
  const Dim in = 64;
  const Dim out = 65;
  std::vector<std::byte> scratch(quant_scratch_bytes(m, in));

  // Worst-case integer block sums: codes all -127 / 127 (Q8) or -8 (Q4) with
  // inputs all at extreme magnitude.
  for (const DType dt : {DType::Q8, DType::Q4}) {
    const float wval = dt == DType::Q8 ? 127.0f : -8.0f;
    std::vector<float> w_rows(static_cast<std::size_t>(in * out), wval);
    const auto w = make_packed_weights(dt, w_rows, in, out);
    std::vector<float> a(static_cast<std::size_t>(m * in), -127.0f);
    for (Dim r = 0; r < m; ++r) {
      if (r == 1) std::fill_n(a.data() + r * in, in, 127.0f);
      if (r == 2) std::fill_n(a.data() + r * in, in, 0.0f);
      if (r == 3) std::fill_n(a.data() + r * in, in, quant::kTiny * 0.5f);
      if (r == 4) std::fill_n(a.data() + r * in, in, quant::kTiny * 2.0f);
    }
    // Single-row non-finite values: only that row becomes NaN.
    a[5 * in + 7] = std::numeric_limits<float>::quiet_NaN();
    a[6 * in + 31] = std::numeric_limits<float>::infinity();
    a[7 * in + 63] = -std::numeric_limits<float>::infinity();

    const auto want = ref_quant_matmul(dt, a.data(), in, w.data(), m, in, out);
    for (const QuantKernel& k : quant_kernels()) {
      std::vector<float> c(static_cast<std::size_t>(m * out), 0.0f);
      quant_matmul_run(k, dt, a.data(), in, w.data(), c.data(), out, m, in, out,
                       2, scratch.data(), 1);
      ASSERT_EQ(first_diff(c.data(), want.data(), m * out), -1)
          << k.name << " " << dtype_name(dt);
      for (const Dim bad_row : {5, 6, 7}) {
        for (Dim col = 0; col < out; ++col) {
          ASSERT_TRUE(std::isnan(c[bad_row * out + col])) << k.name;
        }
      }
      for (Dim col = 0; col < out; ++col) {
        ASSERT_FALSE(std::isnan(c[0 * out + col]));
        ASSERT_EQ(c[2 * out + col], 0.0f);
        ASSERT_EQ(c[3 * out + col], 0.0f);
      }
    }
  }
}

TEST(QuantKernels, ErrorDecompositionMatchesBounds) {
  const Dim m = 16;
  const Dim in = 256;
  const Dim out = 128;
  const auto w_rows = random_floats(static_cast<std::size_t>(in * out), 314);
  const auto a = random_floats(static_cast<std::size_t>(m * in), 271);
  const Dim blocks = quant::blocks_of(in);
  std::vector<std::byte> scratch(quant_scratch_bytes(m, in));

  double max_w_ratio = 0.0;
  double max_x_ratio = 0.0;
  double max_a_ratio = 0.0;

  for (const DType dt : {DType::Q8, DType::Q4}) {
    const auto w = make_packed_weights(dt, w_rows, in, out);
    std::vector<float> dq(static_cast<std::size_t>(in * out));
    quant::dequantize(dt, w.data(), in, out, dq);
    std::vector<float> got(static_cast<std::size_t>(m * out));
    quant_matmul_dispatch(dt, a.data(), in, w.data(), got.data(), out, m, in,
                          out, 1, scratch.data());

    std::vector<std::int8_t> xq(static_cast<std::size_t>(blocks * 32));
    std::vector<float> xs(static_cast<std::size_t>(blocks));
    const std::size_t bbytes = quant::block_bytes(dt);

    for (Dim r = 0; r < m; ++r) {
      quantize_input(a.data() + r * in, in, xq.data(), xs.data());
      for (Dim o = 0; o < out; ++o) {
        double exact_orig = 0.0;
        double exact_w = 0.0;
        double exact_wx = 0.0;
        double sum_abs_terms = 0.0;
        double w_bound = 0.0;
        double x_bound = 0.0;

        for (Dim b = 0; b < blocks; ++b) {
          const std::byte* blk =
              w.data() + (static_cast<std::size_t>(o / quant::kPanelOut) *
                              static_cast<std::size_t>(blocks) +
                          static_cast<std::size_t>(b)) *
                             bbytes;
          std::uint16_t s_bits = 0;
          std::memcpy(&s_bits,
                      blk + static_cast<std::size_t>(o % quant::kPanelOut) * 2,
                      2);
          const double sw = static_cast<double>(quant::bf16_to_f32(s_bits));
          const double sx = static_cast<double>(xs[b]);
          const double wb = dt == DType::Q4 ? std::fabs(sw)
                                            : 0.5 * std::fabs(sw) *
                                                  (1.0 + std::ldexp(1.0, -16));
          const double xb = 0.5 * sx * (1.0 + std::ldexp(1.0, -16));
          double block_term = 0.0;
          for (Dim i = 0; i < quant::kBlockIn; ++i) {
            const Dim idx = b * quant::kBlockIn + i;
            const double orig_w = static_cast<double>(w_rows[o * in + idx]);
            const double wp = static_cast<double>(dq[idx * out + o]);
            const double xv = static_cast<double>(a[r * in + idx]);
            const double xp = static_cast<double>(xq[b * 32 + i]) * sx;
            exact_orig += xv * orig_w;
            exact_w += xv * wp;
            const double term = xp * wp;
            exact_wx += term;
            block_term += term;
            w_bound += std::fabs(xv) * wb;
            x_bound += xb * std::fabs(wp);
          }
          sum_abs_terms += std::fabs(block_term);
        }
        const double w_err = std::fabs(exact_w - exact_orig);
        const double x_err = std::fabs(exact_wx - exact_w);
        const double a_err =
            std::fabs(static_cast<double>(got[r * out + o]) - exact_wx);
        const double a_bound = static_cast<double>(blocks + 2) *
                               std::ldexp(1.0, -24) * sum_abs_terms *
                               (1.0 + 1e-6);
        ASSERT_LE(w_err, w_bound * (1.0 + 1e-12));
        ASSERT_LE(x_err, x_bound * (1.0 + 1e-12));
        ASSERT_LE(a_err, a_bound);
        if (w_bound > 0.0) max_w_ratio = std::max(max_w_ratio, w_err / w_bound);
        if (x_bound > 0.0) max_x_ratio = std::max(max_x_ratio, x_err / x_bound);
        if (a_bound > 0.0) max_a_ratio = std::max(max_a_ratio, a_err / a_bound);
      }
    }
  }
  std::printf("quant error ratios weight=%.4f input=%.4f arith=%.4f\n",
              max_w_ratio, max_x_ratio, max_a_ratio);
}

TEST(QuantKernels, ConcurrentCallersMatchSoloRuns) {
  const Dim m = 18;
  const Dim in = 256;
  const Dim out = 513;
  const auto w_rows = random_floats(static_cast<std::size_t>(in * out), 4242);
  const auto a = random_floats(static_cast<std::size_t>(m * in), 4343);
  const auto w = make_packed_weights(DType::Q4, w_rows, in, out);

  std::vector<std::byte> solo_scratch(quant_scratch_bytes(m, in));
  std::vector<float> solo(static_cast<std::size_t>(m * out));
  quant_matmul_dispatch(DType::Q4, a.data(), in, w.data(), solo.data(), out, m,
                        in, out, 2, solo_scratch.data());

  int wrong[2] = {0, 0};
  auto worker = [&](int id) {
    std::vector<std::byte> scratch(quant_scratch_bytes(m, in));
    std::vector<float> c(static_cast<std::size_t>(m * out));
    for (int rep = 0; rep < 8; ++rep) {
      quant_matmul_dispatch(DType::Q4, a.data(), in, w.data(), c.data(), out, m,
                            in, out, 2, scratch.data());
      if (first_diff(c.data(), solo.data(), m * out) >= 0) ++wrong[id];
    }
  };
  std::thread t0(worker, 0);
  std::thread t1(worker, 1);
  t0.join();
  t1.join();
  EXPECT_EQ(wrong[0], 0);
  EXPECT_EQ(wrong[1], 0);
}

}  // namespace
}  // namespace forge::cpu
