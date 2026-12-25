#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <forge/accelerators/metal.hpp>
#include <forge/dtype.hpp>
#include <forge/quant.hpp>
#include <forge/shape.hpp>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "commands.hpp"
#include "fixtures.hpp"
#include "metal_test_util.hpp"

namespace forge::metal {
namespace {

constexpr forge::testing::ToleranceRow kMetalMatmulRow{
    "metal_matmul",
    2e-5,
    1e-5,
    forge::testing::ReductionClass::Deep,
    forge::testing::NonFinitePolicy::Undeclared,
    "benign N(0,1) inputs"};

constexpr std::size_t kGuardBytes = 64;
constexpr std::size_t kGuardFloats = kGuardBytes / sizeof(float);
constexpr std::uint32_t kOutputGuardBits = 0x7FC0BEEFu;
constexpr DType kQuantDTypes[] = {DType::BF16, DType::Q8, DType::Q4};

float nan_guard_value() { return std::numeric_limits<float>::quiet_NaN(); }

float output_guard_value() {
  float v = 0.0f;
  std::memcpy(&v, &kOutputGuardBits, sizeof(v));
  return v;
}

std::uint32_t float_bits(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

std::uint64_t splitmix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

void fill_normal(float* dst, std::size_t count, std::uint64_t seed) {
  std::uint64_t state = seed;
  for (std::size_t i = 0; i < count; ++i) {
    const double u = (static_cast<double>(splitmix64(state) >> 11) + 1.0) *
                     (1.0 / 9007199254740992.0);
    const double w = static_cast<double>(splitmix64(state) >> 11) *
                     (1.0 / 9007199254740992.0);
    dst[i] = static_cast<float>(std::sqrt(-2.0 * std::log(u)) *
                                std::cos(2.0 * std::numbers::pi * w));
  }
}

void matmul_ref(const float* a, const float* w, double* out, Dim m, Dim k,
                Dim n) {
  const std::size_t mn = static_cast<std::size_t>(m) * n;
  std::fill(out, out + mn, 0.0);
  for (Dim r = 0; r < m; ++r) {
    double* out_row = out + static_cast<std::size_t>(r) * n;
    for (Dim i = 0; i < k; ++i) {
      const double av =
          static_cast<double>(a[static_cast<std::size_t>(r) * k + i]);
      const float* w_row = w + static_cast<std::size_t>(i) * n;
      for (Dim c = 0; c < n; ++c) {
        out_row[c] += av * static_cast<double>(w_row[c]);
      }
    }
  }
}

struct ScopedBytes {
  Allocator& alloc;
  void* ptr = nullptr;
  std::size_t bytes = 0;

  ScopedBytes(Allocator& a, std::size_t n) : alloc(a), bytes(n) {
    ptr = alloc.allocate(bytes, kTensorAlignment);
  }
  ~ScopedBytes() { alloc.deallocate(ptr, bytes, kTensorAlignment); }
  ScopedBytes(const ScopedBytes&) = delete;
  ScopedBytes& operator=(const ScopedBytes&) = delete;

  std::byte* data() { return static_cast<std::byte*>(ptr); }
  float* floats() { return static_cast<float*>(ptr); }
};

void encode_matrix(DType dtype, const std::vector<float>& src_row_major, Dim k,
                   Dim n, std::byte* dst, std::vector<float>& deq) {
  const std::size_t kn = static_cast<std::size_t>(k) * n;
  if (dtype == DType::BF16) {
    auto* out = reinterpret_cast<std::uint16_t*>(dst);
    for (std::size_t i = 0; i < kn; ++i) {
      out[i] = quant::f32_to_bf16(src_row_major[i]);
    }
  } else {
    std::vector<float> rows(kn);
    for (Dim i = 0; i < k; ++i) {
      for (Dim c = 0; c < n; ++c) {
        rows[static_cast<std::size_t>(c) * k + i] =
            src_row_major[static_cast<std::size_t>(i) * n + c];
      }
    }
    quant::quantize_outputs(dtype, rows, k, n, 0, n, dst);
  }
  deq.resize(kn);
  quant::dequantize(dtype, dst, k, n, deq);
}

std::string shape_label(DType dtype, Dim m, Dim k, Dim n, bool with_bias) {
  std::ostringstream os;
  os << dtype_name(dtype) << " " << m << "x" << k << "x" << n
     << " bias=" << (with_bias ? "1" : "0");
  return os.str();
}

void check_guard_floats(const float* base, std::size_t payload_floats,
                        const std::string& label, Dim m, Dim n) {
  for (std::size_t i = 0; i < kGuardFloats; ++i) {
    std::uint32_t before = 0;
    std::uint32_t after = 0;
    std::memcpy(&before, base + i, sizeof(before));
    std::memcpy(&after, base + kGuardFloats + payload_floats + i,
                sizeof(after));
    ASSERT_EQ(before, kOutputGuardBits)
        << label << " leading guard pos=" << i << " got=0x" << std::hex
        << before << " want=0x" << kOutputGuardBits << std::dec;
    ASSERT_EQ(after, kOutputGuardBits)
        << label << " trailing guard pos=" << i << " (past " << m << "x" << n
        << ") got=0x" << std::hex << after << " want=0x" << kOutputGuardBits
        << std::dec;
  }
}

void check_close_detailed(const float* got_f32, const std::vector<double>& want,
                          const std::string& label, Dim n) {
  std::vector<double> got(want.size());
  for (std::size_t i = 0; i < want.size(); ++i) {
    got[i] = static_cast<double>(got_f32[i]);
  }
  const auto report =
      forge::testing::evaluate_close(label.c_str(), got, want, kMetalMatmulRow);
  if (!report.pass) {
    double scale = 0.0;
    for (const double v : want) {
      if (std::isfinite(v)) scale = std::max(scale, std::abs(v));
    }
    const double atol = kMetalMatmulRow.atol_scale * scale;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double d = std::abs(got[i] - want[i]);
      const double bound = atol + kMetalMatmulRow.rtol * std::abs(want[i]);
      if (!std::isfinite(got[i]) || !std::isfinite(want[i]) || d > bound) {
        const Dim r = static_cast<Dim>(i / static_cast<std::size_t>(n));
        const Dim c = static_cast<Dim>(i % static_cast<std::size_t>(n));
        FAIL() << label << " pos=(" << r << "," << c << ") got=" << got_f32[i]
               << " (0x" << std::hex << float_bits(got_f32[i]) << std::dec
               << ") want=" << want[i] << " diff=" << d << " bound=" << bound
               << " detail=" << report.detail;
      }
    }
    FAIL() << label << ": " << report.detail;
  }
}

void expect_exact_values(const float* got, const float* want, Dim m, Dim n,
                         const std::string& label) {
  for (Dim r = 0; r < m; ++r) {
    for (Dim c = 0; c < n; ++c) {
      const std::size_t idx = static_cast<std::size_t>(r) * n + c;
      const float g = got[idx];
      const float w = want[idx];
      // Allow +0.0f and -0.0f to match; non-zero values must match bit-exact.
      const bool both_zero = (g == 0.0f && w == 0.0f);
      if (!both_zero && float_bits(g) != float_bits(w)) {
        FAIL() << label << " pos=(" << r << "," << c << ") got=" << g << " (0x"
               << std::hex << float_bits(g) << ") want=" << w << " (0x"
               << float_bits(w) << ")" << std::dec;
      }
    }
  }
}

TEST(MetalQuantMatmulTest, ShapeSweepBF16Q8Q4) {
  FORGE_METAL_CONTEXT(ctx);

  struct Shape {
    Dim m;
    Dim k;
    Dim n;
  };
  const std::vector<Shape> shapes = {
      {1, 1, 1},     {1, 7, 7},      {1, 31, 31},    {1, 32, 32},
      {1, 33, 33},   {1, 64, 63},    {1, 64, 64},    {1, 64, 65},
      {1, 200, 200}, {1, 896, 1000}, {2, 1, 65},     {2, 31, 63},
      {2, 33, 33},   {15, 7, 31},    {15, 32, 64},   {15, 200, 200},
      {16, 31, 32},  {16, 33, 65},   {16, 64, 1000}, {17, 1, 1},
      {17, 32, 63},  {17, 64, 64},   {17, 200, 7},   {40, 7, 33},
      {40, 31, 65},  {40, 33, 200},  {40, 64, 64},   {40, 896, 1000},
  };

  std::size_t max_a = 0;
  std::size_t max_b = 0;
  std::size_t max_o = 0;
  std::size_t max_w_bytes = 0;
  for (const auto& s : shapes) {
    max_a = std::max<std::size_t>(
        max_a, static_cast<std::size_t>(s.m) * static_cast<std::size_t>(s.k));
    max_b = std::max<std::size_t>(max_b, static_cast<std::size_t>(s.n));
    max_o = std::max<std::size_t>(
        max_o, static_cast<std::size_t>(s.m) * static_cast<std::size_t>(s.n));
    max_w_bytes = std::max<std::size_t>(
        max_w_bytes, quant::matrix_bytes(DType::Q8, s.k, s.n));
    max_w_bytes = std::max<std::size_t>(
        max_w_bytes, static_cast<std::size_t>(s.k) *
                         static_cast<std::size_t>(s.n) * sizeof(float));
  }

  ScopedBytes a_buf(ctx->allocator(), (max_a + 2 * kGuardFloats) * 4);
  ScopedBytes w_buf(ctx->allocator(), max_w_bytes);
  ScopedBytes wf_buf(ctx->allocator(), max_w_bytes);
  ScopedBytes b_buf(ctx->allocator(), (max_b + 2 * kGuardFloats) * 4);
  ScopedBytes o_buf(ctx->allocator(), (max_o + 2 * kGuardFloats) * 4);
  ScopedBytes of_buf(ctx->allocator(), (max_o + 2 * kGuardFloats) * 4);

  std::vector<float> src_w;
  std::vector<float> deq_w;
  std::vector<double> want;
  std::vector<double> want_bias;

  std::uint64_t seed = 0x51A7BEEFULL;
  for (const auto& s : shapes) {
    const std::size_t a_n = static_cast<std::size_t>(s.m) * s.k;
    const std::size_t w_n = static_cast<std::size_t>(s.k) * s.n;
    const std::size_t b_n = static_cast<std::size_t>(s.n);
    const std::size_t o_n = static_cast<std::size_t>(s.m) * s.n;

    float* a_ptr = a_buf.floats() + kGuardFloats;
    float* b_ptr = b_buf.floats() + kGuardFloats;
    float* o_ptr = o_buf.floats() + kGuardFloats;
    float* of_ptr = of_buf.floats() + kGuardFloats;

    std::fill(a_buf.floats(), a_buf.floats() + a_n + 2 * kGuardFloats,
              nan_guard_value());
    std::fill(b_buf.floats(), b_buf.floats() + b_n + 2 * kGuardFloats,
              nan_guard_value());
    fill_normal(a_ptr, a_n, seed);
    fill_normal(b_ptr, b_n, seed + 19);
    src_w.resize(w_n);
    fill_normal(src_w.data(), w_n, seed + 37);
    seed += 131;

    const auto a_ref = *find(*ctx, a_ptr, a_n * sizeof(float));
    const auto b_ref = *find(*ctx, b_ptr, b_n * sizeof(float));
    const auto o_ref = *find(*ctx, o_ptr, o_n * sizeof(float));
    const auto of_ref = *find(*ctx, of_ptr, o_n * sizeof(float));

    for (const DType dt : kQuantDTypes) {
      const std::size_t wb = quant::matrix_bytes(dt, s.k, s.n);
      encode_matrix(dt, src_w, s.k, s.n, w_buf.data(), deq_w);
      const Weight w_arg{*find(*ctx, w_buf.data(), wb), dt};

      want.resize(o_n);
      matmul_ref(a_ptr, deq_w.data(), want.data(), s.m, s.k, s.n);
      want_bias.resize(o_n);
      for (Dim r = 0; r < s.m; ++r) {
        for (Dim c = 0; c < s.n; ++c) {
          want_bias[static_cast<std::size_t>(r) * s.n + c] =
              want[static_cast<std::size_t>(r) * s.n + c] +
              static_cast<double>(b_ptr[c]);
        }
      }

      if (dt == DType::BF16) {
        std::memcpy(wf_buf.data(), deq_w.data(), w_n * sizeof(float));
      }
      const Weight wf_arg{*find(*ctx, wf_buf.data(), w_n * sizeof(float)),
                          DType::F32};

      for (const bool with_bias : {false, true}) {
        const std::string label = shape_label(dt, s.m, s.k, s.n, with_bias);
        std::fill(o_buf.floats(), o_buf.floats() + o_n + 2 * kGuardFloats,
                  output_guard_value());
        GpuCounters counters;
        Commands cmd(*ctx);
        cmd.matmul(a_ref, w_arg, o_ref, s.m, s.k, s.n,
                   with_bias ? b_ref : Ref{});
        cmd.run(counters);

        check_guard_floats(o_buf.floats(), o_n, label, s.m, s.n);
        if (HasFatalFailure()) return;
        check_close_detailed(o_ptr, with_bias ? want_bias : want, label, s.n);
        if (HasFatalFailure()) return;

        if (dt == DType::BF16) {
          Commands cmd_f32(*ctx);
          cmd_f32.matmul(a_ref, wf_arg, of_ref, s.m, s.k, s.n,
                         with_bias ? b_ref : Ref{});
          cmd_f32.run(counters);
          for (Dim r = 0; r < s.m; ++r) {
            for (Dim c = 0; c < s.n; ++c) {
              const std::size_t idx = static_cast<std::size_t>(r) * s.n + c;
              ASSERT_EQ(float_bits(o_ptr[idx]), float_bits(of_ptr[idx]))
                  << label << " bf16_vs_f32 pos=(" << r << "," << c
                  << ") got=" << o_ptr[idx] << " (0x" << std::hex
                  << float_bits(o_ptr[idx]) << ") f32=" << of_ptr[idx] << " (0x"
                  << float_bits(of_ptr[idx]) << ")" << std::dec;
            }
          }
        }
      }
    }
  }
}

TEST(MetalQuantMatmulTest, FourByteAlignedOffsets) {
  FORGE_METAL_CONTEXT(ctx);

  const Dim k = 67;
  const Dim n = 131;
  // Byte offsets that are multiples of 4 but not 16.
  const std::size_t a_off_f = 1;
  const std::size_t b_off_f = 4099;
  const std::size_t o_off_f = 8197;
  const std::size_t total_f = o_off_f + 40 * static_cast<std::size_t>(n) + 64;

  ScopedBytes io_buf(ctx->allocator(), total_f * sizeof(float));
  ScopedBytes w_buf(ctx->allocator(), quant::matrix_bytes(DType::Q8, k, n));

  std::vector<float> src_w(static_cast<std::size_t>(k) * n);
  std::vector<float> deq_w;
  fill_normal(src_w.data(), src_w.size(), 0x2468ACE0ULL);

  for (const DType dt : kQuantDTypes) {
    const std::size_t wb = quant::matrix_bytes(dt, k, n);
    encode_matrix(dt, src_w, k, n, w_buf.data(), deq_w);
    const Weight w_arg{*find(*ctx, w_buf.data(), wb), dt};

    for (const Dim m : {Dim{1}, Dim{17}}) {
      const std::size_t a_n = static_cast<std::size_t>(m) * k;
      const std::size_t b_n = static_cast<std::size_t>(n);
      const std::size_t o_n = static_cast<std::size_t>(m) * n;

      float* base = io_buf.floats();
      std::fill(base, base + total_f, nan_guard_value());
      float* a_ptr = base + a_off_f;
      float* b_ptr = base + b_off_f;
      float* o_ptr = base + o_off_f;
      fill_normal(a_ptr, a_n, 0x314159ULL + static_cast<std::uint64_t>(m));
      fill_normal(b_ptr, b_n, 0x271828ULL + static_cast<std::uint64_t>(m));

      const auto a_ref = *find(*ctx, a_ptr, a_n * sizeof(float));
      const auto b_ref = *find(*ctx, b_ptr, b_n * sizeof(float));
      const auto o_ref = *find(*ctx, o_ptr, o_n * sizeof(float));
      ASSERT_EQ(a_ref.offset % 4u, 0u);
      ASSERT_NE(a_ref.offset % 16u, 0u);
      ASSERT_EQ(b_ref.offset % 4u, 0u);
      ASSERT_NE(b_ref.offset % 16u, 0u);
      ASSERT_EQ(o_ref.offset % 4u, 0u);
      ASSERT_NE(o_ref.offset % 16u, 0u);
      ASSERT_EQ(w_arg.ref.offset % 64u, 0u);

      std::vector<double> want(o_n);
      matmul_ref(a_ptr, deq_w.data(), want.data(), m, k, n);
      std::vector<double> want_bias(o_n);
      for (Dim r = 0; r < m; ++r) {
        for (Dim c = 0; c < n; ++c) {
          want_bias[static_cast<std::size_t>(r) * n + c] =
              want[static_cast<std::size_t>(r) * n + c] +
              static_cast<double>(b_ptr[c]);
        }
      }

      for (const bool with_bias : {false, true}) {
        const std::string label =
            "4B_off " + shape_label(dt, m, k, n, with_bias);
        std::fill(o_ptr - 1, o_ptr + o_n + 1, output_guard_value());
        GpuCounters counters;
        Commands cmd(*ctx);
        cmd.matmul(a_ref, w_arg, o_ref, m, k, n, with_bias ? b_ref : Ref{});
        cmd.run(counters);

        std::uint32_t before = 0;
        std::uint32_t after = 0;
        std::memcpy(&before, o_ptr - 1, sizeof(before));
        std::memcpy(&after, o_ptr + o_n, sizeof(after));
        ASSERT_EQ(before, kOutputGuardBits) << label << " guard before";
        ASSERT_EQ(after, kOutputGuardBits) << label << " guard after";

        check_close_detailed(o_ptr, with_bias ? want_bias : want, label, n);
        if (HasFatalFailure()) return;
      }
    }
  }
}

TEST(MetalQuantMatmulTest, OneHotInputsExact) {
  FORGE_METAL_CONTEXT(ctx);

  const Dim k = 71;
  const Dim n = 131;
  std::vector<float> src_w(static_cast<std::size_t>(k) * n);
  std::vector<float> deq_w;
  fill_normal(src_w.data(), src_w.size(), 0xFEEDFACEULL);

  ScopedBytes w_buf(ctx->allocator(), quant::matrix_bytes(DType::Q8, k, n));
  ScopedBytes a_buf(ctx->allocator(),
                    static_cast<std::size_t>(40) * k * sizeof(float));
  ScopedBytes o_buf(ctx->allocator(),
                    static_cast<std::size_t>(40) * n * sizeof(float));

  for (const DType dt : kQuantDTypes) {
    const std::size_t wb = quant::matrix_bytes(dt, k, n);
    encode_matrix(dt, src_w, k, n, w_buf.data(), deq_w);
    const Weight w_arg{*find(*ctx, w_buf.data(), wb), dt};

    // m == 1: one call per input position p.
    for (Dim p = 0; p < k; ++p) {
      std::fill(a_buf.floats(), a_buf.floats() + k, 0.0f);
      a_buf.floats()[p] = 1.0f;
      std::fill(o_buf.floats(), o_buf.floats() + n, output_guard_value());

      GpuCounters counters;
      Commands cmd(*ctx);
      cmd.matmul(
          *find(*ctx, a_buf.data(), static_cast<std::size_t>(k) * 4), w_arg,
          *find(*ctx, o_buf.data(), static_cast<std::size_t>(n) * 4), 1, k, n);
      cmd.run(counters);

      const std::string label =
          "onehot m=1 p=" + std::to_string(p) + " " + dtype_name(dt);
      expect_exact_values(o_buf.floats(),
                          deq_w.data() + static_cast<std::size_t>(p) * n, 1, n,
                          label);
      if (HasFatalFailure()) return;
    }

    // m == 40: cover every p in [0, k) across batches of 40 rows.
    for (Dim base_p = 0; base_p < k; base_p += 40) {
      const std::size_t a_n = static_cast<std::size_t>(40) * k;
      const std::size_t o_n = static_cast<std::size_t>(40) * n;
      std::fill(a_buf.floats(), a_buf.floats() + a_n, 0.0f);
      std::vector<float> want(o_n);
      for (Dim r = 0; r < 40; ++r) {
        const Dim p = (base_p + r < k) ? (base_p + r) : (k - 1);
        a_buf.floats()[static_cast<std::size_t>(r) * k + p] = 1.0f;
        std::memcpy(want.data() + static_cast<std::size_t>(r) * n,
                    deq_w.data() + static_cast<std::size_t>(p) * n,
                    static_cast<std::size_t>(n) * sizeof(float));
      }
      std::fill(o_buf.floats(), o_buf.floats() + o_n, output_guard_value());

      GpuCounters counters;
      Commands cmd(*ctx);
      cmd.matmul(*find(*ctx, a_buf.data(), a_n * 4), w_arg,
                 *find(*ctx, o_buf.data(), o_n * 4), 40, k, n);
      cmd.run(counters);

      const std::string label =
          "onehot m=40 base_p=" + std::to_string(base_p) + " " + dtype_name(dt);
      expect_exact_values(o_buf.floats(), want.data(), 40, n, label);
      if (HasFatalFailure()) return;
    }
  }
}

TEST(MetalQuantMatmulTest, GuardsAndNanInPaddingNeighbours) {
  FORGE_METAL_CONTEXT(ctx);

  const Dim k = 35;  // inside second block of 32 (29 padding inputs)
  const std::vector<Dim> ns = {1, 7, 31, 33, 63, 65};
  const std::size_t a_padded = static_cast<std::size_t>(64) * 40;

  ScopedBytes a_buf(ctx->allocator(), a_padded * sizeof(float));
  ScopedBytes b_buf(ctx->allocator(), 256 * sizeof(float));
  ScopedBytes o_buf(
      ctx->allocator(),
      (static_cast<std::size_t>(40) * 128 + 2 * kGuardFloats) * sizeof(float));

  for (const DType dt : kQuantDTypes) {
    for (const Dim n : ns) {
      const std::size_t wb = quant::matrix_bytes(dt, k, n);
      ScopedBytes w_buf(ctx->allocator(), wb);
      std::vector<float> src_w(static_cast<std::size_t>(k) * n);
      std::vector<float> deq_w;
      fill_normal(src_w.data(), src_w.size(),
                  0xABCDEF01ULL + static_cast<std::uint64_t>(n));
      encode_matrix(dt, src_w, k, n, w_buf.data(), deq_w);
      const Weight w_arg{*find(*ctx, w_buf.data(), wb), dt};

      for (const Dim m : {Dim{1}, Dim{17}, Dim{40}}) {
        const std::size_t a_n = static_cast<std::size_t>(m) * k;
        const std::size_t o_n = static_cast<std::size_t>(m) * n;

        // Place NaN everywhere past k in `a` and past n in `bias`.
        std::fill(a_buf.floats(), a_buf.floats() + a_padded, nan_guard_value());
        std::fill(b_buf.floats(), b_buf.floats() + 256, nan_guard_value());
        fill_normal(a_buf.floats(), a_n,
                    0x55AA55AAULL + static_cast<std::uint64_t>(m * 31 + n));
        fill_normal(b_buf.floats(), static_cast<std::size_t>(n),
                    0xAA55AA55ULL + static_cast<std::uint64_t>(n));

        // Guard before out, after out, and unused columns past n.
        const std::size_t o_total = o_n + 2 * kGuardFloats;
        std::fill(o_buf.floats(), o_buf.floats() + o_total,
                  output_guard_value());
        float* o_ptr = o_buf.floats() + kGuardFloats;

        const std::string label = "pad_nan " + shape_label(dt, m, k, n, true);
        GpuCounters counters;
        Commands cmd(*ctx);
        cmd.matmul(*find(*ctx, a_buf.data(), a_n * 4), w_arg,
                   *find(*ctx, o_ptr, o_n * 4), m, k, n,
                   *find(*ctx, b_buf.data(), static_cast<std::size_t>(n) * 4));
        cmd.run(counters);

        check_guard_floats(o_buf.floats(), o_n, label, m, n);
        if (HasFatalFailure()) return;
        for (Dim r = 0; r < m; ++r) {
          for (Dim c = 0; c < n; ++c) {
            const float v = o_ptr[static_cast<std::size_t>(r) * n + c];
            ASSERT_TRUE(std::isfinite(v))
                << label << " non-finite output pos=(" << r << "," << c
                << ") got=" << v << " (0x" << std::hex << float_bits(v) << ")"
                << std::dec;
          }
        }
      }
    }
  }
}

TEST(MetalQuantMatmulTest, DeterminismAndRowIndependenceOfM) {
  FORGE_METAL_CONTEXT(ctx);

  const Dim k = 200;
  const Dim n = 131;
  const Dim max_m = 40;
  std::vector<float> src_w(static_cast<std::size_t>(k) * n);
  std::vector<float> deq_w;
  fill_normal(src_w.data(), src_w.size(), 0x12345678ULL);

  // At this k, the last block is mostly padding and BF16 is the largest.
  ScopedBytes w_buf(ctx->allocator(),
                    std::max(quant::matrix_bytes(DType::Q8, k, n),
                             quant::matrix_bytes(DType::BF16, k, n)));
  ScopedBytes a_buf(ctx->allocator(),
                    static_cast<std::size_t>(max_m) * k * sizeof(float));
  ScopedBytes b_buf(ctx->allocator(), static_cast<std::size_t>(n) * 4);
  ScopedBytes o1_buf(ctx->allocator(),
                     static_cast<std::size_t>(max_m) * n * sizeof(float));
  ScopedBytes o2_buf(ctx->allocator(),
                     static_cast<std::size_t>(max_m) * n * sizeof(float));
  fill_normal(a_buf.floats(), static_cast<std::size_t>(max_m) * k, 0x99887766);
  fill_normal(b_buf.floats(), static_cast<std::size_t>(n), 0x55443322);

  for (const DType dt : kQuantDTypes) {
    const std::size_t wb = quant::matrix_bytes(dt, k, n);
    encode_matrix(dt, src_w, k, n, w_buf.data(), deq_w);
    const Weight w_arg{*find(*ctx, w_buf.data(), wb), dt};
    const Ref b_ref =
        *find(*ctx, b_buf.data(), static_cast<std::size_t>(n) * 4);

    // Repeat runs must be bit-identical.
    for (const Dim m : {Dim{1}, Dim{19}}) {
      const std::size_t a_n = static_cast<std::size_t>(m) * k;
      const std::size_t o_n = static_cast<std::size_t>(m) * n;
      const Ref a_ref = *find(*ctx, a_buf.data(), a_n * 4);
      const Ref o1_ref = *find(*ctx, o1_buf.data(), o_n * 4);
      const Ref o2_ref = *find(*ctx, o2_buf.data(), o_n * 4);
      GpuCounters counters;
      {
        Commands cmd(*ctx);
        cmd.matmul(a_ref, w_arg, o1_ref, m, k, n, b_ref);
        cmd.run(counters);
      }
      {
        Commands cmd(*ctx);
        cmd.matmul(a_ref, w_arg, o2_ref, m, k, n, b_ref);
        cmd.run(counters);
      }
      const std::string label = "repeat " + shape_label(dt, m, k, n, true);
      expect_exact_values(o1_buf.floats(), o2_buf.floats(), m, n, label);
      if (HasFatalFailure()) return;
    }

    // For m > 1, rows 0 and 1 must match across m in {2, 16, 17, 40}.
    std::vector<float> ref_rows(static_cast<std::size_t>(2) * n);
    for (const Dim m : {Dim{2}, Dim{16}, Dim{17}, Dim{40}}) {
      const std::size_t a_n = static_cast<std::size_t>(m) * k;
      const std::size_t o_n = static_cast<std::size_t>(m) * n;
      GpuCounters counters;
      Commands cmd(*ctx);
      cmd.matmul(*find(*ctx, a_buf.data(), a_n * 4), w_arg,
                 *find(*ctx, o1_buf.data(), o_n * 4), m, k, n, b_ref);
      cmd.run(counters);
      if (m == 2) {
        std::memcpy(ref_rows.data(), o1_buf.floats(),
                    ref_rows.size() * sizeof(float));
      } else {
        const std::string label =
            "row_indep_of_m " + shape_label(dt, m, k, n, true);
        for (Dim r = 0; r < 2; ++r) {
          for (Dim c = 0; c < n; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * n + c;
            ASSERT_EQ(float_bits(o1_buf.floats()[idx]),
                      float_bits(ref_rows[idx]))
                << label << " pos=(" << r << "," << c
                << ") got=" << o1_buf.floats()[idx] << " (0x" << std::hex
                << float_bits(o1_buf.floats()[idx]) << ") m2=" << ref_rows[idx]
                << " (0x" << float_bits(ref_rows[idx]) << ")" << std::dec;
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace forge::metal
