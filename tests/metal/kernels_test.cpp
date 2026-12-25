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
#include <stdexcept>
#include <string>
#include <vector>

#include "commands.hpp"
#include "fixtures.hpp"
#include "metal_test_util.hpp"

namespace forge::metal {
namespace {

constexpr forge::testing::ToleranceRow kMetalNormRow{
    "metal_norm",
    4e-6,
    1e-5,
    forge::testing::ReductionClass::Shallow,
    forge::testing::NonFinitePolicy::Undeclared,
    "benign N(0,1) inputs"};

constexpr forge::testing::ToleranceRow kMetalRopeRow{
    "metal_rope",
    1e-6,
    1e-5,
    forge::testing::ReductionClass::None,
    forge::testing::NonFinitePolicy::Undeclared,
    "benign N(0,1) inputs; position-flat"};

constexpr forge::testing::ToleranceRow kMetalSwigluRow{
    "metal_swiglu",
    1e-6,
    1e-5,
    forge::testing::ReductionClass::None,
    forge::testing::NonFinitePolicy::Undeclared,
    "benign inputs; -gate < 88.7"};

constexpr std::size_t kGuardFloats = 16;
constexpr std::uint32_t kOutputGuardBits = 0x7FC0BEEFu;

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

double max_rel_error(const std::vector<double>& got,
                     const std::vector<double>& want) {
  double scale = 0.0;
  for (const double v : want) {
    scale = std::max(scale, std::abs(v));
  }
  double max_d = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    max_d = std::max(max_d, std::abs(got[i] - want[i]));
  }
  return scale > 0.0 ? max_d / scale : max_d;
}

std::string first_mismatch_detail(const std::vector<double>& got,
                                  const std::vector<double>& want,
                                  const forge::testing::ToleranceRow& row) {
  double scale = 0.0;
  for (const double v : want) {
    if (std::isfinite(v)) scale = std::max(scale, std::abs(v));
  }
  const double atol = row.atol_scale * scale;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double d = std::abs(got[i] - want[i]);
    const double bound = atol + row.rtol * std::abs(want[i]);
    if (!std::isfinite(got[i]) || !std::isfinite(want[i]) || d > bound) {
      std::ostringstream os;
      os << "first_bad_idx=" << i << " got=" << got[i] << " want=" << want[i];
      return os.str();
    }
  }
  return "no mismatch found";
}

struct ScopedBuffer {
  Allocator& alloc;
  void* ptr = nullptr;
  std::size_t bytes = 0;

  ScopedBuffer(Allocator& a, std::size_t count)
      : alloc(a), bytes(count * sizeof(float)) {
    ptr = alloc.allocate(bytes, kTensorAlignment);
  }
  ~ScopedBuffer() { alloc.deallocate(ptr, bytes, kTensorAlignment); }
  ScopedBuffer(const ScopedBuffer&) = delete;
  ScopedBuffer& operator=(const ScopedBuffer&) = delete;

  float* floats() { return static_cast<float*>(ptr); }
  std::uint32_t* uints() { return static_cast<std::uint32_t*>(ptr); }
};

void fill_nan_guards(float* buf, std::size_t payload_count) {
  const float g = nan_guard_value();
  std::fill(buf, buf + kGuardFloats, g);
  std::fill(buf + kGuardFloats + payload_count,
            buf + 2 * kGuardFloats + payload_count, g);
}

void fill_out_guards(float* buf, std::size_t payload_count) {
  std::fill(buf, buf + 2 * kGuardFloats + payload_count, output_guard_value());
}

bool guard_intact(const float* buf, std::size_t payload_count) {
  const std::uint32_t expected = kOutputGuardBits;
  for (std::size_t i = 0; i < kGuardFloats; ++i) {
    std::uint32_t before = 0;
    std::uint32_t after = 0;
    std::memcpy(&before, buf + i, sizeof(before));
    std::memcpy(&after, buf + kGuardFloats + payload_count + i, sizeof(after));
    if (before != expected || after != expected) return false;
  }
  return true;
}

void expect_exact_bits(const char* op, const std::string& shape,
                       const float* got, const float* want, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    const std::uint32_t gb = float_bits(got[i]);
    const std::uint32_t wb = float_bits(want[i]);
    if (gb != wb) {
      FAIL() << op << " " << shape << " first_bad_idx=" << i
             << " got=" << got[i] << " (0x" << std::hex << gb
             << ") want=" << want[i] << " (0x" << wb << ")" << std::dec;
    }
  }
}

void fill_rope_tables(float* cos_tbl, float* sin_tbl, Dim positions, Dim half) {
  for (Dim p = 0; p < positions; ++p) {
    for (Dim j = 0; j < half; ++j) {
      const double freq = std::pow(
          10000.0, -static_cast<double>(j) / static_cast<double>(half));
      const double angle = static_cast<double>(p) * freq;
      const std::size_t idx = static_cast<std::size_t>(p * half + j);
      cos_tbl[idx] = static_cast<float>(std::cos(angle));
      sin_tbl[idx] = static_cast<float>(std::sin(angle));
    }
  }
}

void norm_ref_f64(const float* x, const float* gain, double* out, Dim m, Dim d,
                  float eps) {
  const double eps64 = static_cast<double>(eps);
  for (Dim r = 0; r < m; ++r) {
    const float* xr = x + static_cast<std::size_t>(r * d);
    double* orow = out + static_cast<std::size_t>(r * d);
    double sum = 0.0;
    for (Dim j = 0; j < d; ++j) {
      const double v = static_cast<double>(xr[j]);
      sum += v * v;
    }
    const double denom = std::sqrt(sum / static_cast<double>(d) + eps64);
    for (Dim j = 0; j < d; ++j) {
      orow[j] =
          (static_cast<double>(xr[j]) / denom) * static_cast<double>(gain[j]);
    }
  }
}

void rope_ref_f64(const float* x, const float* cos_tbl, const float* sin_tbl,
                  double* out, Dim m, Dim heads, Dim half, Dim first,
                  float scale) {
  const double sc = static_cast<double>(scale);
  for (Dim r = 0; r < m; ++r) {
    const std::size_t trow =
        static_cast<std::size_t>(first + r) * static_cast<std::size_t>(half);
    for (Dim h = 0; h < heads; ++h) {
      const std::size_t base = (static_cast<std::size_t>(r * heads + h)) *
                               static_cast<std::size_t>(2 * half);
      for (Dim j = 0; j < half; ++j) {
        const double x1 = static_cast<double>(x[base + j]);
        const double x2 =
            static_cast<double>(x[base + static_cast<std::size_t>(half) + j]);
        const double c = static_cast<double>(cos_tbl[trow + j]);
        const double s = static_cast<double>(sin_tbl[trow + j]);
        out[base + j] = (x1 * c - x2 * s) * sc;
        out[base + static_cast<std::size_t>(half) + j] = (x2 * c + x1 * s) * sc;
      }
    }
  }
}

TEST(MetalKernelsTest, GatherExactBitsAndEdgeCases) {
  FORGE_METAL_CONTEXT(ctx);

  struct Case {
    Dim m;
    Dim d;
    Dim vocab;
    std::vector<std::uint32_t> ids;
  };
  const std::vector<Case> cases = {
      {1, 1, 1, {0}},
      {4, 17, 1, {0, 0, 0, 0}},
      {5, 64, 10, {0, 9, 0, 5, 9}},
      {3, 300, 129, {128, 0, 128}},
      {17,
       257,
       37,
       {0, 36, 1, 1, 36, 18, 0, 35, 2, 2, 2, 19, 36, 0, 7, 13, 36}},
  };

  double worst_err = 0.0;
  std::uint64_t seed = 0x101010ULL;
  for (const auto& c : cases) {
    const std::size_t t_n = static_cast<std::size_t>(c.d * c.vocab);
    const std::size_t id_n = static_cast<std::size_t>(c.m);
    const std::size_t o_n = static_cast<std::size_t>(c.m * c.d);

    ScopedBuffer t_buf(ctx->allocator(), t_n + 2 * kGuardFloats);
    ScopedBuffer id_buf(ctx->allocator(), id_n + 2 * kGuardFloats);
    ScopedBuffer o_buf(ctx->allocator(), o_n + 2 * kGuardFloats);

    fill_nan_guards(t_buf.floats(), t_n);
    fill_nan_guards(id_buf.floats(), id_n);
    fill_out_guards(o_buf.floats(), o_n);

    float* t_ptr = t_buf.floats() + kGuardFloats;
    std::uint32_t* id_ptr = id_buf.uints() + kGuardFloats;
    float* o_ptr = o_buf.floats() + kGuardFloats;

    fill_normal(t_ptr, t_n, seed);
    seed += 73;
    std::copy(c.ids.begin(), c.ids.end(), id_ptr);

    std::vector<float> want(o_n);
    for (Dim i = 0; i < c.m; ++i) {
      const std::size_t id = static_cast<std::size_t>(c.ids[i]);
      for (Dim j = 0; j < c.d; ++j) {
        want[static_cast<std::size_t>(i * c.d + j)] =
            t_ptr[static_cast<std::size_t>(j * c.vocab) + id];
      }
    }

    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.gather(*find(*ctx, t_ptr, t_n * sizeof(float)),
               *find(*ctx, id_ptr, id_n * sizeof(std::uint32_t)),
               *find(*ctx, o_ptr, o_n * sizeof(float)), c.m, c.d, c.vocab);
    cmd.run(counters);

    const std::string shape = "m=" + std::to_string(c.m) +
                              " d=" + std::to_string(c.d) +
                              " vocab=" + std::to_string(c.vocab);
    ASSERT_TRUE(guard_intact(o_buf.floats(), o_n))
        << "gather guard corrupted for " << shape;
    expect_exact_bits("gather", shape, o_ptr, want.data(), o_n);
    if (HasFatalFailure()) return;
  }

  std::printf("metal_gather error %.3e\n", worst_err);
}

TEST(MetalKernelsTest, GatherQuantDTypesExact) {
  FORGE_METAL_CONTEXT(ctx);

  struct Case {
    Dim m;
    Dim d;
    Dim vocab;
    std::vector<std::uint32_t> ids;
  };
  const std::vector<Case> cases = {
      {1, 1, 1, {0}},
      {4, 17, 1, {0, 0, 0, 0}},
      {5, 33, 65, {0, 64, 0, 63, 64}},
      {6, 71, 131, {0, 130, 63, 64, 130, 0}},
      {7, 257, 129, {128, 0, 128, 1, 64, 65, 127}},
  };

  std::uint64_t seed = 0x202020ULL;
  for (const auto& c : cases) {
    const std::size_t t_n = static_cast<std::size_t>(c.d) * c.vocab;
    std::vector<float> src(t_n);
    fill_normal(src.data(), t_n, seed);
    seed += 89;

    const std::size_t id_n = static_cast<std::size_t>(c.m);
    const std::size_t o_n = static_cast<std::size_t>(c.m) * c.d;
    ScopedBuffer id_buf(ctx->allocator(), id_n + 2 * kGuardFloats);
    ScopedBuffer o_buf(ctx->allocator(), o_n + 2 * kGuardFloats);
    fill_nan_guards(id_buf.floats(), id_n);
    std::uint32_t* id_ptr = id_buf.uints() + kGuardFloats;
    std::copy(c.ids.begin(), c.ids.end(), id_ptr);
    float* o_ptr = o_buf.floats() + kGuardFloats;

    for (const DType dt : {DType::BF16, DType::Q8, DType::Q4}) {
      const std::size_t t_bytes = quant::matrix_bytes(dt, c.d, c.vocab);
      const std::size_t alloc_floats =
          (t_bytes + sizeof(float) - 1) / sizeof(float);
      ScopedBuffer t_buf(ctx->allocator(), alloc_floats);
      auto* t_bytes_ptr = static_cast<std::byte*>(t_buf.ptr);

      if (dt == DType::BF16) {
        auto* dst16 = reinterpret_cast<std::uint16_t*>(t_bytes_ptr);
        for (std::size_t i = 0; i < t_n; ++i) {
          dst16[i] = quant::f32_to_bf16(src[i]);
        }
      } else {
        std::vector<float> rows(t_n);
        for (Dim j = 0; j < c.d; ++j) {
          for (Dim o = 0; o < c.vocab; ++o) {
            rows[static_cast<std::size_t>(o) * c.d + j] =
                src[static_cast<std::size_t>(j) * c.vocab + o];
          }
        }
        quant::quantize_outputs(dt, rows, c.d, c.vocab, 0, c.vocab,
                                t_bytes_ptr);
      }

      std::vector<float> deq(t_n);
      quant::dequantize(dt, t_bytes_ptr, c.d, c.vocab, deq);

      fill_out_guards(o_buf.floats(), o_n);
      GpuCounters counters;
      Commands cmd(*ctx);
      cmd.gather(Weight{*find(*ctx, t_bytes_ptr, t_bytes), dt},
                 *find(*ctx, id_ptr, id_n * sizeof(std::uint32_t)),
                 *find(*ctx, o_ptr, o_n * sizeof(float)), c.m, c.d, c.vocab);
      cmd.run(counters);

      const std::string shape =
          std::string(dtype_name(dt)) + " m=" + std::to_string(c.m) +
          " d=" + std::to_string(c.d) + " vocab=" + std::to_string(c.vocab);
      ASSERT_TRUE(guard_intact(o_buf.floats(), o_n))
          << "gather guard corrupted for " << shape;
      for (Dim i = 0; i < c.m; ++i) {
        const std::size_t id = static_cast<std::size_t>(c.ids[i]);
        for (Dim j = 0; j < c.d; ++j) {
          const std::size_t idx = static_cast<std::size_t>(i) * c.d + j;
          const float g = o_ptr[idx];
          const float w = deq[static_cast<std::size_t>(j) * c.vocab + id];
          const bool both_zero = (g == 0.0f && w == 0.0f);
          ASSERT_TRUE(both_zero || float_bits(g) == float_bits(w))
              << "gather " << shape << " pos=(" << i << "," << j
              << ") id=" << id << " got=" << g << " (0x" << std::hex
              << float_bits(g) << ") want=" << w << " (0x" << float_bits(w)
              << ")" << std::dec;
        }
      }
    }
  }
}

TEST(MetalKernelsTest, NormSweepAndValues) {
  FORGE_METAL_CONTEXT(ctx);

  const std::vector<Dim> ds = {1, 2, 31, 32, 33, 64, 896};
  const std::vector<Dim> ms = {1, 3, 17};
  const float eps = 1e-6f;

  double worst_rel = 0.0;
  std::uint64_t seed = 0x202020ULL;
  for (const Dim m : ms) {
    for (const Dim d : ds) {
      const std::size_t n = static_cast<std::size_t>(m * d);
      const std::size_t g_n = static_cast<std::size_t>(d);

      ScopedBuffer x_buf(ctx->allocator(), n + 2 * kGuardFloats);
      ScopedBuffer g_buf(ctx->allocator(), g_n + 2 * kGuardFloats);
      ScopedBuffer o_buf(ctx->allocator(), n + 2 * kGuardFloats);

      fill_nan_guards(x_buf.floats(), n);
      fill_nan_guards(g_buf.floats(), g_n);
      fill_out_guards(o_buf.floats(), n);

      float* x_ptr = x_buf.floats() + kGuardFloats;
      float* g_ptr = g_buf.floats() + kGuardFloats;
      float* o_ptr = o_buf.floats() + kGuardFloats;

      fill_normal(x_ptr, n, seed);
      fill_normal(g_ptr, g_n, seed + 59);
      seed += 131;

      std::vector<double> want(n);
      norm_ref_f64(x_ptr, g_ptr, want.data(), m, d, eps);

      GpuCounters counters;
      Commands cmd(*ctx);
      cmd.norm(*find(*ctx, x_ptr, n * sizeof(float)),
               *find(*ctx, g_ptr, g_n * sizeof(float)),
               *find(*ctx, o_ptr, n * sizeof(float)), m, d, eps);
      cmd.run(counters);

      const std::string shape =
          "m=" + std::to_string(m) + " d=" + std::to_string(d);
      ASSERT_TRUE(guard_intact(o_buf.floats(), n))
          << "norm guard corrupted for " << shape;

      std::vector<double> got(n);
      for (std::size_t i = 0; i < n; ++i) {
        got[i] = static_cast<double>(o_ptr[i]);
      }
      const auto report =
          forge::testing::evaluate_close("norm", got, want, kMetalNormRow);
      ASSERT_TRUE(report.pass)
          << shape << ": " << report.detail << " "
          << first_mismatch_detail(got, want, kMetalNormRow);
      worst_rel = std::max(worst_rel, max_rel_error(got, want));
    }
  }

  std::printf("metal_norm error %.3e\n", worst_rel);
}

TEST(MetalKernelsTest, NormZeroRowAndEps) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 2;
  const Dim d = 33;
  const std::size_t n = static_cast<std::size_t>(m * d);
  const float eps = 1e-6f;

  ScopedBuffer x_buf(ctx->allocator(), n + 2 * kGuardFloats);
  ScopedBuffer g_buf(ctx->allocator(),
                     static_cast<std::size_t>(d) + 2 * kGuardFloats);
  ScopedBuffer o_buf(ctx->allocator(), n + 2 * kGuardFloats);
  fill_nan_guards(x_buf.floats(), n);
  fill_nan_guards(g_buf.floats(), static_cast<std::size_t>(d));
  fill_out_guards(o_buf.floats(), n);

  float* x = x_buf.floats() + kGuardFloats;
  float* g = g_buf.floats() + kGuardFloats;
  float* o = o_buf.floats() + kGuardFloats;

  // Row 0 is all zeros; row 1 has tiny values where eps dominates.
  std::fill(x, x + d, 0.0f);
  for (Dim j = 0; j < d; ++j) {
    x[d + j] = (j % 2 == 0 ? 1e-5f : -2e-5f);
    g[j] = 1.5f + 0.1f * static_cast<float>(j % 7);
  }

  std::vector<double> want(n);
  norm_ref_f64(x, g, want.data(), m, d, eps);

  GpuCounters counters;
  Commands cmd(*ctx);
  cmd.norm(*find(*ctx, x, n * sizeof(float)),
           *find(*ctx, g, static_cast<std::size_t>(d) * sizeof(float)),
           *find(*ctx, o, n * sizeof(float)), m, d, eps);
  cmd.run(counters);

  ASSERT_TRUE(guard_intact(o_buf.floats(), n));
  for (Dim j = 0; j < d; ++j) {
    EXPECT_EQ(o[j], 0.0f) << "zero row j=" << j << " got=" << o[j];
  }
  std::vector<double> got(n);
  for (std::size_t i = 0; i < n; ++i) got[i] = static_cast<double>(o[i]);
  const auto report =
      forge::testing::evaluate_close("norm", got, want, kMetalNormRow);
  ASSERT_TRUE(report.pass) << report.detail << " "
                           << first_mismatch_detail(got, want, kMetalNormRow);
}

TEST(MetalKernelsTest, NormExtremeMagnitudesAndInf) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 4;
  const Dim d = 64;
  const std::size_t n = static_cast<std::size_t>(m * d);

  ScopedBuffer x_buf(ctx->allocator(), n + 2 * kGuardFloats);
  ScopedBuffer g_buf(ctx->allocator(),
                     static_cast<std::size_t>(d) + 2 * kGuardFloats);
  ScopedBuffer o_buf(ctx->allocator(), n + 2 * kGuardFloats);
  fill_nan_guards(x_buf.floats(), n);
  fill_nan_guards(g_buf.floats(), static_cast<std::size_t>(d));

  float* x = x_buf.floats() + kGuardFloats;
  float* g = g_buf.floats() + kGuardFloats;
  fill_normal(g, static_cast<std::size_t>(d), 0x3333ULL);

  // Finite extreme magnitudes checked with eps = 0 so squares stay visible.
  for (const float scale : {1e-15f, 1e15f}) {
    fill_out_guards(o_buf.floats(), n);
    fill_normal(x, n, scale < 1.0f ? 0x4444ULL : 0x5555ULL);
    for (std::size_t i = 0; i < n; ++i) x[i] *= scale;

    std::vector<double> want(n);
    norm_ref_f64(x, g, want.data(), m, d, 0.0f);

    float* o = o_buf.floats() + kGuardFloats;
    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.norm(*find(*ctx, x, n * sizeof(float)),
             *find(*ctx, g, static_cast<std::size_t>(d) * sizeof(float)),
             *find(*ctx, o, n * sizeof(float)), m, d, 0.0f);
    cmd.run(counters);

    ASSERT_TRUE(guard_intact(o_buf.floats(), n)) << "scale=" << scale;
    std::vector<double> got(n);
    for (std::size_t i = 0; i < n; ++i) got[i] = static_cast<double>(o[i]);
    const auto report =
        forge::testing::evaluate_close("norm", got, want, kMetalNormRow);
    ASSERT_TRUE(report.pass)
        << "scale=" << scale << ": " << report.detail << " "
        << first_mismatch_detail(got, want, kMetalNormRow);
  }

  // Infinite inputs yield NaN at that element (inf / inf), 0 on finite lanes.
  fill_out_guards(o_buf.floats(), n);
  std::fill(x, x + n, 1.0f);
  x[0 * d + 5] = std::numeric_limits<float>::infinity();
  x[2 * d + 40] = -std::numeric_limits<float>::infinity();
  float* o = o_buf.floats() + kGuardFloats;
  {
    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.norm(*find(*ctx, x, n * sizeof(float)),
             *find(*ctx, g, static_cast<std::size_t>(d) * sizeof(float)),
             *find(*ctx, o, n * sizeof(float)), m, d, 1e-6f);
    cmd.run(counters);
  }
  ASSERT_TRUE(guard_intact(o_buf.floats(), n));
  EXPECT_TRUE(std::isnan(o[0 * d + 5])) << "got=" << o[0 * d + 5];
  EXPECT_EQ(o[0 * d + 0], 0.0f) << "got=" << o[0 * d + 0];
  EXPECT_TRUE(std::isnan(o[2 * d + 40])) << "got=" << o[2 * d + 40];
  EXPECT_EQ(o[2 * d + 1], 0.0f) << "got=" << o[2 * d + 1];
  EXPECT_TRUE(std::isfinite(o[1 * d + 0])) << "got=" << o[1 * d + 0];
}

TEST(MetalKernelsTest, RopeSweepAndPositionZero) {
  FORGE_METAL_CONTEXT(ctx);

  const std::vector<Dim> halves = {1, 2, 32};
  const std::vector<Dim> firsts = {0, 5, 1000};
  const Dim m = 5;
  const Dim heads = 4;

  double worst_rel = 0.0;
  std::uint64_t seed = 0x606060ULL;
  for (const Dim half : halves) {
    const Dim max_pos = 1000 + m;
    const std::size_t tbl_n =
        static_cast<std::size_t>(max_pos) * static_cast<std::size_t>(half);
    ScopedBuffer cos_buf(ctx->allocator(), tbl_n + 2 * kGuardFloats);
    ScopedBuffer sin_buf(ctx->allocator(), tbl_n + 2 * kGuardFloats);
    fill_nan_guards(cos_buf.floats(), tbl_n);
    fill_nan_guards(sin_buf.floats(), tbl_n);
    float* cos_ptr = cos_buf.floats() + kGuardFloats;
    float* sin_ptr = sin_buf.floats() + kGuardFloats;
    fill_rope_tables(cos_ptr, sin_ptr, max_pos, half);

    const std::size_t x_n = static_cast<std::size_t>(m * heads) *
                            static_cast<std::size_t>(2 * half);
    ScopedBuffer x_buf(ctx->allocator(), x_n + 2 * kGuardFloats);
    float* x_ptr = x_buf.floats() + kGuardFloats;

    const float scales[2] = {
        1.0f,
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(2 * half))),
    };

    for (const Dim first : firsts) {
      for (const float scale : scales) {
        fill_out_guards(x_buf.floats(), x_n);
        fill_normal(x_ptr, x_n, seed);
        seed += 41;

        std::vector<double> want(x_n);
        rope_ref_f64(x_ptr, cos_ptr, sin_ptr, want.data(), m, heads, half,
                     first, scale);

        GpuCounters counters;
        Commands cmd(*ctx);
        cmd.rope(*find(*ctx, x_ptr, x_n * sizeof(float)),
                 *find(*ctx, cos_ptr, tbl_n * sizeof(float)),
                 *find(*ctx, sin_ptr, tbl_n * sizeof(float)), m, heads, half,
                 first, scale);
        cmd.run(counters);

        const std::string shape = "m=" + std::to_string(m) +
                                  " heads=" + std::to_string(heads) +
                                  " half=" + std::to_string(half) +
                                  " first=" + std::to_string(first) +
                                  " scale=" + std::to_string(scale);
        ASSERT_TRUE(guard_intact(x_buf.floats(), x_n))
            << "rope guard corrupted for " << shape;

        std::vector<double> got(x_n);
        for (std::size_t i = 0; i < x_n; ++i) {
          got[i] = static_cast<double>(x_ptr[i]);
        }
        const auto report =
            forge::testing::evaluate_close("rope", got, want, kMetalRopeRow);
        ASSERT_TRUE(report.pass)
            << shape << ": " << report.detail << " "
            << first_mismatch_detail(got, want, kMetalRopeRow);
        worst_rel = std::max(worst_rel, max_rel_error(got, want));
      }
    }

    // Position 0 with scale 1 leaves the bits unchanged.
    const std::size_t one_n =
        static_cast<std::size_t>(heads) * static_cast<std::size_t>(2 * half);
    fill_out_guards(x_buf.floats(), one_n);
    fill_normal(x_ptr, one_n, seed + 7);
    std::vector<float> orig(x_ptr, x_ptr + one_n);
    {
      GpuCounters counters;
      Commands cmd(*ctx);
      cmd.rope(*find(*ctx, x_ptr, one_n * sizeof(float)),
               *find(*ctx, cos_ptr, tbl_n * sizeof(float)),
               *find(*ctx, sin_ptr, tbl_n * sizeof(float)), 1, heads, half, 0,
               1.0f);
      cmd.run(counters);
    }
    ASSERT_TRUE(guard_intact(x_buf.floats(), one_n));
    expect_exact_bits("rope_pos0", "half=" + std::to_string(half), x_ptr,
                      orig.data(), one_n);
  }

  std::printf("metal_rope error %.3e\n", worst_rel);
}

TEST(MetalKernelsTest, SwigluSweepAndExtremes) {
  FORGE_METAL_CONTEXT(ctx);

  // Benign sweep for tolerance row and reported error.
  double worst_rel = 0.0;
  for (const Dim n :
       {Dim{1}, Dim{31}, Dim{255}, Dim{256}, Dim{257}, Dim{1024}}) {
    const std::size_t sz = static_cast<std::size_t>(n);
    ScopedBuffer g_buf(ctx->allocator(), sz + 2 * kGuardFloats);
    ScopedBuffer u_buf(ctx->allocator(), sz + 2 * kGuardFloats);
    ScopedBuffer o_buf(ctx->allocator(), sz + 2 * kGuardFloats);
    fill_nan_guards(g_buf.floats(), sz);
    fill_nan_guards(u_buf.floats(), sz);
    fill_out_guards(o_buf.floats(), sz);

    float* g = g_buf.floats() + kGuardFloats;
    float* u = u_buf.floats() + kGuardFloats;
    float* o = o_buf.floats() + kGuardFloats;
    fill_normal(g, sz, 0x7070ULL + static_cast<std::uint64_t>(n));
    fill_normal(u, sz, 0x8080ULL + static_cast<std::uint64_t>(n));

    std::vector<double> want(sz);
    for (std::size_t i = 0; i < sz; ++i) {
      const double gv = static_cast<double>(g[i]);
      const double uv = static_cast<double>(u[i]);
      want[i] = (gv * (1.0 / (1.0 + std::exp(-gv)))) * uv;
    }

    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.swiglu(*find(*ctx, g, sz * sizeof(float)),
               *find(*ctx, u, sz * sizeof(float)),
               *find(*ctx, o, sz * sizeof(float)), n);
    cmd.run(counters);

    ASSERT_TRUE(guard_intact(o_buf.floats(), sz)) << "n=" << n;
    std::vector<double> got(sz);
    for (std::size_t i = 0; i < sz; ++i) got[i] = static_cast<double>(o[i]);
    const auto report =
        forge::testing::evaluate_close("swiglu", got, want, kMetalSwigluRow);
    ASSERT_TRUE(report.pass)
        << "n=" << n << ": " << report.detail << " "
        << first_mismatch_detail(got, want, kMetalSwigluRow);
    worst_rel = std::max(worst_rel, max_rel_error(got, want));
  }

  // Sweep from -100 to 100, 0, and huge positive/negative gates.
  std::vector<float> gates;
  for (int i = -100; i <= 100; ++i) {
    gates.push_back(static_cast<float>(i));
  }
  for (const float extra : {-1e20f, -1e30f, -88.7f, -88.8f, -0.0f, 0.0f, 88.7f,
                            88.8f, 1e20f, 1e30f}) {
    gates.push_back(extra);
  }
  const std::size_t en = gates.size();
  ScopedBuffer g_buf(ctx->allocator(), en + 2 * kGuardFloats);
  ScopedBuffer u_buf(ctx->allocator(), en + 2 * kGuardFloats);
  ScopedBuffer o_buf(ctx->allocator(), en + 2 * kGuardFloats);
  fill_nan_guards(g_buf.floats(), en);
  fill_nan_guards(u_buf.floats(), en);
  fill_out_guards(o_buf.floats(), en);

  float* g = g_buf.floats() + kGuardFloats;
  float* u = u_buf.floats() + kGuardFloats;
  float* o = o_buf.floats() + kGuardFloats;
  std::copy(gates.begin(), gates.end(), g);
  for (std::size_t i = 0; i < en; ++i) {
    u[i] = (i % 2 == 0 ? 1.5f : -2.25f);
  }

  {
    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.swiglu(*find(*ctx, g, en * sizeof(float)),
               *find(*ctx, u, en * sizeof(float)),
               *find(*ctx, o, en * sizeof(float)), static_cast<Dim>(en));
    cmd.run(counters);
  }
  ASSERT_TRUE(guard_intact(o_buf.floats(), en));

  for (std::size_t i = 0; i < en; ++i) {
    const double gv = static_cast<double>(g[i]);
    const double uv = static_cast<double>(u[i]);
    const double got = static_cast<double>(o[i]);
    if (-gv >= 88.7) {
      EXPECT_FALSE(std::isnan(got)) << "i=" << i << " gate=" << g[i];
      EXPECT_LE(std::abs(got), 1e-30 * std::abs(uv))
          << "i=" << i << " gate=" << g[i] << " got=" << got << " up=" << uv;
    } else {
      const double want = (gv * (1.0 / (1.0 + std::exp(-gv)))) * uv;
      const double bound =
          kMetalSwigluRow.atol_scale * std::max(1.0, std::abs(want)) +
          kMetalSwigluRow.rtol * std::abs(want);
      EXPECT_LE(std::abs(got - want), bound)
          << "i=" << i << " gate=" << g[i] << " got=" << got
          << " want=" << want;
    }
  }

  std::printf("metal_swiglu error %.3e\n", worst_rel);
}

TEST(MetalKernelsTest, AddExactBits) {
  FORGE_METAL_CONTEXT(ctx);

  const double worst_err = 0.0;
  for (const Dim n :
       {Dim{1}, Dim{31}, Dim{255}, Dim{256}, Dim{257}, Dim{4096}}) {
    const std::size_t sz = static_cast<std::size_t>(n);
    ScopedBuffer a_buf(ctx->allocator(), sz + 2 * kGuardFloats);
    ScopedBuffer b_buf(ctx->allocator(), sz + 2 * kGuardFloats);
    fill_out_guards(a_buf.floats(), sz);
    fill_nan_guards(b_buf.floats(), sz);

    float* a = a_buf.floats() + kGuardFloats;
    float* b = b_buf.floats() + kGuardFloats;
    fill_normal(a, sz, 0x9090ULL + static_cast<std::uint64_t>(n));
    fill_normal(b, sz, 0xA0A0ULL + static_cast<std::uint64_t>(n));

    std::vector<float> want(sz);
    for (std::size_t i = 0; i < sz; ++i) {
      want[i] = a[i] + b[i];
    }

    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.add(*find(*ctx, a, sz * sizeof(float)),
            *find(*ctx, b, sz * sizeof(float)), n);
    cmd.run(counters);

    const std::string shape = "n=" + std::to_string(n);
    ASSERT_TRUE(guard_intact(a_buf.floats(), sz))
        << "add guard corrupted for " << shape;
    expect_exact_bits("add", shape, a, want.data(), sz);
    if (HasFatalFailure()) return;
  }

  std::printf("metal_add error %.3e\n", worst_err);
}

TEST(MetalKernelsTest, DependentKernelsOneCommandsMatchesSeparate) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 4;
  const Dim heads = 2;
  const Dim half = 16;
  const Dim d = heads * 2 * half;
  const Dim vocab = 11;
  const std::size_t n = static_cast<std::size_t>(m * d);
  const std::size_t tbl_n = static_cast<std::size_t>(d * vocab);
  const std::size_t rope_n = static_cast<std::size_t>((m + 3) * half);

  ScopedBuffer table_buf(ctx->allocator(), tbl_n);
  ScopedBuffer ids_buf(ctx->allocator(), static_cast<std::size_t>(m));
  ScopedBuffer gain_buf(ctx->allocator(), static_cast<std::size_t>(d));
  ScopedBuffer cos_buf(ctx->allocator(), rope_n);
  ScopedBuffer sin_buf(ctx->allocator(), rope_n);
  ScopedBuffer up_buf(ctx->allocator(), n);
  ScopedBuffer bias_buf(ctx->allocator(), n);

  ScopedBuffer h1_buf(ctx->allocator(), n);
  ScopedBuffer o1_buf(ctx->allocator(), n);
  ScopedBuffer o1_sw_buf(ctx->allocator(), n);
  ScopedBuffer h2_buf(ctx->allocator(), n);
  ScopedBuffer o2_buf(ctx->allocator(), n);
  ScopedBuffer o2_sw_buf(ctx->allocator(), n);

  fill_normal(table_buf.floats(), tbl_n, 0xB1B1ULL);
  const std::uint32_t ids[4] = {0, 10, 3, 7};
  std::copy(ids, ids + m, ids_buf.uints());
  fill_normal(gain_buf.floats(), static_cast<std::size_t>(d), 0xB2B2ULL);
  fill_rope_tables(cos_buf.floats(), sin_buf.floats(), m + 3, half);
  fill_normal(up_buf.floats(), n, 0xB3B3ULL);
  fill_normal(bias_buf.floats(), n, 0xB4B4ULL);

  const auto r_table = *find(*ctx, table_buf.ptr, table_buf.bytes);
  const auto r_ids = *find(*ctx, ids_buf.ptr, ids_buf.bytes);
  const auto r_gain = *find(*ctx, gain_buf.ptr, gain_buf.bytes);
  const auto r_cos = *find(*ctx, cos_buf.ptr, cos_buf.bytes);
  const auto r_sin = *find(*ctx, sin_buf.ptr, sin_buf.bytes);
  const auto r_up = *find(*ctx, up_buf.ptr, up_buf.bytes);
  const auto r_bias = *find(*ctx, bias_buf.ptr, bias_buf.bytes);

  const auto r_h1 = *find(*ctx, h1_buf.ptr, h1_buf.bytes);
  const auto r_o1 = *find(*ctx, o1_buf.ptr, o1_buf.bytes);
  const auto r_o1_sw = *find(*ctx, o1_sw_buf.ptr, o1_sw_buf.bytes);
  const auto r_h2 = *find(*ctx, h2_buf.ptr, h2_buf.bytes);
  const auto r_o2 = *find(*ctx, o2_buf.ptr, o2_buf.bytes);
  const auto r_o2_sw = *find(*ctx, o2_sw_buf.ptr, o2_sw_buf.bytes);

  // Single Commands submission.
  GpuCounters c1;
  {
    Commands cmd(*ctx);
    cmd.gather(r_table, r_ids, r_h1, m, d, vocab);
    cmd.norm(r_h1, r_gain, r_o1, m, d, 1e-6f);
    cmd.rope(r_o1, r_cos, r_sin, m, heads, half, 3, 0.5f);
    cmd.swiglu(r_o1, r_up, r_o1_sw, m * d);
    cmd.add(r_o1_sw, r_bias, m * d);
    cmd.run(c1);
  }
  EXPECT_EQ(c1.command_buffers, 1u);
  EXPECT_EQ(c1.dispatches, 5u);

  // Same chain in five separate Commands.
  GpuCounters c2;
  {
    Commands cmd(*ctx);
    cmd.gather(r_table, r_ids, r_h2, m, d, vocab);
    cmd.run(c2);
  }
  {
    Commands cmd(*ctx);
    cmd.norm(r_h2, r_gain, r_o2, m, d, 1e-6f);
    cmd.run(c2);
  }
  {
    Commands cmd(*ctx);
    cmd.rope(r_o2, r_cos, r_sin, m, heads, half, 3, 0.5f);
    cmd.run(c2);
  }
  {
    Commands cmd(*ctx);
    cmd.swiglu(r_o2, r_up, r_o2_sw, m * d);
    cmd.run(c2);
  }
  {
    Commands cmd(*ctx);
    cmd.add(r_o2_sw, r_bias, m * d);
    cmd.run(c2);
  }
  EXPECT_EQ(c2.command_buffers, 5u);
  EXPECT_EQ(c2.dispatches, 5u);

  expect_exact_bits("chain_one_vs_separate", "n=" + std::to_string(n),
                    o1_sw_buf.floats(), o2_sw_buf.floats(), n);
}

TEST(MetalKernelsTest, InvalidSizesThrowInvalidArgument) {
  FORGE_METAL_CONTEXT(ctx);
  ScopedBuffer buf(ctx->allocator(), 16);
  const auto r = *find(*ctx, buf.ptr, buf.bytes);
  const Dim too_big =
      static_cast<Dim>(std::numeric_limits<std::uint32_t>::max()) + 1;
  Commands cmd(*ctx);

  EXPECT_THROW(cmd.gather(r, r, r, 0, 1, 1), std::invalid_argument);
  EXPECT_THROW(cmd.gather(r, r, r, 1, 0, 1), std::invalid_argument);
  EXPECT_THROW(cmd.gather(r, r, r, 1, 1, 0), std::invalid_argument);
  EXPECT_THROW(cmd.gather(r, r, r, too_big, 1, 1), std::invalid_argument);
  EXPECT_THROW(cmd.gather(r, r, r, 1, too_big, 1), std::invalid_argument);
  EXPECT_THROW(cmd.gather(r, r, r, 1, 1, too_big), std::invalid_argument);

  EXPECT_THROW(cmd.norm(r, r, r, 0, 1, 1e-6f), std::invalid_argument);
  EXPECT_THROW(cmd.norm(r, r, r, 1, 0, 1e-6f), std::invalid_argument);
  EXPECT_THROW(cmd.norm(r, r, r, too_big, 1, 1e-6f), std::invalid_argument);
  EXPECT_THROW(cmd.norm(r, r, r, 1, too_big, 1e-6f), std::invalid_argument);

  EXPECT_THROW(cmd.rope(r, r, r, 0, 1, 1, 0, 1.0f), std::invalid_argument);
  EXPECT_THROW(cmd.rope(r, r, r, 1, 0, 1, 0, 1.0f), std::invalid_argument);
  EXPECT_THROW(cmd.rope(r, r, r, 1, 1, 0, 0, 1.0f), std::invalid_argument);
  EXPECT_THROW(cmd.rope(r, r, r, 1, 1, 1, -1, 1.0f), std::invalid_argument);
  EXPECT_THROW(cmd.rope(r, r, r, too_big, 1, 1, 0, 1.0f),
               std::invalid_argument);
  EXPECT_THROW(cmd.rope(r, r, r, 1, too_big, 1, 0, 1.0f),
               std::invalid_argument);
  EXPECT_THROW(cmd.rope(r, r, r, 1, 1, too_big, 0, 1.0f),
               std::invalid_argument);
  EXPECT_THROW(cmd.rope(r, r, r, 2, 1, 1,
                        std::numeric_limits<std::uint32_t>::max(), 1.0f),
               std::invalid_argument);

  EXPECT_THROW(cmd.swiglu(r, r, r, 0), std::invalid_argument);
  EXPECT_THROW(cmd.swiglu(r, r, r, -1), std::invalid_argument);
  EXPECT_THROW(cmd.swiglu(r, r, r, too_big), std::invalid_argument);

  EXPECT_THROW(cmd.add(r, r, 0), std::invalid_argument);
  EXPECT_THROW(cmd.add(r, r, -1), std::invalid_argument);
  EXPECT_THROW(cmd.add(r, r, too_big), std::invalid_argument);
}

}  // namespace
}  // namespace forge::metal
