#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <forge/accelerators/metal.hpp>
#include <forge/shape.hpp>
#include <limits>
#include <numbers>
#include <stdexcept>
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

constexpr std::size_t kGuardFloats = 16;
constexpr std::uint32_t kOutputGuardBits = 0x7FC0BEEFu;

float nan_guard_value() { return std::numeric_limits<float>::quiet_NaN(); }

float output_guard_value() {
  float v = 0.0f;
  std::memcpy(&v, &kOutputGuardBits, sizeof(v));
  return v;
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
  const std::size_t mn = static_cast<std::size_t>(m * n);
  std::fill(out, out + mn, 0.0);
  for (Dim r = 0; r < m; ++r) {
    double* out_row = out + static_cast<std::size_t>(r * n);
    for (Dim i = 0; i < k; ++i) {
      const double av =
          static_cast<double>(a[static_cast<std::size_t>(r * k + i)]);
      const float* w_row = w + static_cast<std::size_t>(i * n);
      for (Dim c = 0; c < n; ++c) {
        out_row[c] += av * static_cast<double>(w_row[c]);
      }
    }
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
};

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

void check_shape(Context& ctx, float* a_buf, float* w_buf, float* bias_buf,
                 float* out_buf, Dim m, Dim k, Dim n, std::uint64_t seed,
                 std::vector<double>& want, std::vector<double>& want_bias,
                 std::vector<double>& got64, double& worst_rel) {
  const std::size_t a_n = static_cast<std::size_t>(m * k);
  const std::size_t w_n = static_cast<std::size_t>(k * n);
  const std::size_t b_n = static_cast<std::size_t>(n);
  const std::size_t o_n = static_cast<std::size_t>(m * n);

  const float nan_g = nan_guard_value();
  const float out_g = output_guard_value();
  std::fill(a_buf, a_buf + kGuardFloats, nan_g);
  std::fill(a_buf + kGuardFloats + a_n, a_buf + 2 * kGuardFloats + a_n, nan_g);
  std::fill(w_buf, w_buf + kGuardFloats, nan_g);
  std::fill(w_buf + kGuardFloats + w_n, w_buf + 2 * kGuardFloats + w_n, nan_g);
  std::fill(bias_buf, bias_buf + kGuardFloats, nan_g);
  std::fill(bias_buf + kGuardFloats + b_n, bias_buf + 2 * kGuardFloats + b_n,
            nan_g);

  float* a_ptr = a_buf + kGuardFloats;
  float* w_ptr = w_buf + kGuardFloats;
  float* b_ptr = bias_buf + kGuardFloats;
  float* o_ptr = out_buf + kGuardFloats;

  fill_normal(a_ptr, a_n, seed);
  fill_normal(w_ptr, w_n, seed + 101);
  fill_normal(b_ptr, b_n, seed + 202);

  want.resize(o_n);
  matmul_ref(a_ptr, w_ptr, want.data(), m, k, n);
  want_bias.resize(o_n);
  for (Dim r = 0; r < m; ++r) {
    for (Dim c = 0; c < n; ++c) {
      want_bias[static_cast<std::size_t>(r * n + c)] =
          want[static_cast<std::size_t>(r * n + c)] +
          static_cast<double>(b_ptr[c]);
    }
  }

  const auto a_ref = *find(ctx, a_ptr, a_n * sizeof(float));
  const auto w_ref = *find(ctx, w_ptr, w_n * sizeof(float));
  const auto b_ref = *find(ctx, b_ptr, b_n * sizeof(float));
  const auto o_ref = *find(ctx, o_ptr, o_n * sizeof(float));

  got64.resize(o_n);
  for (const bool with_bias : {false, true}) {
    std::fill(out_buf, out_buf + o_n + 2 * kGuardFloats, out_g);
    GpuCounters counters;
    Commands cmd(ctx);
    cmd.matmul(a_ref, w_ref, o_ref, m, k, n, with_bias ? b_ref : Ref{});
    cmd.run(counters);

    ASSERT_TRUE(guard_intact(out_buf, o_n))
        << "output guard corrupted for " << m << "x" << k << "x" << n
        << " bias=" << with_bias;

    for (std::size_t i = 0; i < o_n; ++i) {
      got64[i] = static_cast<double>(o_ptr[i]);
    }
    const auto& ref = with_bias ? want_bias : want;
    const auto report =
        forge::testing::evaluate_close("matmul", got64, ref, kMetalMatmulRow);
    ASSERT_TRUE(report.pass) << m << "x" << k << "x" << n
                             << " bias=" << with_bias << ": " << report.detail;
    worst_rel = std::max(worst_rel, max_rel_error(got64, ref));
  }
}

TEST(MetalMatmulTest, ShapeSweepAndLargeShapesWithGuards) {
  FORGE_METAL_CONTEXT(ctx);

  const std::vector<Dim> ms = {1, 2, 15, 16, 17, 33};
  const std::vector<Dim> ks = {1, 7, 8, 9, 64, 896};
  const std::vector<Dim> ns = {1, 3, 31, 32, 33, 127, 128, 129, 300};

  struct Shape {
    Dim m;
    Dim k;
    Dim n;
  };
  std::vector<Shape> shapes;
  for (const Dim m : ms) {
    for (const Dim k : ks) {
      for (const Dim n : ns) {
        shapes.push_back({m, k, n});
      }
    }
  }
  shapes.push_back({1, 896, 151936});
  shapes.push_back({16, 4864, 896});
  shapes.push_back({128, 896, 4864});

  std::size_t max_a = 0;
  std::size_t max_w = 0;
  std::size_t max_b = 0;
  std::size_t max_o = 0;
  for (const auto& s : shapes) {
    max_a = std::max(max_a, static_cast<std::size_t>(s.m * s.k));
    max_w = std::max(max_w, static_cast<std::size_t>(s.k * s.n));
    max_b = std::max(max_b, static_cast<std::size_t>(s.n));
    max_o = std::max(max_o, static_cast<std::size_t>(s.m * s.n));
  }

  ScopedBuffer a_buf(ctx->allocator(), max_a + 2 * kGuardFloats);
  ScopedBuffer w_buf(ctx->allocator(), max_w + 2 * kGuardFloats);
  ScopedBuffer b_buf(ctx->allocator(), max_b + 2 * kGuardFloats);
  ScopedBuffer o_buf(ctx->allocator(), max_o + 2 * kGuardFloats);

  std::vector<double> want;
  std::vector<double> want_bias;
  std::vector<double> got64;
  double worst_rel = 0.0;
  std::uint64_t seed = 0xCAFEBABEULL;
  for (const auto& s : shapes) {
    check_shape(*ctx, a_buf.floats(), w_buf.floats(), b_buf.floats(),
                o_buf.floats(), s.m, s.k, s.n, seed, want, want_bias, got64,
                worst_rel);
    if (HasFatalFailure()) return;
    seed += 997;
  }

  std::printf("metal_matmul error %.3e\n", worst_rel);
}

TEST(MetalMatmulTest, MidBufferOffsets) {
  FORGE_METAL_CONTEXT(ctx);
  // Single buffer holding a, w, bias, and out at non-page-aligned offsets.
  const std::size_t a_off = 3;
  const std::size_t w_off = 4099;
  const std::size_t b_off = 20001;
  const std::size_t o_off = 22005;
  const std::size_t total = o_off + 2048;

  ScopedBuffer buf(ctx->allocator(), total);
  float* base = buf.floats();
  std::fill(base, base + total, nan_guard_value());

  for (const Dim m : {Dim{1}, Dim{17}}) {
    const Dim k = 13;
    const Dim n = 35;
    const std::size_t a_n = static_cast<std::size_t>(m * k);
    const std::size_t w_n = static_cast<std::size_t>(k * n);
    const std::size_t b_n = static_cast<std::size_t>(n);
    const std::size_t o_n = static_cast<std::size_t>(m * n);

    fill_normal(base + a_off, a_n, 0x1111 + static_cast<std::uint64_t>(m));
    fill_normal(base + w_off, w_n, 0x2222 + static_cast<std::uint64_t>(m));
    fill_normal(base + b_off, b_n, 0x3333 + static_cast<std::uint64_t>(m));
    std::fill(base + o_off - kGuardFloats, base + o_off + o_n + kGuardFloats,
              output_guard_value());

    std::vector<double> want(o_n);
    matmul_ref(base + a_off, base + w_off, want.data(), m, k, n);
    for (Dim r = 0; r < m; ++r) {
      for (Dim c = 0; c < n; ++c) {
        want[static_cast<std::size_t>(r * n + c)] +=
            static_cast<double>(base[b_off + static_cast<std::size_t>(c)]);
      }
    }

    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.matmul(*find(*ctx, base + a_off, a_n * sizeof(float)),
               *find(*ctx, base + w_off, w_n * sizeof(float)),
               *find(*ctx, base + o_off, o_n * sizeof(float)), m, k, n,
               *find(*ctx, base + b_off, b_n * sizeof(float)));
    cmd.run(counters);

    ASSERT_TRUE(guard_intact(base + o_off - kGuardFloats, o_n));
    std::vector<double> got(o_n);
    for (std::size_t i = 0; i < o_n; ++i) {
      got[i] = static_cast<double>(base[o_off + i]);
    }
    const auto report =
        forge::testing::evaluate_close("matmul", got, want, kMetalMatmulRow);
    ASSERT_TRUE(report.pass) << "m=" << m << ": " << report.detail;
  }
}

TEST(MetalMatmulTest, NonFiniteValuesPropagate) {
  FORGE_METAL_CONTEXT(ctx);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -std::numeric_limits<float>::infinity();

  for (const Dim m : {Dim{1}, Dim{17}}) {
    const Dim k = 11;
    const Dim n = 35;
    const std::size_t a_n = static_cast<std::size_t>(m * k);
    const std::size_t w_n = static_cast<std::size_t>(k * n);
    const std::size_t o_n = static_cast<std::size_t>(m * n);

    ScopedBuffer a_buf(ctx->allocator(), a_n);
    ScopedBuffer w_buf(ctx->allocator(), w_n);
    ScopedBuffer o_buf(ctx->allocator(), o_n);
    float* a = a_buf.floats();
    float* w = w_buf.floats();
    float* o = o_buf.floats();
    std::fill(a, a + a_n, 1.0f);
    std::fill(w, w + w_n, 1.0f);

    // NaN in a[0, 2] poisons row 0.
    a[2] = qnan;
    // +Inf in a[last_row, 9] (k > 8 remainder).
    if (m > 1) a[(m - 1) * k + 9] = pinf;
    // -Inf in w[1, 33] (n > 32 right edge).
    w[1 * n + 33] = ninf;
    // 0 in a and +Inf in w gives NaN (indeterminate).
    if (m > 1) {
      a[1 * k + 0] = 0.0f;
      w[0 * n + 3] = pinf;
    }

    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.matmul(*find(*ctx, a, a_buf.bytes), *find(*ctx, w, w_buf.bytes),
               *find(*ctx, o, o_buf.bytes), m, k, n);
    cmd.run(counters);

    for (Dim c = 0; c < n; ++c) {
      EXPECT_TRUE(std::isnan(o[c])) << "m=" << m << " c=" << c;
    }
    if (m > 1) {
      EXPECT_TRUE(std::isinf(o[(m - 1) * n + 0]) && o[(m - 1) * n + 0] > 0)
          << "m=" << m;
      EXPECT_TRUE(std::isnan(o[1 * n + 3])) << "m=" << m;
      EXPECT_TRUE(std::isinf(o[2 * n + 33]) && o[2 * n + 33] < 0) << "m=" << m;
    }
  }
}

TEST(MetalMatmulTest, RepeatedCallsAreBitIdentical) {
  FORGE_METAL_CONTEXT(ctx);
  for (const Dim m : {Dim{1}, Dim{19}}) {
    const Dim k = 123;
    const Dim n = 135;
    const std::size_t a_n = static_cast<std::size_t>(m * k);
    const std::size_t w_n = static_cast<std::size_t>(k * n);
    const std::size_t o_n = static_cast<std::size_t>(m * n);

    ScopedBuffer a_buf(ctx->allocator(), a_n);
    ScopedBuffer w_buf(ctx->allocator(), w_n);
    ScopedBuffer o1_buf(ctx->allocator(), o_n);
    ScopedBuffer o2_buf(ctx->allocator(), o_n);
    fill_normal(a_buf.floats(), a_n, 0xABCD + static_cast<std::uint64_t>(m));
    fill_normal(w_buf.floats(), w_n, 0xDCBA + static_cast<std::uint64_t>(m));

    const auto a_ref = *find(*ctx, a_buf.ptr, a_buf.bytes);
    const auto w_ref = *find(*ctx, w_buf.ptr, w_buf.bytes);
    const auto o1_ref = *find(*ctx, o1_buf.ptr, o1_buf.bytes);
    const auto o2_ref = *find(*ctx, o2_buf.ptr, o2_buf.bytes);

    GpuCounters counters;
    {
      Commands cmd(*ctx);
      cmd.matmul(a_ref, w_ref, o1_ref, m, k, n);
      cmd.run(counters);
    }
    {
      Commands cmd(*ctx);
      cmd.matmul(a_ref, w_ref, o2_ref, m, k, n);
      cmd.run(counters);
    }
    EXPECT_EQ(std::memcmp(o1_buf.ptr, o2_buf.ptr, o1_buf.bytes), 0)
        << "m=" << m;
  }
}

TEST(MetalMatmulTest, TwoDependentMatmulsInOneCommands) {
  FORGE_METAL_CONTEXT(ctx);
  for (const Dim m : {Dim{1}, Dim{17}}) {
    const Dim k1 = 19;
    const Dim n1 = 35;
    const Dim n2 = 29;
    ScopedBuffer a_buf(ctx->allocator(), static_cast<std::size_t>(m * k1));
    ScopedBuffer w1_buf(ctx->allocator(), static_cast<std::size_t>(k1 * n1));
    ScopedBuffer mid_buf(ctx->allocator(), static_cast<std::size_t>(m * n1));
    ScopedBuffer w2_buf(ctx->allocator(), static_cast<std::size_t>(n1 * n2));
    ScopedBuffer out_buf(ctx->allocator(), static_cast<std::size_t>(m * n2));

    fill_normal(a_buf.floats(), static_cast<std::size_t>(m * k1), 0x4242);
    fill_normal(w1_buf.floats(), static_cast<std::size_t>(k1 * n1), 0x4343);
    fill_normal(w2_buf.floats(), static_cast<std::size_t>(n1 * n2), 0x4444);

    std::vector<double> mid_ref(static_cast<std::size_t>(m * n1));
    matmul_ref(a_buf.floats(), w1_buf.floats(), mid_ref.data(), m, k1, n1);
    std::vector<float> mid_f32(mid_ref.size());
    for (std::size_t i = 0; i < mid_ref.size(); ++i) {
      mid_f32[i] = static_cast<float>(mid_ref[i]);
    }
    std::vector<double> want(static_cast<std::size_t>(m * n2));
    matmul_ref(mid_f32.data(), w2_buf.floats(), want.data(), m, n1, n2);

    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.matmul(*find(*ctx, a_buf.ptr, a_buf.bytes),
               *find(*ctx, w1_buf.ptr, w1_buf.bytes),
               *find(*ctx, mid_buf.ptr, mid_buf.bytes), m, k1, n1);
    cmd.matmul(*find(*ctx, mid_buf.ptr, mid_buf.bytes),
               *find(*ctx, w2_buf.ptr, w2_buf.bytes),
               *find(*ctx, out_buf.ptr, out_buf.bytes), m, n1, n2);
    cmd.run(counters);

    EXPECT_EQ(counters.command_buffers, 1u);
    EXPECT_EQ(counters.dispatches, 2u);

    std::vector<double> got(static_cast<std::size_t>(m * n2));
    const float* o = out_buf.floats();
    for (std::size_t i = 0; i < got.size(); ++i) {
      got[i] = static_cast<double>(o[i]);
    }
    const auto report =
        forge::testing::evaluate_close("matmul", got, want, kMetalMatmulRow);
    ASSERT_TRUE(report.pass) << "m=" << m << ": " << report.detail;
  }
}

TEST(MetalMatmulTest, InvalidSizesThrowInvalidArgument) {
  FORGE_METAL_CONTEXT(ctx);
  ScopedBuffer buf(ctx->allocator(), 16);
  const auto r = *find(*ctx, buf.ptr, buf.bytes);
  const Dim too_big =
      static_cast<Dim>(std::numeric_limits<std::uint32_t>::max()) + 1;
  Commands cmd(*ctx);
  EXPECT_THROW(cmd.matmul(r, r, r, 0, 1, 1), std::invalid_argument);
  EXPECT_THROW(cmd.matmul(r, r, r, 1, 0, 1), std::invalid_argument);
  EXPECT_THROW(cmd.matmul(r, r, r, 1, 1, 0), std::invalid_argument);
  EXPECT_THROW(cmd.matmul(r, r, r, -1, 1, 1), std::invalid_argument);
  EXPECT_THROW(cmd.matmul(r, r, r, too_big, 1, 1), std::invalid_argument);
  EXPECT_THROW(cmd.matmul(r, r, r, 1, too_big, 1), std::invalid_argument);
  EXPECT_THROW(cmd.matmul(r, r, r, 1, 1, too_big), std::invalid_argument);
}

}  // namespace
}  // namespace forge::metal
