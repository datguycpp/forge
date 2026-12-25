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
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "commands.hpp"
#include "fixtures.hpp"
#include "metal_test_util.hpp"

namespace forge::metal {
namespace {

constexpr forge::testing::ToleranceRow kMetalAttentionRow{
    "metal_attention",
    4e-6,
    1e-5,
    forge::testing::ReductionClass::Deep,
    forge::testing::NonFinitePolicy::Undeclared,
    "benign inputs"};

constexpr std::size_t kGuardFloats = 16;
constexpr std::size_t kGuardRows = 4;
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

std::string first_mismatch(const std::vector<double>& got,
                           const std::vector<double>& want, Dim heads,
                           Dim d_head,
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
      const std::size_t d_sz = static_cast<std::size_t>(d_head);
      const std::size_t h_sz = static_cast<std::size_t>(heads);
      const std::size_t j = i % d_sz;
      const std::size_t rh = i / d_sz;
      const std::size_t h = rh % h_sz;
      const std::size_t r = rh / h_sz;
      std::ostringstream os;
      os << "first_bad=(row=" << r << ",head=" << h << ",j=" << j
         << ") got=" << got[i] << " want=" << want[i];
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

void attention_ref_f64(const float* q, const float* keys, const float* values,
                       double* out, Dim m, Dim past, Dim heads, Dim kv_heads,
                       Dim d_head) {
  const Dim group = heads / kv_heads;
  const std::size_t d_sz = static_cast<std::size_t>(d_head);
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d_sz;
  const std::size_t max_pos = static_cast<std::size_t>(past + m);
  std::vector<double> scores(max_pos);

  for (Dim r = 0; r < m; ++r) {
    const std::size_t limit = static_cast<std::size_t>(past + r + 1);
    for (Dim h = 0; h < heads; ++h) {
      const Dim g = h / group;
      const std::size_t q_base =
          (static_cast<std::size_t>(r * heads + h)) * d_sz;
      double max_s = -std::numeric_limits<double>::infinity();
      for (std::size_t p = 0; p < limit; ++p) {
        const std::size_t k_base =
            p * kv_stride + static_cast<std::size_t>(g) * d_sz;
        double dot = 0.0;
        for (std::size_t j = 0; j < d_sz; ++j) {
          dot += static_cast<double>(q[q_base + j]) *
                 static_cast<double>(keys[k_base + j]);
        }
        scores[p] = dot;
        if (dot > max_s) max_s = dot;
      }
      double sum_w = 0.0;
      for (std::size_t j = 0; j < d_sz; ++j) out[q_base + j] = 0.0;
      for (std::size_t p = 0; p < limit; ++p) {
        const double w = std::exp(scores[p] - max_s);
        sum_w += w;
        const std::size_t v_base =
            p * kv_stride + static_cast<std::size_t>(g) * d_sz;
        for (std::size_t j = 0; j < d_sz; ++j) {
          out[q_base + j] += w * static_cast<double>(values[v_base + j]);
        }
      }
      for (std::size_t j = 0; j < d_sz; ++j) out[q_base + j] /= sum_w;
    }
  }
}

void run_attention_case(Context& ctx, Dim m, Dim past, Dim heads, Dim kv_heads,
                        Dim d_head, std::uint64_t seed, double& worst_rel) {
  const std::size_t d_sz = static_cast<std::size_t>(d_head);
  const std::size_t q_n = static_cast<std::size_t>(m * heads) * d_sz;
  const std::size_t positions = static_cast<std::size_t>(past + m);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * d_sz;
  const std::size_t kv_n = (positions + kGuardRows) * kv_row;

  ScopedBuffer q_buf(ctx.allocator(), q_n + 2 * kGuardFloats);
  ScopedBuffer k_buf(ctx.allocator(), kv_n + 2 * kGuardFloats);
  ScopedBuffer v_buf(ctx.allocator(), kv_n + 2 * kGuardFloats);
  ScopedBuffer o_buf(ctx.allocator(), q_n + 2 * kGuardFloats);

  fill_nan_guards(q_buf.floats(), q_n);
  fill_nan_guards(k_buf.floats(), kv_n);
  fill_nan_guards(v_buf.floats(), kv_n);
  fill_out_guards(o_buf.floats(), q_n);

  float* q = q_buf.floats() + kGuardFloats;
  float* k = k_buf.floats() + kGuardFloats;
  float* v = v_buf.floats() + kGuardFloats;
  float* o = o_buf.floats() + kGuardFloats;

  const std::size_t active_kv = positions * kv_row;
  fill_normal(q, q_n, seed);
  fill_normal(k, active_kv, seed + 17);
  fill_normal(v, active_kv, seed + 31);
  // Scale q and k gently so raw dot products remain well-conditioned across
  // d_head up to 256.
  const float inv_s =
      static_cast<float>(1.0 / std::sqrt(static_cast<double>(d_head)));
  for (std::size_t i = 0; i < q_n; ++i) q[i] *= inv_s;

  // Guard rows after past + m hold NaN so any out-of-bounds read poisons out.
  std::fill(k + active_kv, k + kv_n, nan_guard_value());
  std::fill(v + active_kv, v + kv_n, nan_guard_value());

  std::vector<double> want(q_n);
  attention_ref_f64(q, k, v, want.data(), m, past, heads, kv_heads, d_head);

  GpuCounters counters;
  Commands cmd(ctx);
  cmd.attention(
      *find(ctx, q, q_n * sizeof(float)), *find(ctx, k, kv_n * sizeof(float)),
      *find(ctx, v, kv_n * sizeof(float)), *find(ctx, o, q_n * sizeof(float)),
      m, past, heads, kv_heads, d_head);
  cmd.run(counters);

  const std::string shape = "m=" + std::to_string(m) +
                            " past=" + std::to_string(past) +
                            " heads=" + std::to_string(heads) +
                            " kv_heads=" + std::to_string(kv_heads) +
                            " d_head=" + std::to_string(d_head);
  ASSERT_TRUE(guard_intact(o_buf.floats(), q_n))
      << "attention guard corrupted for " << shape;

  std::vector<double> got(q_n);
  for (std::size_t i = 0; i < q_n; ++i) got[i] = static_cast<double>(o[i]);

  const auto report = forge::testing::evaluate_close("attention", got, want,
                                                     kMetalAttentionRow);
  ASSERT_TRUE(report.pass) << shape << ": " << report.detail << " "
                           << first_mismatch(got, want, heads, d_head,
                                             kMetalAttentionRow);
  worst_rel = std::max(worst_rel, max_rel_error(got, want));
}

TEST(MetalAttentionTest, ShapeSweep) {
  FORGE_METAL_CONTEXT(ctx);

  const std::vector<std::pair<Dim, Dim>> head_pairs = {
      {1, 1}, {4, 2}, {14, 2}, {3, 3}};
  const std::vector<Dim> d_heads = {2, 8, 64, 100, 256};
  const std::vector<Dim> pasts = {0, 1, 31, 32, 33, 500};
  const std::vector<Dim> ms = {1, 2, 7, 8, 9, 40};

  double worst_rel = 0.0;
  std::uint64_t seed = 0x515151ULL;
  for (const auto [heads, kv_heads] : head_pairs) {
    for (const Dim d_head : d_heads) {
      for (const Dim past : pasts) {
        for (const Dim m : ms) {
          run_attention_case(*ctx, m, past, heads, kv_heads, d_head, seed,
                             worst_rel);
          if (HasFatalFailure()) return;
          seed += 97;
        }
      }
    }
  }

  // Long context with m = 1.
  run_attention_case(*ctx, 1, 4000, 4, 2, 64, 0x626262ULL, worst_rel);
  if (HasFatalFailure()) return;

  std::printf("metal_attention error %.3e\n", worst_rel);
}

TEST(MetalAttentionTest, Causality) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 12;
  const Dim past = 19;
  const Dim heads = 4;
  const Dim kv_heads = 2;
  const Dim d_head = 64;
  const std::size_t d_sz = static_cast<std::size_t>(d_head);
  const std::size_t q_n = static_cast<std::size_t>(m * heads) * d_sz;
  const std::size_t positions = static_cast<std::size_t>(past + m);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * d_sz;
  const std::size_t kv_n = (positions + kGuardRows) * kv_row;

  ScopedBuffer q_buf(ctx->allocator(), q_n);
  ScopedBuffer k_buf(ctx->allocator(), kv_n);
  ScopedBuffer v_buf(ctx->allocator(), kv_n);
  ScopedBuffer o1_buf(ctx->allocator(), q_n);
  ScopedBuffer o2_buf(ctx->allocator(), q_n);

  fill_normal(q_buf.floats(), q_n, 0x1111ULL);
  fill_normal(k_buf.floats(), kv_n, 0x2222ULL);
  fill_normal(v_buf.floats(), kv_n, 0x3333ULL);

  const auto r_q = *find(*ctx, q_buf.ptr, q_buf.bytes);
  const auto r_k = *find(*ctx, k_buf.ptr, k_buf.bytes);
  const auto r_v = *find(*ctx, v_buf.ptr, v_buf.bytes);
  const auto r_o1 = *find(*ctx, o1_buf.ptr, o1_buf.bytes);
  const auto r_o2 = *find(*ctx, o2_buf.ptr, o2_buf.bytes);

  {
    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.attention(r_q, r_k, r_v, r_o1, m, past, heads, kv_heads, d_head);
    cmd.run(counters);
  }

  // Flip all positions after past + check_row (and guard rows) to huge values
  // and verify rows [0, check_row] are bit-identical.
  const Dim check_row = 5;
  const std::size_t start_pos = static_cast<std::size_t>(past + check_row + 1);
  float* k = k_buf.floats();
  float* v = v_buf.floats();
  for (std::size_t p = start_pos; p < positions + kGuardRows; ++p) {
    std::fill(k + p * kv_row, k + (p + 1) * kv_row, nan_guard_value());
    std::fill(v + p * kv_row, v + (p + 1) * kv_row, 1e20f);
  }
  {
    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.attention(r_q, r_k, r_v, r_o2, m, past, heads, kv_heads, d_head);
    cmd.run(counters);
  }

  const float* o1 = o1_buf.floats();
  const float* o2 = o2_buf.floats();
  const std::size_t prefix =
      static_cast<std::size_t>((check_row + 1) * heads) * d_sz;
  for (std::size_t i = 0; i < prefix; ++i) {
    const std::uint32_t b1 = float_bits(o1[i]);
    const std::uint32_t b2 = float_bits(o2[i]);
    const std::size_t bad_row = i / (static_cast<std::size_t>(heads) * d_sz);
    ASSERT_EQ(b1, b2) << "causality violated at idx=" << i << " row=" << bad_row
                      << " o1=" << o1[i] << " o2=" << o2[i];
  }
}

TEST(MetalAttentionTest, LargeScoresNoOverflow) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 1;
  const Dim past = 63;
  const Dim heads = 2;
  const Dim kv_heads = 2;
  const Dim d_head = 64;
  const std::size_t d_sz = static_cast<std::size_t>(d_head);
  const std::size_t q_n = static_cast<std::size_t>(m * heads) * d_sz;
  const std::size_t positions = static_cast<std::size_t>(past + m);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * d_sz;
  const std::size_t kv_n = positions * kv_row;

  ScopedBuffer q_buf(ctx->allocator(), q_n);
  ScopedBuffer k_buf(ctx->allocator(), kv_n);
  ScopedBuffer v_buf(ctx->allocator(), kv_n);
  ScopedBuffer o_buf(ctx->allocator(), q_n);

  float* q = q_buf.floats();
  float* k = k_buf.floats();
  float* v = v_buf.floats();
  float* o = o_buf.floats();
  std::fill(q, q + q_n, 1.0f);
  fill_normal(v, kv_n, 0x4444ULL);
  // Scores around 500: exp(500) overflows F32 unless max is subtracted.
  for (std::size_t p = 0; p < positions; ++p) {
    const float val = (500.0f + 0.05f * static_cast<float>(p % 17)) /
                      static_cast<float>(d_head);
    std::fill(k + p * kv_row, k + (p + 1) * kv_row, val);
  }

  std::vector<double> want(q_n);
  attention_ref_f64(q, k, v, want.data(), m, past, heads, kv_heads, d_head);

  GpuCounters counters;
  Commands cmd(*ctx);
  cmd.attention(*find(*ctx, q, q_buf.bytes), *find(*ctx, k, k_buf.bytes),
                *find(*ctx, v, v_buf.bytes), *find(*ctx, o, o_buf.bytes), m,
                past, heads, kv_heads, d_head);
  cmd.run(counters);

  std::vector<double> got(q_n);
  for (std::size_t i = 0; i < q_n; ++i) got[i] = static_cast<double>(o[i]);
  const auto report = forge::testing::evaluate_close("attention", got, want,
                                                     kMetalAttentionRow);
  ASSERT_TRUE(report.pass) << report.detail << " "
                           << first_mismatch(got, want, heads, d_head,
                                             kMetalAttentionRow);
}

TEST(MetalAttentionTest, AscendingScores) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 1;
  const Dim past = 127;
  const Dim heads = 2;
  const Dim kv_heads = 1;
  const Dim d_head = 32;
  const std::size_t d_sz = static_cast<std::size_t>(d_head);
  const std::size_t q_n = static_cast<std::size_t>(m * heads) * d_sz;
  const std::size_t positions = static_cast<std::size_t>(past + m);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * d_sz;
  const std::size_t kv_n = positions * kv_row;

  ScopedBuffer q_buf(ctx->allocator(), q_n);
  ScopedBuffer k_buf(ctx->allocator(), kv_n);
  ScopedBuffer v_buf(ctx->allocator(), kv_n);
  ScopedBuffer o_buf(ctx->allocator(), q_n);

  float* q = q_buf.floats();
  float* k = k_buf.floats();
  float* v = v_buf.floats();
  float* o = o_buf.floats();
  std::fill(q, q + q_n, 1.0f);
  fill_normal(v, kv_n, 0x5555ULL);
  for (std::size_t p = 0; p < positions; ++p) {
    // Strictly ascending scores across every position.
    const float val =
        (static_cast<float>(p) * 0.25f) / static_cast<float>(d_head);
    std::fill(k + p * kv_row, k + (p + 1) * kv_row, val);
  }

  std::vector<double> want(q_n);
  attention_ref_f64(q, k, v, want.data(), m, past, heads, kv_heads, d_head);

  GpuCounters counters;
  Commands cmd(*ctx);
  cmd.attention(*find(*ctx, q, q_buf.bytes), *find(*ctx, k, k_buf.bytes),
                *find(*ctx, v, v_buf.bytes), *find(*ctx, o, o_buf.bytes), m,
                past, heads, kv_heads, d_head);
  cmd.run(counters);

  std::vector<double> got(q_n);
  for (std::size_t i = 0; i < q_n; ++i) got[i] = static_cast<double>(o[i]);
  const auto report = forge::testing::evaluate_close("attention", got, want,
                                                     kMetalAttentionRow);
  ASSERT_TRUE(report.pass) << report.detail << " "
                           << first_mismatch(got, want, heads, d_head,
                                             kMetalAttentionRow);
}

// One score of 500 among zeros, at each position in turn: whichever SIMD-group
// holds it, its value is the result, and exp(500) must not be computed. Rows
// that do not see that position give the mean of what they see.
TEST(MetalAttentionTest, OneDominantScoreSelectsItsValue) {
  FORGE_METAL_CONTEXT(ctx);
  constexpr std::size_t kPositions = 70;
  constexpr std::size_t kWidth = 40;
  for (const std::size_t rows : {std::size_t{1}, std::size_t{12}}) {
    ScopedBuffer q(ctx->allocator(), rows * kWidth);
    ScopedBuffer k(ctx->allocator(), kPositions * kWidth);
    ScopedBuffer v(ctx->allocator(), kPositions * kWidth);
    ScopedBuffer o(ctx->allocator(), rows * kWidth);
    std::fill_n(q.floats(), rows * kWidth, 1.0f);
    fill_normal(v.floats(), kPositions * kWidth, 0x5151ULL);
    for (std::size_t p = 0; p < kPositions; ++p) {
      std::fill_n(k.floats(), kPositions * kWidth, 0.0f);
      k.floats()[p * kWidth + p % kWidth] = 500.0f;
      GpuCounters counters;
      Commands cmd(*ctx);
      cmd.attention(*find(*ctx, q.ptr, q.bytes), *find(*ctx, k.ptr, k.bytes),
                    *find(*ctx, v.ptr, v.bytes), *find(*ctx, o.ptr, o.bytes),
                    static_cast<Dim>(rows), static_cast<Dim>(kPositions - rows),
                    1, 1, kWidth);
      cmd.run(counters);
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t seen = kPositions - rows + r + 1;
        for (std::size_t j = 0; j < kWidth; ++j) {
          const float got = o.floats()[r * kWidth + j];
          if (p < seen) {
            ASSERT_EQ(got, v.floats()[p * kWidth + j])
                << "row " << r << " position " << p << " component " << j;
          } else {
            double mean = 0;
            for (std::size_t s = 0; s < seen; ++s) {
              mean += static_cast<double>(v.floats()[s * kWidth + j]);
            }
            ASSERT_NEAR(got, mean / static_cast<double>(seen), 2e-6)
                << "row " << r << " position " << p << " component " << j;
          }
        }
      }
    }
  }
}

// Scores that rise with the position, so that the maximum is raised in nearly
// every tile and what was summed is scaled down each time. Powers of two keep
// the scores exact in F32: their rounding is not what is tested here.
TEST(MetalAttentionTest, RisingScores) {
  FORGE_METAL_CONTEXT(ctx);
  constexpr Dim kRows = 19;
  constexpr Dim kPast = 400;
  constexpr Dim kWidth = 16;
  for (const float slope : {0.0078125f, 0.25f, 4.0f}) {
    ScopedBuffer q(ctx->allocator(), kRows * kWidth);
    ScopedBuffer k(ctx->allocator(), (kPast + kRows) * kWidth);
    ScopedBuffer v(ctx->allocator(), (kPast + kRows) * kWidth);
    ScopedBuffer o(ctx->allocator(), kRows * kWidth);
    std::fill_n(q.floats(), kRows * kWidth, 0.25f);
    fill_normal(v.floats(), (kPast + kRows) * kWidth, 0x6161ULL);
    for (Dim p = 0; p < kPast + kRows; ++p) {
      std::fill_n(k.floats() + p * kWidth, kWidth,
                  slope * static_cast<float>(p) / 4.0f);
    }
    std::vector<double> want(static_cast<std::size_t>(kRows * kWidth));
    attention_ref_f64(q.floats(), k.floats(), v.floats(), want.data(), kRows,
                      kPast, 1, 1, kWidth);
    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.attention(*find(*ctx, q.ptr, q.bytes), *find(*ctx, k.ptr, k.bytes),
                  *find(*ctx, v.ptr, v.bytes), *find(*ctx, o.ptr, o.bytes),
                  kRows, kPast, 1, 1, kWidth);
    cmd.run(counters);
    const std::vector<double> got(o.floats(), o.floats() + kRows * kWidth);
    const auto report =
        forge::testing::evaluate_close("rising", got, want, kMetalAttentionRow);
    ASSERT_TRUE(report.pass) << "slope " << slope << ": " << report.detail;
  }
}

TEST(MetalAttentionTest, EqualScoresGiveMean) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 3;
  const Dim past = 37;
  const Dim heads = 4;
  const Dim kv_heads = 2;
  const Dim d_head = 64;
  const std::size_t d_sz = static_cast<std::size_t>(d_head);
  const std::size_t q_n = static_cast<std::size_t>(m * heads) * d_sz;
  const std::size_t positions = static_cast<std::size_t>(past + m);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * d_sz;
  const std::size_t kv_n = positions * kv_row;

  ScopedBuffer q_buf(ctx->allocator(), q_n);
  ScopedBuffer k_buf(ctx->allocator(), kv_n);
  ScopedBuffer v_buf(ctx->allocator(), kv_n);
  ScopedBuffer o_buf(ctx->allocator(), q_n);

  float* q = q_buf.floats();
  float* k = k_buf.floats();
  float* v = v_buf.floats();
  float* o = o_buf.floats();
  fill_normal(q, q_n, 0x6666ULL);
  std::fill(k, k + kv_n, 0.0f);  // all dot products are 0
  fill_normal(v, kv_n, 0x7777ULL);

  const Dim group = heads / kv_heads;
  std::vector<double> want(q_n, 0.0);
  for (Dim r = 0; r < m; ++r) {
    const std::size_t count = static_cast<std::size_t>(past + r + 1);
    for (Dim h = 0; h < heads; ++h) {
      const Dim g = h / group;
      const std::size_t o_base = static_cast<std::size_t>(r * heads + h) * d_sz;
      for (std::size_t p = 0; p < count; ++p) {
        const std::size_t v_base =
            p * kv_row + static_cast<std::size_t>(g) * d_sz;
        for (std::size_t j = 0; j < d_sz; ++j) {
          want[o_base + j] += static_cast<double>(v[v_base + j]);
        }
      }
      for (std::size_t j = 0; j < d_sz; ++j) {
        want[o_base + j] /= static_cast<double>(count);
      }
    }
  }

  GpuCounters counters;
  Commands cmd(*ctx);
  cmd.attention(*find(*ctx, q, q_buf.bytes), *find(*ctx, k, k_buf.bytes),
                *find(*ctx, v, v_buf.bytes), *find(*ctx, o, o_buf.bytes), m,
                past, heads, kv_heads, d_head);
  cmd.run(counters);

  std::vector<double> got(q_n);
  for (std::size_t i = 0; i < q_n; ++i) got[i] = static_cast<double>(o[i]);
  const auto report = forge::testing::evaluate_close("attention", got, want,
                                                     kMetalAttentionRow);
  ASSERT_TRUE(report.pass) << report.detail << " "
                           << first_mismatch(got, want, heads, d_head,
                                             kMetalAttentionRow);
}

TEST(MetalAttentionTest, NanAndPlusInfKeyPoisonsExactlySeeingRowsAndHeads) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 4;
  const Dim past = 35;
  const Dim heads = 4;
  const Dim kv_heads = 2;
  const Dim d_head = 64;
  const std::size_t d_sz = static_cast<std::size_t>(d_head);
  const std::size_t q_n = static_cast<std::size_t>(m * heads) * d_sz;
  const std::size_t positions = static_cast<std::size_t>(past + m);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * d_sz;
  const std::size_t kv_n = positions * kv_row;

  ScopedBuffer q_buf(ctx->allocator(), q_n);
  ScopedBuffer k_buf(ctx->allocator(), kv_n);
  ScopedBuffer v_buf(ctx->allocator(), kv_n);
  ScopedBuffer o_buf(ctx->allocator(), q_n);

  float* q = q_buf.floats();
  float* k = k_buf.floats();
  float* v = v_buf.floats();
  float* o = o_buf.floats();

  const std::size_t poison_pos = static_cast<std::size_t>(past + 2);
  const Dim poison_kv_head = 1;  // seen by heads 2 and 3 only

  for (const bool use_plus_inf : {false, true}) {
    fill_normal(q, q_n, 0x8888ULL);
    fill_normal(k, kv_n, 0x9999ULL);
    fill_normal(v, kv_n, 0xAAAAULL);
    const std::size_t p_base =
        poison_pos * kv_row + static_cast<std::size_t>(poison_kv_head) * d_sz;
    if (use_plus_inf) {
      // Force an exact +inf score on the poisoned kv_head at poison_pos.
      for (Dim r = 0; r < m; ++r) {
        for (Dim h = 0; h < heads; ++h) {
          const std::size_t qb = static_cast<std::size_t>(r * heads + h) * d_sz;
          q[qb] = 1e10f;
          q[qb + 1] = 1.0f;
          for (std::size_t j = 2; j < d_sz; ++j) q[qb + j] = 0.0f;
        }
      }
      for (std::size_t p = 0; p < positions; ++p) {
        for (Dim g = 0; g < kv_heads; ++g) {
          const std::size_t kb =
              p * kv_row + static_cast<std::size_t>(g) * d_sz;
          k[kb] = 0.0f;
          k[kb + 1] = 0.5f;
          for (std::size_t j = 2; j < d_sz; ++j) k[kb + j] = 0.0f;
        }
      }
      k[p_base] = 1e30f;
    } else {
      k[p_base + 3] = nan_guard_value();
    }

    GpuCounters counters;
    Commands cmd(*ctx);
    cmd.attention(*find(*ctx, q, q_buf.bytes), *find(*ctx, k, k_buf.bytes),
                  *find(*ctx, v, v_buf.bytes), *find(*ctx, o, o_buf.bytes), m,
                  past, heads, kv_heads, d_head);
    cmd.run(counters);

    for (Dim r = 0; r < m; ++r) {
      const bool row_sees = static_cast<std::size_t>(past + r) >= poison_pos;
      for (Dim h = 0; h < heads; ++h) {
        const bool head_sees = (h / (heads / kv_heads)) == poison_kv_head;
        const bool poisoned = row_sees && head_sees;
        const std::size_t o_base =
            static_cast<std::size_t>(r * heads + h) * d_sz;
        for (std::size_t j = 0; j < d_sz; ++j) {
          if (poisoned) {
            ASSERT_TRUE(std::isnan(o[o_base + j]))
                << "plus_inf=" << use_plus_inf << " r=" << r << " h=" << h
                << " j=" << j << " got=" << o[o_base + j];
          } else {
            ASSERT_TRUE(std::isfinite(o[o_base + j]))
                << "plus_inf=" << use_plus_inf << " r=" << r << " h=" << h
                << " j=" << j << " got=" << o[o_base + j];
          }
        }
      }
    }
  }
}

TEST(MetalAttentionTest, MinusInfScoresGetWeightZero) {
  FORGE_METAL_CONTEXT(ctx);
  const Dim m = 1;
  const Dim past = 39;
  const Dim heads = 2;
  const Dim kv_heads = 2;
  const Dim d_head = 32;
  const std::size_t d_sz = static_cast<std::size_t>(d_head);
  const std::size_t q_n = static_cast<std::size_t>(m * heads) * d_sz;
  const std::size_t positions = static_cast<std::size_t>(past + m);
  const std::size_t kv_row = static_cast<std::size_t>(kv_heads) * d_sz;
  const std::size_t kv_n = positions * kv_row;

  ScopedBuffer q_buf(ctx->allocator(), q_n);
  ScopedBuffer k_buf(ctx->allocator(), kv_n);
  ScopedBuffer v_buf(ctx->allocator(), kv_n);
  ScopedBuffer o_buf(ctx->allocator(), q_n);

  float* q = q_buf.floats();
  float* k = k_buf.floats();
  float* v = v_buf.floats();
  float* o = o_buf.floats();

  std::fill(q, q + q_n, 0.0f);
  std::fill(k, k + kv_n, 0.0f);
  fill_normal(v, kv_n, 0xBBBBULL);

  for (Dim h = 0; h < heads; ++h) {
    const std::size_t qb = static_cast<std::size_t>(h) * d_sz;
    q[qb] = 1e10f;
    q[qb + 1] = 1.0f;
  }
  // Odd positions get score -inf with huge finite values; even positions get
  // finite score 1.0.
  for (std::size_t p = 0; p < positions; ++p) {
    for (Dim g = 0; g < kv_heads; ++g) {
      const std::size_t base = p * kv_row + static_cast<std::size_t>(g) * d_sz;
      if (p % 2 == 1) {
        k[base] = -1e30f;
        std::fill(v + base, v + base + d_sz, 1e20f);
      } else {
        k[base + 1] = 1.0f;
      }
    }
  }

  std::vector<double> want(q_n, 0.0);
  const std::size_t even_count = (positions + 1) / 2;
  for (Dim h = 0; h < heads; ++h) {
    const std::size_t ob = static_cast<std::size_t>(h) * d_sz;
    for (std::size_t p = 0; p < positions; p += 2) {
      const std::size_t vb = p * kv_row + static_cast<std::size_t>(h) * d_sz;
      for (std::size_t j = 0; j < d_sz; ++j) {
        want[ob + j] += static_cast<double>(v[vb + j]);
      }
    }
    for (std::size_t j = 0; j < d_sz; ++j) {
      want[ob + j] /= static_cast<double>(even_count);
    }
  }

  GpuCounters counters;
  Commands cmd(*ctx);
  cmd.attention(*find(*ctx, q, q_buf.bytes), *find(*ctx, k, k_buf.bytes),
                *find(*ctx, v, v_buf.bytes), *find(*ctx, o, o_buf.bytes), m,
                past, heads, kv_heads, d_head);
  cmd.run(counters);

  std::vector<double> got(q_n);
  for (std::size_t i = 0; i < q_n; ++i) got[i] = static_cast<double>(o[i]);
  const auto report = forge::testing::evaluate_close("attention", got, want,
                                                     kMetalAttentionRow);
  ASSERT_TRUE(report.pass) << report.detail << " "
                           << first_mismatch(got, want, heads, d_head,
                                             kMetalAttentionRow);
}

TEST(MetalAttentionTest, InvalidSizesThrowInvalidArgument) {
  FORGE_METAL_CONTEXT(ctx);
  ScopedBuffer buf(ctx->allocator(), 16);
  const auto r = *find(*ctx, buf.ptr, buf.bytes);
  const Dim too_big =
      static_cast<Dim>(std::numeric_limits<std::uint32_t>::max()) + 1;
  Commands cmd(*ctx);

  EXPECT_THROW(cmd.attention(r, r, r, r, 0, 0, 1, 1, 2), std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, -1, 1, 1, 2),
               std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, 0, 0, 1, 2), std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, 0, 1, 0, 2), std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, 0, 1, 1, 0), std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, 0, 5, 2, 2), std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, 0, 1, 1, 257),
               std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, too_big, 0, 1, 1, 2),
               std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, too_big, 1, 1, 2),
               std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, 0, too_big, 1, 2),
               std::invalid_argument);
  EXPECT_THROW(cmd.attention(r, r, r, r, 1, 0, 1, too_big, 2),
               std::invalid_argument);
  EXPECT_THROW(
      cmd.attention(r, r, r, r, 2, std::numeric_limits<std::uint32_t>::max(), 1,
                    1, 2),
      std::invalid_argument);
}

}  // namespace
}  // namespace forge::metal
