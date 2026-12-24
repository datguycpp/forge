// F-15 / ADR 0009 §9: every vecmath kernel this machine can run. The exact
// properties (position independence, equal bits for equal rounding) have no
// tolerance; accuracy is a sample of what forge_exp_accuracy checks over all
// F32 inputs.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "cpu/vecmath_kernels.hpp"

namespace forge {
namespace {

using cpu::VecKernel;

constexpr float kInf = std::numeric_limits<float>::infinity();

// Raw bit patterns of every class: normals of all sizes, subnormals, NaN, Inf.
std::vector<float> any_floats(Dim n, std::uint64_t seed) {
  std::mt19937_64 rng{seed};
  std::vector<float> v(static_cast<std::size_t>(n));
  for (float& x : v) {
    const std::uint64_t r = rng();
    // Half of them in the range where exp is neither 0 nor Inf.
    x = r % 2 == 0
            ? std::bit_cast<float>(static_cast<std::uint32_t>(r >> 32))
            : static_cast<float>(r >> 40) * (200.0f / 16777216.0f) - 105.0f;
  }
  return v;
}

bool same_bits(float a, float b) {
  return (std::isnan(a) && std::isnan(b)) ||
         std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

struct Outputs {
  std::vector<float> exp, sigmoid, silu, swiglu;
};

// Runs every op of `kernel` on [offset, offset + n) of the inputs, with guard
// values around each output.
Outputs run(const VecKernel& kernel, const std::vector<float>& x,
            const std::vector<float>& y, Dim offset, Dim n) {
  constexpr float kGuard = -1234.5f;
  const auto size = static_cast<std::size_t>(n);
  std::vector<float> out(size + 16, kGuard);
  const auto take = [&](auto call) {
    std::fill(out.begin(), out.end(), kGuard);
    call(out.data() + 8);
    for (std::size_t i = 0; i < 8; ++i) {
      EXPECT_EQ(out[i], kGuard) << kernel.name;
      EXPECT_EQ(out[size + 8 + i], kGuard) << kernel.name << " n=" << n;
    }
    return std::vector<float>(out.begin() + 8, out.begin() + 8 + n);
  };
  const float* a = x.data() + offset;
  const float* b = y.data() + offset;
  return {take([&](float* o) { kernel.exp(a, o, n); }),
          take([&](float* o) { kernel.sigmoid(a, o, n); }),
          take([&](float* o) { kernel.silu(a, o, n); }),
          take([&](float* o) { kernel.swiglu(a, b, o, n); })};
}

void expect_same(const std::vector<float>& got, const std::vector<float>& want,
                 const char* op, const char* kernel, Dim n) {
  ASSERT_EQ(got.size(), want.size());
  for (std::size_t i = 0; i < got.size(); ++i) {
    ASSERT_TRUE(same_bits(got[i], want[i]))
        << kernel << " " << op << " n=" << n << " i=" << i << " got " << got[i]
        << " want " << want[i];
  }
}

TEST(VecMath, AValueDoesNotDependOnPositionOrLength) {
  const auto x = any_floats(200, 1);
  const auto y = any_floats(200, 2);
  for (const VecKernel& kernel : cpu::vec_kernels()) {
    std::printf("vecmath kernel %s\n", kernel.name);
    // Each element computed alone.
    Outputs alone;
    for (Dim i = 0; i < 200; ++i) {
      const Outputs one = run(kernel, x, y, i, 1);
      alone.exp.push_back(one.exp[0]);
      alone.sigmoid.push_back(one.sigmoid[0]);
      alone.silu.push_back(one.silu[0]);
      alone.swiglu.push_back(one.swiglu[0]);
    }
    for (Dim n = 0; n <= 70; ++n) {
      for (const Dim offset : {Dim{0}, Dim{1}, Dim{3}, Dim{129}}) {
        const Outputs got = run(kernel, x, y, offset, n);
        const auto part = [&](const std::vector<float>& v) {
          return std::vector<float>(v.begin() + offset, v.begin() + offset + n);
        };
        expect_same(got.exp, part(alone.exp), "exp", kernel.name, n);
        expect_same(got.sigmoid, part(alone.sigmoid), "sigmoid", kernel.name,
                    n);
        expect_same(got.silu, part(alone.silu), "silu", kernel.name, n);
        expect_same(got.swiglu, part(alone.swiglu), "swiglu", kernel.name, n);
      }
    }
  }
}

TEST(VecMath, KernelsWithTheSameRoundingGiveTheSameBits) {
  const Dim n = 100003;
  const auto x = any_floats(n, 3);
  const auto y = any_floats(n, 4);
  for (const VecKernel& a : cpu::vec_kernels()) {
    for (const VecKernel& b : cpu::vec_kernels()) {
      if (&a >= &b || a.rounding != b.rounding) continue;
      const Outputs got = run(b, x, y, 0, n);
      const Outputs want = run(a, x, y, 0, n);
      expect_same(got.exp, want.exp, "exp", b.name, n);
      expect_same(got.sigmoid, want.sigmoid, "sigmoid", b.name, n);
      expect_same(got.silu, want.silu, "silu", b.name, n);
      expect_same(got.swiglu, want.swiglu, "swiglu", b.name, n);
    }
  }
}

// The reductions as ops.hpp states them: 16 lanes, halved four times.
float lane_sum(const std::vector<float>& v) {
  float s[16] = {};
  for (std::size_t i = 0; i < v.size(); ++i) s[i % 16] += v[i];
  for (std::size_t w = 8; w > 0; w /= 2) {
    for (std::size_t j = 0; j < w; ++j) s[j] += s[j + w];
  }
  return s[0];
}

TEST(VecMath, SoftmaxAndRmsnormFollowTheDocumentedOrder) {
  std::mt19937_64 rng{5};
  for (const VecKernel& kernel : cpu::vec_kernels()) {
    for (Dim n = 1; n <= 200; ++n) {
      const auto size = static_cast<std::size_t>(n);
      std::vector<float> x(size);
      for (float& v : x) {
        v = static_cast<float>(rng() >> 40) * (16.0f / 16777216.0f) - 8.0f;
      }
      // exp of this kernel, so only the order is under test.
      const float m = *std::max_element(x.begin(), x.end());
      std::vector<float> shifted(size), e(size), squares(size);
      for (std::size_t i = 0; i < size; ++i) {
        shifted[i] = x[i] - m;
        squares[i] = x[i] * x[i];
      }
      kernel.exp(shifted.data(), e.data(), n);
      const float sum = lane_sum(e);
      for (float& v : e) v /= sum;
      std::vector<float> got(size + 1, -1234.5f);
      kernel.softmax(x.data(), got.data(), n);
      for (std::size_t i = 0; i < size; ++i) {
        ASSERT_TRUE(same_bits(got[i], e[i]))
            << kernel.name << " softmax n=" << n << " i=" << i;
      }
      // Built with -ffp-contract=off (CMakeLists.txt): separate statements
      // alone do not stop GCC from fusing this multiply with the + eps.
      const float mean = lane_sum(squares) * (1.0f / static_cast<float>(n));
      const float denom = std::sqrt(mean + 1e-5f);
      kernel.rmsnorm(x.data(), got.data(), n, 1e-5f);
      for (std::size_t i = 0; i < size; ++i) {
        ASSERT_TRUE(same_bits(got[i], x[i] / denom))
            << kernel.name << " rmsnorm n=" << n << " i=" << i;
      }
      EXPECT_EQ(got[size], -1234.5f) << kernel.name << " n=" << n;
    }
  }
}

// Distance from the F64 value, in units of the F32 spacing there.
double ulp_error(float got, double want) {
  const float rounded = static_cast<float>(want);
  if (std::isinf(rounded)) return got == rounded ? 0.0 : 1e9;
  // A NaN would compare as no error at all.
  if (!std::isfinite(got)) return 1e9;
  int exponent = 0;
  std::frexp(want, &exponent);
  const double spacing = std::ldexp(1.0, std::max(exponent - 24, -149));
  return std::abs(static_cast<double>(got) - want) / spacing;
}

TEST(VecMath, ExpIsAccurateOnASample) {
  std::vector<float> x;
  for (std::uint64_t bits = 0; bits <= 0xFFFFFFFFu; bits += 4099) {
    const float v = std::bit_cast<float>(static_cast<std::uint32_t>(bits));
    if (std::isfinite(v)) x.push_back(v);
  }
  // Around zero, the overflow boundary and the underflow boundary.
  for (const float c : {0.0f, 88.72283f, -87.33655f, -103.27893f}) {
    float up = c, down = c;
    for (int i = 0; i < 64; ++i) {
      x.push_back(up = std::nextafter(up, kInf));
      x.push_back(down = std::nextafter(down, -kInf));
    }
  }
  std::vector<float> y(x.size());
  for (const VecKernel& kernel : cpu::vec_kernels()) {
    kernel.exp(x.data(), y.data(), static_cast<Dim>(x.size()));
    double worst = 0.0;
    float at = 0.0f;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double e = ulp_error(y[i], std::exp(static_cast<double>(x[i])));
      if (e > worst) {
        worst = e;
        at = x[i];
      }
    }
    // The worst over all inputs (ADR 0009 §9), rounded up.
    EXPECT_LE(worst,
              kernel.rounding == ops::MatmulRounding::Fused ? 1.01 : 0.98)
        << kernel.name << " at " << at;
  }
}

// `count` values spread evenly at random over [low, high).
std::vector<float> spread(Dim count, float low, float high,
                          std::uint64_t seed) {
  std::mt19937_64 rng{seed};
  std::vector<float> v(static_cast<std::size_t>(count));
  for (float& x : v) {
    x = low + static_cast<float>(rng() >> 40) * ((high - low) / 16777216.0f);
  }
  return v;
}

// The element-wise ops against F64, not against another part of this code.
TEST(VecMath, ElementwiseOpsMatchAnF64Reference) {
  constexpr Dim kN = 100000;
  const auto x = spread(kN, -105.0f, 105.0f, 6);
  // Gates for which silu is a normal number, so the product keeps its ulps.
  const auto gate = spread(kN, -80.0f, 80.0f, 7);
  const auto up = spread(kN, -3.0f, 3.0f, 8);
  std::vector<float> sigmoid(x.size()), silu(x.size()), swiglu(x.size());
  for (const VecKernel& kernel : cpu::vec_kernels()) {
    kernel.sigmoid(x.data(), sigmoid.data(), kN);
    kernel.silu(x.data(), silu.data(), kN);
    kernel.swiglu(gate.data(), up.data(), swiglu.data(), kN);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double v = x[i];
      const double inverse = std::exp(-v);
      // Once exp(-x) overflows F32, the declared result is a signed zero.
      const bool overflows = std::isinf(static_cast<float>(inverse));
      const double s = overflows ? 0.0 : 1.0 / (1.0 + inverse);
      const double l = overflows ? -0.0 : v / (1.0 + inverse);
      const double g = gate[i];
      const double w = g / (1.0 + std::exp(-g)) * static_cast<double>(up[i]);
      // The worst over all inputs (ADR 0009 §9), rounded up; swiglu adds one
      // more rounding to silu's error, measured in a finer binade at worst.
      ASSERT_LE(ulp_error(sigmoid[i], s), 2.49)
          << kernel.name << " sigmoid x=" << x[i] << " got " << sigmoid[i];
      ASSERT_LE(ulp_error(silu[i], l), 2.45)
          << kernel.name << " silu x=" << x[i] << " got " << silu[i];
      ASSERT_LE(ulp_error(swiglu[i], w), 5.5)
          << kernel.name << " swiglu gate=" << gate[i] << " up=" << up[i]
          << " got " << swiglu[i];
    }
  }
}

TEST(VecMath, SoftmaxAndRmsnormMatchAnF64Reference) {
  for (const VecKernel& kernel : cpu::vec_kernels()) {
    for (const float range : {6.0f, 60.0f, 80.0f}) {
      for (Dim n = 1; n <= 200; ++n) {
        const auto x = spread(n, -range, 0.0f, 9 + static_cast<unsigned>(n));
        double m = x[0], sum = 0.0, squares = 0.0;
        for (const float v : x) m = std::max(m, static_cast<double>(v));
        for (const float v : x) {
          sum += std::exp(static_cast<double>(v) - m);
          squares += static_cast<double>(v) * static_cast<double>(v);
        }
        const double denom = std::sqrt(squares / static_cast<double>(n) + 1e-5);
        std::vector<float> p(x.size()), r(x.size());
        kernel.softmax(x.data(), p.data(), n);
        kernel.rmsnorm(x.data(), r.data(), n, 1e-5f);
        for (std::size_t i = 0; i < x.size(); ++i) {
          const double shift = static_cast<double>(x[i]) - m;
          const double want = std::exp(shift) / sum;
          // x - max is rounded in F32: up to |x - max| * 2^-24 of the result.
          const double limit =
              want * (1e-6 + std::abs(shift) * 0x1p-24) + 0x1p-148;
          ASSERT_LE(std::abs(static_cast<double>(p[i]) - want), limit)
              << kernel.name << " softmax n=" << n << " i=" << i << " got "
              << p[i] << " want " << want;
          const double normed = static_cast<double>(x[i]) / denom;
          ASSERT_LE(std::abs(static_cast<double>(r[i]) - normed),
                    std::abs(normed) * 1e-6)
              << kernel.name << " rmsnorm n=" << n << " i=" << i;
        }
      }
    }
  }
}

TEST(VecMath, ExpLimits) {
  const float x[] = {
      0.0f,    -0.0f,    -kInf, kInf,   std::numeric_limits<float>::quiet_NaN(),
      -104.0f, -1000.0f, 89.0f, 1000.0f};
  float y[std::size(x)];
  for (const VecKernel& kernel : cpu::vec_kernels()) {
    kernel.exp(x, y, static_cast<Dim>(std::size(x)));
    EXPECT_EQ(y[0], 1.0f) << kernel.name;
    EXPECT_EQ(y[1], 1.0f) << kernel.name;
    EXPECT_TRUE(same_bits(y[2], 0.0f)) << kernel.name;
    EXPECT_EQ(y[3], kInf) << kernel.name;
    EXPECT_TRUE(std::isnan(y[4])) << kernel.name;
    EXPECT_TRUE(same_bits(y[5], 0.0f)) << kernel.name;
    EXPECT_TRUE(same_bits(y[6], 0.0f)) << kernel.name;
    EXPECT_EQ(y[7], kInf) << kernel.name;
    EXPECT_EQ(y[8], kInf) << kernel.name;
  }
}

}  // namespace
}  // namespace forge
