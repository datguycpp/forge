// F-15: the declared behaviour of the exp-based ops and the reductions
// (ops.hpp) at every position of a vector, so that a vectorized body and its
// tail cannot differ. No tolerances: every expectation is exact or a class.
// Written against the scalar kernels before they were vectorized.

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace forge {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
// Lengths cover several vectors of every width, plus every tail.
constexpr Dim kMaxLength = 70;

// Values in [-3, 3) from the raw bits, the same with every standard library.
std::vector<float> filler(Dim n, std::uint64_t seed) {
  std::mt19937_64 rng{seed};
  std::vector<float> v(static_cast<std::size_t>(n));
  for (float& x : v) {
    x = static_cast<float>(rng() >> 40) * (6.0f / 16777216.0f) - 3.0f;
  }
  return v;
}

Tensor view_of(const std::vector<float>& v) {
  return Tensor::view(v.data(), {static_cast<Dim>(v.size())}, DType::F32);
}

template <class Op>
std::vector<float> unary(Op op, const std::vector<float>& x) {
  std::vector<float> out(x.size(), 7.0f);
  Tensor t = Tensor::view(out.data(), {static_cast<Dim>(out.size())},
                          DType::F32);
  op(view_of(x), t);
  return out;
}

std::vector<float> swiglu(const std::vector<float>& gate,
                          const std::vector<float>& up) {
  std::vector<float> out(gate.size(), 7.0f);
  Tensor t = Tensor::view(out.data(), {static_cast<Dim>(out.size())},
                          DType::F32);
  ops::swiglu(view_of(gate), view_of(up), t);
  return out;
}

bool same_bits(float a, float b) {
  return (std::isnan(a) && std::isnan(b)) ||
         std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

// The element-wise ops give every element the value it would have alone.
TEST(SpecialValues, ElementwiseValuesDoNotDependOnPosition) {
  const float specials[] = {kNan,   kInf,  -kInf,  0.0f,  -0.0f,  1e-45f,
                            -1e-41f, 87.0f, -87.0f, 89.0f, -89.0f, -100.0f,
                            100.0f,  -104.0f, -1000.0f, 3e38f};
  for (Dim n = 1; n <= kMaxLength; ++n) {
    for (const float special : specials) {
      for (Dim p = 0; p < n; ++p) {
        std::vector<float> x = filler(n, 1);
        std::vector<float> up = filler(n, 2);
        x[static_cast<std::size_t>(p)] = special;
        const auto sig = unary(ops::sigmoid, x);
        const auto sil = unary(ops::silu, x);
        const auto swi = swiglu(x, up);
        for (Dim i = 0; i < n; ++i) {
          const auto u = static_cast<std::size_t>(i);
          const std::vector<float> one{x[u]}, one_up{up[u]};
          ASSERT_TRUE(same_bits(sig[u], unary(ops::sigmoid, one)[0]))
              << "sigmoid n=" << n << " i=" << i << " x=" << x[u];
          ASSERT_TRUE(same_bits(sil[u], unary(ops::silu, one)[0]))
              << "silu n=" << n << " i=" << i << " x=" << x[u];
          ASSERT_TRUE(same_bits(swi[u], swiglu(one, one_up)[0]))
              << "swiglu n=" << n << " i=" << i << " x=" << x[u];
        }
      }
    }
  }
}

TEST(SpecialValues, SigmoidDeclaredLimits) {
  const std::vector<float> x{kInf,  -kInf,  kNan,   0.0f,   -0.0f,
                             100.0f, -89.0f, -100.0f, -1000.0f};
  const auto y = unary(ops::sigmoid, x);
  EXPECT_EQ(y[0], 1.0f);
  EXPECT_TRUE(same_bits(y[1], 0.0f));
  EXPECT_TRUE(std::isnan(y[2]));
  EXPECT_EQ(y[3], 0.5f);
  EXPECT_EQ(y[4], 0.5f);
  EXPECT_EQ(y[5], 1.0f);
  // exp(-x) overflows: exactly zero.
  EXPECT_TRUE(same_bits(y[6], 0.0f));
  EXPECT_TRUE(same_bits(y[7], 0.0f));
  EXPECT_TRUE(same_bits(y[8], 0.0f));
}

TEST(SpecialValues, SiluDeclaredLimits) {
  const std::vector<float> x{kInf, -kInf, kNan,    0.0f,
                             -0.0f, -89.0f, -1000.0f, 100.0f};
  const auto y = unary(ops::silu, x);
  EXPECT_EQ(y[0], kInf);
  EXPECT_TRUE(std::isnan(y[1]));
  EXPECT_TRUE(std::isnan(y[2]));
  EXPECT_TRUE(same_bits(y[3], 0.0f));
  EXPECT_TRUE(same_bits(y[4], -0.0f));
  EXPECT_TRUE(same_bits(y[5], -0.0f));
  EXPECT_TRUE(same_bits(y[6], -0.0f));
  EXPECT_EQ(y[7], 100.0f);
}

TEST(SpecialValues, SwigluSignedZerosAndIndeterminates) {
  const std::vector<float> gate{0.0f, 0.0f,  2.0f, -2.0f, kInf,
                                kInf, -kInf, kNan, 1.0f};
  const std::vector<float> up{2.0f, -2.0f, 0.0f, 0.0f, 0.0f,
                              3.0f, 1.0f,  1.0f, kNan};
  const auto y = swiglu(gate, up);
  EXPECT_TRUE(same_bits(y[0], 0.0f));
  EXPECT_TRUE(same_bits(y[1], -0.0f));
  EXPECT_TRUE(same_bits(y[2], 0.0f));
  EXPECT_TRUE(same_bits(y[3], -0.0f));
  EXPECT_TRUE(std::isnan(y[4]));
  EXPECT_EQ(y[5], kInf);
  EXPECT_TRUE(std::isnan(y[6]));
  EXPECT_TRUE(std::isnan(y[7]));
  EXPECT_TRUE(std::isnan(y[8]));
}

std::vector<float> softmax(const std::vector<float>& x) {
  return unary(ops::softmax, x);
}

void expect_all_nan(const std::vector<float>& y, const std::string& what) {
  for (std::size_t i = 0; i < y.size(); ++i) {
    ASSERT_TRUE(std::isnan(y[i])) << what << " i=" << i;
  }
}

// A NaN or +Inf anywhere makes the whole row NaN, and so does a row that is
// masked everywhere.
TEST(SpecialValues, SoftmaxPoisonedRows) {
  for (Dim n = 1; n <= kMaxLength; ++n) {
    for (Dim p = 0; p < n; ++p) {
      for (const float bad : {kNan, kInf}) {
        std::vector<float> x = filler(n, 3);
        x[static_cast<std::size_t>(p)] = bad;
        expect_all_nan(softmax(x), "n=" + std::to_string(n) +
                                       " p=" + std::to_string(p) +
                                       " bad=" + std::to_string(bad));
      }
    }
    expect_all_nan(softmax(std::vector<float>(static_cast<std::size_t>(n),
                                              -kInf)),
                   "fully masked n=" + std::to_string(n));
  }
}

// Masked positions are exactly +0, wherever they are, and do not disturb the
// rest of the row.
TEST(SpecialValues, SoftmaxMaskedPositionsAreExactZero) {
  for (Dim n = 2; n <= kMaxLength; ++n) {
    for (Dim p = 0; p < n; ++p) {
      // One masked position, and everything but one masked.
      for (const bool only : {false, true}) {
        std::vector<float> x = filler(n, 4);
        for (Dim i = 0; i < n; ++i) {
          if (only ? i != p : i == p) x[static_cast<std::size_t>(i)] = -kInf;
        }
        const auto y = softmax(x);
        double sum = 0.0;
        for (Dim i = 0; i < n; ++i) {
          const auto u = static_cast<std::size_t>(i);
          if (x[u] == -kInf) {
            ASSERT_TRUE(same_bits(y[u], 0.0f)) << "n=" << n << " i=" << i;
          } else {
            ASSERT_GT(y[u], 0.0f) << "n=" << n << " i=" << i;
          }
          sum += y[u];
        }
        ASSERT_NEAR(sum, 1.0, 1e-5) << "n=" << n << " p=" << p;
      }
    }
  }
}

TEST(SpecialValues, RmsnormZeroRowsStayExactZero) {
  for (Dim n = 1; n <= kMaxLength; ++n) {
    const std::vector<float> x(static_cast<std::size_t>(n), 0.0f);
    std::vector<float> y(x.size(), 7.0f);
    Tensor out = Tensor::view(y.data(), {n}, DType::F32);
    ops::rmsnorm(view_of(x), out, 1e-6f);
    for (const float v : y) ASSERT_TRUE(same_bits(v, 0.0f)) << "n=" << n;
  }
}

}  // namespace
}  // namespace forge
