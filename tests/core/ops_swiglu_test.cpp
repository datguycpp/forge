// F-12: ops::swiglu structural + ADR 0002 §6 out-contract tests. Tolerance-
// free: exact witnesses and the bit-identical silu-then-multiply order; the
// numerical row is the swiglu row in fixtures.hpp.

#include <gtest/gtest.h>

#include <cmath>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

namespace forge {
namespace {

Tensor make_f32(std::vector<Dim> sizes, const std::vector<float>& vals) {
  Tensor t = Tensor::empty(std::move(sizes), DType::F32);
  EXPECT_EQ(t.numel(), static_cast<Dim>(vals.size()));
  auto* p = static_cast<float*>(t.data());
  for (std::size_t i = 0; i < vals.size(); ++i) {
    p[i] = vals[i];
  }
  return t;
}

std::vector<float> read_back(const Tensor& t) {
  const auto* p = static_cast<const float*>(t.data());
  return std::vector<float>(p, p + t.numel());
}

TEST(SwigluOps, ExactZeroWitnesses) {
  // gate=0 -> sign-of-up (+0, -0); up=0 -> sign-of-silu(gate) (+0, -0).
  Tensor gate = make_f32({4}, {0.0f, 0.0f, 2.0f, -2.0f});
  Tensor up = make_f32({4}, {0.0f, -0.0f, 0.0f, 0.0f});
  Tensor out = Tensor::empty({4}, DType::F32);
  ops::swiglu(gate, up, out);
  const auto got = read_back(out);
  EXPECT_EQ(got[0], 0.0f);
  EXPECT_FALSE(std::signbit(got[0]));  // 0 * +0 = +0
  EXPECT_TRUE(std::signbit(got[1]));   // 0 * -0 = -0
  EXPECT_FALSE(std::signbit(got[2]));  // silu(2) > 0, * +0 = +0
  EXPECT_TRUE(std::signbit(got[3]));   // silu(-2) < 0, * +0 = -0
}

TEST(SwigluOps, IsSiluThenMultiplyBitExactly) {
  Tensor gate = make_f32({3}, {0.5f, -1.0f, 2.0f});
  Tensor up = make_f32({3}, {1.5f, -2.0f, 0.25f});
  Tensor silu_out = Tensor::empty({3}, DType::F32);
  Tensor out = Tensor::empty({3}, DType::F32);
  ops::silu(gate, silu_out);
  ops::swiglu(gate, up, out);
  const auto s = read_back(silu_out);
  const auto u = read_back(up);
  const auto g = read_back(out);
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_EQ(g[i], s[i] * u[i]);  // mirror order: silu first, then multiply
  }
}

TEST(SwigluOps, NonFiniteEnumeration) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Tensor gate = make_f32({6}, {inf, inf, inf, -inf, nan, 1.0f});
  Tensor up = make_f32({6}, {2.0f, -2.0f, 0.0f, 1.0f, 1.0f, 2.0f});
  Tensor out = Tensor::empty({6}, DType::F32);
  ops::swiglu(gate, up, out);
  const auto g = read_back(out);
  EXPECT_EQ(g[0], inf);           // +Inf gate, up > 0 -> +Inf
  EXPECT_EQ(g[1], -inf);          // +Inf gate, up < 0 -> -Inf
  EXPECT_TRUE(std::isnan(g[2]));  // +Inf * 0 -> NaN (the indeterminate)
  EXPECT_TRUE(std::isnan(g[3]));  // silu(-Inf) = NaN
  EXPECT_TRUE(std::isnan(g[4]));  // NaN gate -> NaN
  EXPECT_GT(g[5], 1.3f);          // swiglu(1, 2) = silu(1) * 2 ~ 1.462
  EXPECT_LT(g[5], 1.6f);
}

TEST(SwigluOps, InputsMayAliasEachOther) {
  Tensor a = make_f32({2}, {1.0f, -1.0f});
  Tensor out = Tensor::empty({2}, DType::F32);
  ops::swiglu(a, a, out);  // gate == up is legal; only out overlap is banned
  const auto got = read_back(out);
  EXPECT_GT(got[0], 0.0f);
  EXPECT_GT(got[1], 0.0f);  // silu(-1) < 0, up -1 -> positive
}

// --- out-contract class (ADR 0002 §6) ----------------------------------------

TEST(SwigluOps, MismatchedInputShapesThrow) {
  Tensor gate = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor up = make_f32({3, 2}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  EXPECT_THROW(ops::swiglu(gate, up, out), std::invalid_argument);
}

TEST(SwigluOps, WrongOutShapeThrows) {
  Tensor gate = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor up = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({3, 2}, DType::F32);  // same numel, wrong shape
  EXPECT_THROW(ops::swiglu(gate, up, out), std::invalid_argument);
}

TEST(SwigluOps, NonContiguousInputThrows) {
  float buf[6] = {1, 2, 3, 4, 5, 6};
  Tensor gate = Tensor::view(buf, {2, 3}, DType::F32, {1, 2});  // column-major
  Tensor up = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  EXPECT_THROW(ops::swiglu(gate, up, out), std::invalid_argument);
}

TEST(SwigluOps, NonContiguousOutThrows) {
  float buf[8] = {};
  Tensor gate = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor up = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::view(buf, {2, 3}, DType::F32, {4, 1});
  EXPECT_THROW(ops::swiglu(gate, up, out), std::invalid_argument);
}

TEST(SwigluOps, AliasedOutThrows) {
  Tensor gate = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor up = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  EXPECT_THROW(ops::swiglu(gate, up, gate), std::invalid_argument);
  EXPECT_THROW(ops::swiglu(gate, up, up), std::invalid_argument);
}

TEST(SwigluOps, ReadOnlyOutThrows) {
  static const float ro[6] = {};
  Tensor gate = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor up = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::view(ro, {2, 3}, DType::F32);
  EXPECT_THROW(ops::swiglu(gate, up, out), std::invalid_argument);
}

TEST(SwigluOps, ThrowLeavesOutUnchanged) {
  const float sentinel = 123.456f;
  Tensor gate = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor up = make_f32({3, 2}, std::vector<float>(6, 1.0f));  // wrong shape
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  auto* p = static_cast<float*>(out.data());
  for (Dim i = 0; i < out.numel(); ++i) p[i] = sentinel;
  EXPECT_THROW(ops::swiglu(gate, up, out), std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(p[i], sentinel);  // ADR 0002 §5: out untouched by a throw
  }
}

TEST(SwigluOps, ZeroElementTensorsSucceedWithoutWrites) {
  Tensor gate = Tensor::empty({2, 0, 3}, DType::F32);
  Tensor up = Tensor::empty({2, 0, 3}, DType::F32);
  Tensor out = Tensor::empty({2, 0, 3}, DType::F32);
  EXPECT_EQ(out.data(), nullptr);
  ops::swiglu(gate, up, out);  // shape-validated, no null dereference
  EXPECT_EQ(out.data(), nullptr);
}

}  // namespace
}  // namespace forge
