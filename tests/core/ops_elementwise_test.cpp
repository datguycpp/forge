#include <gtest/gtest.h>

#include <cmath>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

// F-4 structural + ADR 0002 §6 out-contract tests. Deliberately
// tolerance-free: every value asserted here is exact in F32 (small integers
// and halves, defined IEEE non-finite limits). The numerical-tolerance layer
// lands with fixtures.hpp per ADR 0003 — held, not skipped (walter's split).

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

// --- exact-value sanity -----------------------------------------------------

TEST(ElementwiseOps, AddExactValues) {
  Tensor a = make_f32({2, 3}, {1.0f, 2.5f, -3.0f, 0.0f, 100.0f, -0.5f});
  Tensor b = make_f32({2, 3}, {-2.0f, 0.5f, 3.25f, 0.0f, -1.0f, 0.5f});
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  ops::add(a, b, out);
  EXPECT_EQ(read_back(out),
            std::vector<float>({-1.0f, 3.0f, 0.25f, 0.0f, 99.0f, 0.0f}));
}

TEST(ElementwiseOps, MulExactValues) {
  Tensor a = make_f32({4}, {1.5f, -2.0f, 0.25f, 4.0f});
  Tensor b = make_f32({4}, {2.0f, 3.0f, -4.0f, 0.0f});
  Tensor out = Tensor::empty({4}, DType::F32);
  ops::mul(a, b, out);
  EXPECT_EQ(read_back(out), std::vector<float>({3.0f, -6.0f, -1.0f, 0.0f}));
}

TEST(ElementwiseOps, SigmoidAtZeroIsExactHalf) {
  Tensor x = make_f32({3}, {0.0f, std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()});
  Tensor out = Tensor::empty({3}, DType::F32);
  ops::sigmoid(x, out);
  // Defined IEEE limits, documented in ops.hpp: sigmoid(0) = 0.5 exactly,
  // saturation at ±Inf without a special case.
  EXPECT_EQ(read_back(out), std::vector<float>({0.5f, 1.0f, 0.0f}));
}

TEST(ElementwiseOps, SiluAtZeroIsExactZeroAndSaturates) {
  const float inf = std::numeric_limits<float>::infinity();
  Tensor x = make_f32({4}, {0.0f, inf, -inf, 1.0f});
  Tensor out = Tensor::empty({4}, DType::F32);
  ops::silu(x, out);
  const auto got = read_back(out);
  EXPECT_EQ(got[0], 0.0f);          // silu(0) = 0 exactly
  EXPECT_EQ(got[1], inf);           // x / (1 + 0)
  EXPECT_TRUE(std::isnan(got[2]));  // -Inf/(1+Inf) = NaN, documented in ops.hpp
  EXPECT_GT(got[3], 0.5f);          // silu(1) ≈ 0.731, sign sanity only
  EXPECT_LT(got[3], 0.75f);
}

TEST(ElementwiseOps, ScalarRankZeroTensors) {
  Tensor a = Tensor::empty({}, DType::F32);
  Tensor b = Tensor::empty({}, DType::F32);
  static_cast<float*>(a.data())[0] = 3.5f;
  static_cast<float*>(b.data())[0] = 2.0f;
  Tensor out = Tensor::empty({}, DType::F32);
  ops::add(a, b, out);
  EXPECT_EQ(static_cast<const float*>(out.data())[0], 5.5f);
}

// --- out-contract class (ADR 0002 §6) ----------------------------------------

TEST(ElementwiseOps, MismatchedInputShapesThrow) {
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({3, 2}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  EXPECT_THROW(ops::add(a, b, out), std::invalid_argument);
}

TEST(ElementwiseOps, WrongOutShapeThrows) {
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({3, 2}, DType::F32);  // same numel, wrong shape
  EXPECT_THROW(ops::add(a, b, out), std::invalid_argument);
}

// Out dtype mismatch is unconstructible while DType has a single value
// (F32); the require_writable_f32_out check is exercised by every throwing
// test's prelude and becomes testable when the second dtype arrives.

TEST(ElementwiseOps, NonContiguousInputThrows) {
  float buf[6] = {1, 2, 3, 4, 5, 6};
  // Column-major {2,3} view over a 6-element buffer: non-contiguous.
  Tensor a = Tensor::view(buf, {2, 3}, DType::F32, {1, 2});
  Tensor b = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  EXPECT_THROW(ops::add(a, b, out), std::invalid_argument);
  EXPECT_THROW(ops::sigmoid(a, out), std::invalid_argument);
}

TEST(ElementwiseOps, NonContiguousOutThrows) {
  float buf[8] = {};
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::view(buf, {2, 3}, DType::F32, {4, 1});  // strided out
  EXPECT_THROW(ops::add(a, b, out), std::invalid_argument);
}

TEST(ElementwiseOps, AliasedOutThrows) {
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  EXPECT_THROW(ops::add(a, b, a), std::invalid_argument);  // out == a
  EXPECT_THROW(ops::add(a, b, b), std::invalid_argument);  // out == b
  EXPECT_THROW(ops::sigmoid(a, a), std::invalid_argument);
  EXPECT_THROW(ops::silu(b, b), std::invalid_argument);
}

TEST(ElementwiseOps, InputsMayAliasEachOther) {
  Tensor a = make_f32({2}, {1.0f, 2.0f});
  Tensor out = Tensor::empty({2}, DType::F32);
  ops::add(a, a, out);  // a+a is fine; only out-vs-input overlap is banned
  EXPECT_EQ(read_back(out), std::vector<float>({2.0f, 4.0f}));
}

TEST(ElementwiseOps, ReadOnlyOutThrows) {
  static const float ro[6] = {};
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::view(ro, {2, 3}, DType::F32);
  EXPECT_THROW(ops::add(a, b, out), std::invalid_argument);
}

TEST(ElementwiseOps, ThrowLeavesOutUnchanged) {
  const float sentinel = 123.456f;
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({3, 2}, std::vector<float>(6, 1.0f));  // wrong shape
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  auto* p = static_cast<float*>(out.data());
  for (Dim i = 0; i < out.numel(); ++i) {
    p[i] = sentinel;
  }
  EXPECT_THROW(ops::add(a, b, out), std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(p[i], sentinel);  // ADR 0002 §5: out untouched by a throw
  }
}

TEST(ElementwiseOps, ZeroElementTensorsSucceedWithoutWrites) {
  Tensor a = Tensor::empty({2, 0, 3}, DType::F32);
  Tensor b = Tensor::empty({2, 0, 3}, DType::F32);
  Tensor out = Tensor::empty({2, 0, 3}, DType::F32);
  EXPECT_EQ(out.data(), nullptr);
  ops::add(a, b, out);   // no dereference of a null buffer
  ops::sigmoid(a, out);  // still shape-validated, still succeeds
  EXPECT_EQ(out.data(), nullptr);
}

}  // namespace
}  // namespace forge
