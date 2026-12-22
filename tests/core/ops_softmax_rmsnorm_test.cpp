#include <gtest/gtest.h>

#include <cmath>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <stdexcept>
#include <vector>

// F-6 structural + ADR 0002 §6 out-contract tests, tolerance-free: every
// value asserted here is exact in F32 under the documented kernel op order
// (max-shift softmax, acc*inv_depth rmsnorm). Numerical-tolerance layer waits
// for fixtures.hpp per ADR 0003.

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

// --- exact-value sanity ------------------------------------------------------

TEST(SoftmaxOps, EqualPairIsExactHalf) {
  // exp(a - a) = 1 exactly for any finite a; 1/(1+1) = 0.5 exactly.
  for (const float a : {0.0f, 2.5f, -7.0f}) {
    Tensor x = make_f32({2}, {a, a});
    Tensor out = Tensor::empty({2}, DType::F32);
    ops::softmax(x, out);
    EXPECT_EQ(read_back(out), std::vector<float>({0.5f, 0.5f}));
  }
}

TEST(SoftmaxOps, ThreeEqualIsExactThird) {
  // 1/3 via IEEE-exact division: deterministic bitwise, not tolerance.
  Tensor x = make_f32({3}, {1.0f, 1.0f, 1.0f});
  Tensor out = Tensor::empty({3}, DType::F32);
  ops::softmax(x, out);
  const float third = 1.0f / 3.0f;
  EXPECT_EQ(read_back(out), std::vector<float>({third, third, third}));
}

TEST(SoftmaxOps, RankZeroScalarIsExactlyOne) {
  Tensor x = Tensor::empty({}, DType::F32);
  static_cast<float*>(x.data())[0] = 7.0f;
  Tensor out = Tensor::empty({}, DType::F32);
  ops::softmax(x, out);
  EXPECT_EQ(static_cast<const float*>(out.data())[0], 1.0f);
}

TEST(SoftmaxOps, TwoDimRowsAreIndependentExactly) {
  // Self-consistency: softmax of a 2x3 must equal softmax of each 1x3 slice
  // bitwise (proves no cross-row contamination and the exact row offsets).
  Tensor x = make_f32({2, 3}, {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 4.0f});
  Tensor out2d = Tensor::empty({2, 3}, DType::F32);
  ops::softmax(x, out2d);
  // Exact per-row re-check: run softmax on each row tensor in isolation.
  const auto* xp = static_cast<const float*>(x.data());
  for (Dim r = 0; r < 2; ++r) {
    Tensor row = make_f32({3}, {xp[r * 3 + 0], xp[r * 3 + 1], xp[r * 3 + 2]});
    Tensor out1d = Tensor::empty({3}, DType::F32);
    ops::softmax(row, out1d);
    const auto* got2d = static_cast<const float*>(out2d.data()) + r * 3;
    const auto got1d = read_back(out1d);
    EXPECT_EQ(got1d[0], got2d[0]);
    EXPECT_EQ(got1d[1], got2d[1]);
    EXPECT_EQ(got1d[2], got2d[2]);
  }
}

TEST(RmsnormOps, AllZeroInputIsExactZero) {
  // ADR 0003 §7 all-zero-reference case: 0/sqrt(0 + eps) = 0 in F32 and F64
  // alike — exact-zero criterion applies, no tolerance budget needed.
  Tensor x = make_f32({2, 4}, std::vector<float>(8, 0.0f));
  Tensor out = Tensor::empty({2, 4}, DType::F32);
  ops::rmsnorm(x, out, 1e-6f);
  EXPECT_EQ(read_back(out), std::vector<float>(8, 0.0f));
}

TEST(RmsnormOps, InvalidEpsThrows) {
  Tensor x = make_f32({2}, {1.0f, 2.0f});
  Tensor out = Tensor::empty({2}, DType::F32);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(ops::rmsnorm(x, out, 0.0f), std::invalid_argument);
  EXPECT_THROW(ops::rmsnorm(x, out, -1.0f), std::invalid_argument);
  EXPECT_THROW(ops::rmsnorm(x, out, nan), std::invalid_argument);
  EXPECT_THROW(ops::rmsnorm(x, out, std::numeric_limits<float>::infinity()),
               std::invalid_argument);
  // A throwing call leaves out untouched — checked against an explicit
  // sentinel, since Tensor::empty does not zero-initialize.
  auto* q = static_cast<float*>(out.data());
  q[0] = 11.5f;
  q[1] = -3.25f;
  EXPECT_THROW(ops::rmsnorm(x, out, 0.0f), std::invalid_argument);
  EXPECT_EQ(q[0], 11.5f);
  EXPECT_EQ(q[1], -3.25f);
}

// --- out-contract class (ADR 0002 §6) ----------------------------------------

TEST(ReduceOps, WrongOutShapeThrows) {
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({3, 2}, DType::F32);
  EXPECT_THROW(ops::softmax(x, out), std::invalid_argument);
  EXPECT_THROW(ops::rmsnorm(x, out, 1e-6f), std::invalid_argument);
}

TEST(ReduceOps, NonContiguousInputThrows) {
  float buf[6] = {1, 2, 3, 4, 5, 6};
  Tensor x = Tensor::view(buf, {2, 3}, DType::F32, {1, 2});  // column-major
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  EXPECT_THROW(ops::softmax(x, out), std::invalid_argument);
  EXPECT_THROW(ops::rmsnorm(x, out, 1e-6f), std::invalid_argument);
}

TEST(ReduceOps, NonContiguousOutThrows) {
  float buf[8] = {};
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::view(buf, {2, 3}, DType::F32, {4, 1});
  EXPECT_THROW(ops::softmax(x, out), std::invalid_argument);
}

TEST(ReduceOps, AliasedOutThrows) {
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  EXPECT_THROW(ops::softmax(x, x), std::invalid_argument);
  EXPECT_THROW(ops::rmsnorm(x, x, 1e-6f), std::invalid_argument);
}

TEST(ReduceOps, ReadOnlyOutThrows) {
  static const float ro[6] = {};
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::view(ro, {2, 3}, DType::F32);
  EXPECT_THROW(ops::softmax(x, out), std::invalid_argument);
}

TEST(ReduceOps, ThrowLeavesOutUnchanged) {
  const float sentinel = -42.5f;
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({3, 2}, DType::F32);  // wrong shape on purpose
  auto* p = static_cast<float*>(out.data());
  for (Dim i = 0; i < out.numel(); ++i) {
    p[i] = sentinel;
  }
  EXPECT_THROW(ops::softmax(x, out), std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(p[i], sentinel);
  }
}

TEST(ReduceOps, ZeroElementTensorsSucceedWithoutWrites) {
  Tensor x = Tensor::empty({2, 0, 3}, DType::F32);
  Tensor out = Tensor::empty({2, 0, 3}, DType::F32);
  EXPECT_EQ(out.data(), nullptr);
  ops::softmax(x, out);  // depth 3, outer 0: no rows, no dereference
  ops::rmsnorm(x, out, 1e-6f);
  Tensor x2 = Tensor::empty({0}, DType::F32);  // depth 0: early return
  Tensor out2 = Tensor::empty({0}, DType::F32);
  ops::softmax(x2, out2);  // still shape-validated; null buffer never touched
  EXPECT_EQ(out2.data(), nullptr);
  EXPECT_EQ(out.data(), nullptr);
}

TEST(ReduceOps, DepthOneRowsReduceToExactlyOne) {
  // Last-dim reduction over {2,0,3} has depth 3 and zero rows; over {0,3}
  // depth 3 with zero rows too. Sanity: a {2,1} input reduces depth 1.
  Tensor x = make_f32({2, 1}, {5.0f, -3.0f});
  Tensor out = Tensor::empty({2, 1}, DType::F32);
  ops::softmax(x, out);
  EXPECT_EQ(read_back(out), std::vector<float>({1.0f, 1.0f}));
}

}  // namespace
}  // namespace forge
