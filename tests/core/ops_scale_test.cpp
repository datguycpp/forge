// F-11: ops::scale structural + ADR 0002 §6 out-contract tests (ADR 0006
// §1.2). Tolerance-free: every asserted value is exact in F32 (small
// integers and halves, defined IEEE non-finite limits). The numerical row
// is the elementwise row (scale joins it, additive op-list edit).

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

TEST(ScaleOps, ExactHalves) {
  Tensor x = make_f32({4}, {2.0f, -4.0f, 0.5f, 0.0f});
  Tensor out = Tensor::empty({4}, DType::F32);
  ops::scale(x, 0.5f, out);
  EXPECT_EQ(read_back(out), std::vector<float>({1.0f, -2.0f, 0.25f, 0.0f}));
}

TEST(ScaleOps, IdentityAndNegationAndZero) {
  Tensor x = make_f32({3}, {1.5f, -2.25f, 3.0f});
  Tensor out = Tensor::empty({3}, DType::F32);
  ops::scale(x, 1.0f, out);
  EXPECT_EQ(read_back(out), std::vector<float>({1.5f, -2.25f, 3.0f}));
  ops::scale(x, -1.0f, out);
  EXPECT_EQ(read_back(out), std::vector<float>({-1.5f, 2.25f, -3.0f}));
  ops::scale(x, 0.0f, out);
  EXPECT_EQ(read_back(out), std::vector<float>({0.0f, -0.0f, 0.0f}));
}

TEST(ScaleOps, NonFinitePropagatesPerIeee) {
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  Tensor x = make_f32({4}, {inf, -inf, nan, 1.0f});
  Tensor out = Tensor::empty({4}, DType::F32);
  ops::scale(x, 2.0f, out);
  const auto got = read_back(out);
  EXPECT_EQ(got[0], inf);
  EXPECT_EQ(got[1], -inf);
  EXPECT_TRUE(std::isnan(got[2]));
  EXPECT_EQ(got[3], 2.0f);
  // 0 * Inf = NaN (IEEE indeterminate).
  ops::scale(x, 0.0f, out);
  EXPECT_TRUE(std::isnan(read_back(out)[0]));
}

TEST(ScaleOps, ScalarRankZeroTensor) {
  Tensor x = Tensor::empty({}, DType::F32);
  static_cast<float*>(x.data())[0] = 3.5f;
  Tensor out = Tensor::empty({}, DType::F32);
  ops::scale(x, 2.0f, out);
  EXPECT_EQ(static_cast<const float*>(out.data())[0], 7.0f);
}

// --- out-contract class (ADR 0002 §6) ----------------------------------------

TEST(ScaleOps, WrongOutShapeThrows) {
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({3, 2}, DType::F32);  // same numel, wrong shape
  EXPECT_THROW(ops::scale(x, 0.5f, out), std::invalid_argument);
}

TEST(ScaleOps, NonContiguousInputThrows) {
  float buf[6] = {1, 2, 3, 4, 5, 6};
  Tensor x = Tensor::view(buf, {2, 3}, DType::F32, {1, 2});  // column-major
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  EXPECT_THROW(ops::scale(x, 0.5f, out), std::invalid_argument);
}

TEST(ScaleOps, NonContiguousOutThrows) {
  float buf[8] = {};
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::view(buf, {2, 3}, DType::F32, {4, 1});
  EXPECT_THROW(ops::scale(x, 0.5f, out), std::invalid_argument);
}

TEST(ScaleOps, AliasedOutThrows) {
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  EXPECT_THROW(ops::scale(x, 0.5f, x), std::invalid_argument);  // out == x
}

TEST(ScaleOps, ReadOnlyOutThrows) {
  static const float ro[6] = {};
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::view(ro, {2, 3}, DType::F32);
  EXPECT_THROW(ops::scale(x, 0.5f, out), std::invalid_argument);
}

TEST(ScaleOps, ThrowLeavesOutUnchanged) {
  const float sentinel = 123.456f;
  Tensor x = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({3, 2}, DType::F32);  // wrong shape → throws
  auto* p = static_cast<float*>(out.data());
  for (Dim i = 0; i < out.numel(); ++i) {
    p[i] = sentinel;
  }
  EXPECT_THROW(ops::scale(x, 0.5f, out), std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(p[i], sentinel);  // ADR 0002 §5: out untouched by a throw
  }
}

TEST(ScaleOps, ZeroElementTensorsSucceedWithoutWrites) {
  Tensor x = Tensor::empty({2, 0, 3}, DType::F32);
  Tensor out = Tensor::empty({2, 0, 3}, DType::F32);
  EXPECT_EQ(out.data(), nullptr);
  ops::scale(x, 0.5f, out);  // shape-validated, no dereference of null
  EXPECT_EQ(out.data(), nullptr);
}

}  // namespace
}  // namespace forge
