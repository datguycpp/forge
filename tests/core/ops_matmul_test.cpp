#include <gtest/gtest.h>

#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <stdexcept>
#include <vector>

// F-5 structural + ADR 0002 §6 out-contract tests. Deliberately tolerance-free:
// every value asserted here is exact in F32 (small integers, exact zeros, an
// identity matrix). The numerical-tolerance layer lands with fixtures.hpp per
// ADR 0003 — held, not skipped (walter's split).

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

TEST(Matmul, ExactValues) {
  Tensor a = make_f32({2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor b = make_f32({3, 2}, {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f});
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  ops::matmul(a, b, out);
  EXPECT_EQ(read_back(out), std::vector<float>({58.0f, 64.0f, 139.0f, 154.0f}));
}

TEST(Matmul, RowTimesColumnIsDotProduct) {
  Tensor a = make_f32({1, 3}, {1.0f, 2.0f, 3.0f});
  Tensor b = make_f32({3, 1}, {4.0f, 5.0f, 6.0f});
  Tensor out = Tensor::empty({1, 1}, DType::F32);
  ops::matmul(a, b, out);
  EXPECT_EQ(read_back(out), std::vector<float>({32.0f}));
}

TEST(Matmul, IdentityIsExact) {
  Tensor a = make_f32({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  Tensor b = make_f32({2, 3}, {1.5f, -2.0f, 0.25f, 4.0f, 100.0f, -0.5f});
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  ops::matmul(a, b, out);
  // 1*x + 0*y is exact in F32 for finite x/y.
  EXPECT_EQ(read_back(out), read_back(b));
}

TEST(Matmul, ZeroMatrixTimesAnythingIsZero) {
  Tensor a = make_f32({2, 2}, std::vector<float>(4, 0.0f));
  Tensor b = make_f32({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  ops::matmul(a, b, out);
  EXPECT_EQ(read_back(out), std::vector<float>(4, 0.0f));
}

TEST(Matmul, ZeroInnerDimensionYieldsZeros) {
  // K = 0: the empty sum over k is 0 for every element of out.
  Tensor a = Tensor::empty({2, 0}, DType::F32);
  Tensor b = Tensor::empty({0, 3}, DType::F32);
  Tensor out = Tensor::empty({2, 3}, DType::F32);
  ops::matmul(a, b, out);
  EXPECT_EQ(read_back(out), std::vector<float>(6, 0.0f));
}

TEST(Matmul, EmptyOutIsNeverDereferenced) {
  Tensor a = Tensor::empty({0, 3}, DType::F32);
  Tensor b = make_f32({3, 2}, std::vector<float>(6, 1.0f));
  Tensor out = Tensor::empty({0, 2}, DType::F32);
  EXPECT_EQ(out.data(), nullptr);
  ops::matmul(a, b, out);  // shape-valid empty out: succeeds, writes nothing
  EXPECT_EQ(out.data(), nullptr);

  Tensor a2 = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b2 = Tensor::empty({3, 0}, DType::F32);
  Tensor out2 = Tensor::empty({2, 0}, DType::F32);
  ops::matmul(a2, b2, out2);
  EXPECT_EQ(out2.data(), nullptr);
}

// --- out-contract class (ADR 0002 §6) ----------------------------------------

TEST(Matmul, RejectsNonTwoDimensionalOperands) {
  Tensor vec = make_f32({3}, {1.0f, 2.0f, 3.0f});
  Tensor mat = make_f32({3, 1}, {1.0f, 2.0f, 3.0f});
  Tensor cube = make_f32({1, 1, 3}, {1.0f, 2.0f, 3.0f});
  Tensor out = Tensor::empty({1, 1}, DType::F32);
  Tensor out3 = Tensor::empty({1, 1, 1}, DType::F32);
  EXPECT_THROW(ops::matmul(vec, mat, out), std::invalid_argument);
  EXPECT_THROW(ops::matmul(mat, vec, out), std::invalid_argument);
  EXPECT_THROW(ops::matmul(cube, mat, out), std::invalid_argument);
  EXPECT_THROW(ops::matmul(make_f32({1, 3}, {1.0f, 2.0f, 3.0f}),
                           make_f32({3, 1}, {1.0f, 2.0f, 3.0f}), out3),
               std::invalid_argument);
}

TEST(Matmul, InnerDimensionMismatchThrows) {
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({4, 2}, std::vector<float>(8, 1.0f));
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  EXPECT_THROW(ops::matmul(a, b, out), std::invalid_argument);
}

TEST(Matmul, WrongOutShapeThrows) {
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({3, 5}, std::vector<float>(15, 1.0f));
  Tensor wrong = Tensor::empty({5, 2}, DType::F32);  // same numel as 2x5
  EXPECT_THROW(ops::matmul(a, b, wrong), std::invalid_argument);
}

TEST(Matmul, NonContiguousOperandsThrow) {
  float buf[8] = {};
  Tensor a = make_f32({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor b = make_f32({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  // Column-major {2,2} view over the buffer: non-contiguous.
  Tensor strided = Tensor::view(buf, {2, 2}, DType::F32, {1, 2});
  EXPECT_THROW(ops::matmul(strided, b, out), std::invalid_argument);
  EXPECT_THROW(ops::matmul(a, strided, out), std::invalid_argument);
  EXPECT_THROW(ops::matmul(a, b, strided), std::invalid_argument);
}

TEST(Matmul, ReadOnlyInputsAreLegal) {
  static const float abuf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  static const float bbuf[4] = {5.0f, 6.0f, 7.0f, 8.0f};
  Tensor a = Tensor::view(abuf, {2, 2}, DType::F32);
  Tensor b = Tensor::view(bbuf, {2, 2}, DType::F32);
  ASSERT_TRUE(a.is_read_only());
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  ops::matmul(a, b, out);
  EXPECT_EQ(read_back(out), std::vector<float>({19.0f, 22.0f, 43.0f, 50.0f}));
}

TEST(Matmul, ReadOnlyOutThrows) {
  static const float robuf[4] = {};
  Tensor a = make_f32({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor b = make_f32({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  Tensor out = Tensor::view(robuf, {2, 2}, DType::F32);
  EXPECT_THROW(ops::matmul(a, b, out), std::invalid_argument);
}

TEST(Matmul, AliasedOutThrows) {
  Tensor a = make_f32({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor b = make_f32({2, 2}, {1.0f, 0.0f, 0.0f, 1.0f});
  EXPECT_THROW(ops::matmul(a, b, a), std::invalid_argument);  // out == a
  EXPECT_THROW(ops::matmul(a, b, b), std::invalid_argument);  // out == b
  Tensor alias = a;  // distinct handle over the same buffer
  EXPECT_THROW(ops::matmul(a, b, alias), std::invalid_argument);
}

TEST(Matmul, InputsMayAliasEachOther) {
  Tensor a = make_f32({2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  ops::matmul(a, a, out);  // a @ a is fine; only out-vs-input overlap is banned
  EXPECT_EQ(read_back(out), std::vector<float>({7.0f, 10.0f, 15.0f, 22.0f}));
}

TEST(Matmul, ZeroElementOutStillRequiresExactShape) {
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = Tensor::empty({3, 0}, DType::F32);
  Tensor wrong = Tensor::empty({0, 2}, DType::F32);  // same numel, wrong shape
  EXPECT_THROW(ops::matmul(a, b, wrong), std::invalid_argument);
}

TEST(Matmul, ThrowLeavesOutUnchanged) {
  const float sentinel = 123.456f;
  Tensor a = make_f32({2, 3}, std::vector<float>(6, 1.0f));
  Tensor b = make_f32({4, 2}, std::vector<float>(8, 1.0f));  // inner mismatch
  Tensor out = Tensor::empty({2, 2}, DType::F32);
  auto* p = static_cast<float*>(out.data());
  for (Dim i = 0; i < out.numel(); ++i) {
    p[i] = sentinel;
  }
  EXPECT_THROW(ops::matmul(a, b, out), std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(p[i], sentinel);  // ADR 0002 §5: out untouched by a throw
  }
}

}  // namespace
}  // namespace forge
