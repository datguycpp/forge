#include <gtest/gtest.h>

#include <cstring>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <stdexcept>
#include <vector>

// F-10: RoPE composed rotation (ADR 0005). The kernel's per-element
// rounding is bit-identical to the composed mul/−mul/add chain, so the
// chain-match test is exact, not tolerance-based.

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

ops::RopeScratch make_scratch(Dim s, Dim half) {
  ops::RopeScratch sc{Tensor::empty({s, half}, DType::F32),
                      Tensor::empty({s, half}, DType::F32),
                      Tensor::empty({s, half}, DType::F32),
                      Tensor::empty({s, half}, DType::F32),
                      Tensor::empty({s, half}, DType::F32)};
  return sc;
}

// --- exactness ---------------------------------------------------------------

TEST(RopeOps, MatchesHandComposedChainBitwise) {
  const Dim s = 3, d = 8, half = 4;
  std::vector<float> xv(s * d), cv(s * half), sv(s * half);
  for (std::size_t i = 0; i < xv.size(); ++i) xv[i] = 0.25f * float(i) - 1.0f;
  for (std::size_t i = 0; i < cv.size(); ++i) cv[i] = 0.9f - 0.05f * float(i);
  for (std::size_t i = 0; i < sv.size(); ++i) sv[i] = -0.8f + 0.04f * float(i);
  Tensor x = make_f32({s, d}, xv);
  Tensor cos = make_f32({s, half}, cv);
  Tensor sin = make_f32({s, half}, sv);
  Tensor out = Tensor::empty({s, d}, DType::F32);
  ops::RopeScratch sc = make_scratch(s, half);
  ops::rope(x, cos, sin, sc, out);

  // Witness built FROM THE OPS, in the composed chain's order — a single
  // C++ expression would be one compiler's FMA-contraction choice, not the
  // rotate-half arithmetic chain (greg's CI-red diagnosis: 1-ulp diffs on
  // GNU 15.2 vs the kernel's separate op calls). Same ops, same rounding
  // path, so the comparison is exact on any compiler.
  Tensor x1c = make_f32({s, half}, std::vector<float>(s * half, 0.0f));
  Tensor x2c = make_f32({s, half}, std::vector<float>(s * half, 0.0f));
  {
    const auto* xp = static_cast<const float*>(x.data());
    auto* a = static_cast<float*>(x1c.data());
    auto* b = static_cast<float*>(x2c.data());
    for (Dim r = 0; r < s; ++r) {
      for (Dim j = 0; j < half; ++j) {
        a[r * half + j] = xp[r * d + j];
        b[r * half + j] = xp[r * d + half + j];
      }
    }
  }
  Tensor p1 = Tensor::empty({s, half}, DType::F32);
  Tensor p2 = Tensor::empty({s, half}, DType::F32);
  Tensor p3 = Tensor::empty({s, half}, DType::F32);
  Tensor o1 = Tensor::empty({s, half}, DType::F32);
  Tensor o2 = Tensor::empty({s, half}, DType::F32);
  ops::mul(x1c, cos, p1);     // x1*cos
  ops::mul(x2c, sin, p2);     // x2*sin
  ops::scale(p2, -1.0f, p3);  // exact sign flip into a fresh buffer
  ops::add(p1, p3, o1);       // out_first
  ops::mul(x2c, cos, p1);     // x2*cos
  ops::mul(x1c, sin, p2);     // x1*sin
  ops::add(p1, p2, o2);       // out_second
  std::vector<float> want(s * d);
  {
    const auto* a = static_cast<const float*>(o1.data());
    const auto* b = static_cast<const float*>(o2.data());
    for (Dim r = 0; r < s; ++r) {
      for (Dim j = 0; j < half; ++j) {
        want[r * d + j] = a[r * half + j];
        want[r * d + half + j] = b[r * half + j];
      }
    }
  }
  EXPECT_EQ(read_back(out), want);
}

TEST(RopeOps, ScratchReuseAcrossCallsIsBitIdentical) {
  const Dim s = 2, d = 8, half = 4;
  Tensor x1 = make_f32({s, d}, std::vector<float>(s * d, 0.5f));
  Tensor x2 =
      make_f32({s, d}, std::vector<float>(s * d, 0.5f));  // same content
  Tensor cos = make_f32({s, half}, std::vector<float>(s * half, 0.9f));
  Tensor sin = make_f32({s, half}, std::vector<float>(s * half, 0.3f));
  Tensor out1 = Tensor::empty({s, d}, DType::F32);
  Tensor out2 = Tensor::empty({s, d}, DType::F32);
  ops::RopeScratch sc = make_scratch(s, half);
  auto* p = static_cast<float*>(sc.t1.data());
  for (Dim i = 0; i < sc.t1.numel(); ++i) {
    p[i] = 12345.0f;  // garbage the buffers first (fresh-page trap)
  }
  ops::rope(x1, cos, sin, sc, out1);
  ops::rope(x2, cos, sin, sc, out2);            // layer-loop reuse
  EXPECT_EQ(read_back(out1), read_back(out2));  // x1 == x2 content-wise
}

TEST(RopeOps, ZeroLengthRowsSucceedWithoutWrites) {
  Tensor x = Tensor::empty({0, 8}, DType::F32);
  Tensor cos = Tensor::empty({0, 4}, DType::F32);
  Tensor sin = Tensor::empty({0, 4}, DType::F32);
  Tensor out = Tensor::empty({0, 8}, DType::F32);
  ops::RopeScratch sc = make_scratch(0, 4);
  ops::rope(x, cos, sin, sc, out);  // vacuous
  EXPECT_EQ(out.data(), nullptr);
}

// --- out-contract class (ADR 0002 §6) ----------------------------------------

TEST(RopeOps, OddDThrows) {
  Tensor x = make_f32({2, 5}, std::vector<float>(10, 1.0f));
  Tensor cos = make_f32({2, 2}, std::vector<float>(4, 1.0f));
  Tensor sin = make_f32({2, 2}, std::vector<float>(4, 1.0f));
  Tensor out = Tensor::empty({2, 5}, DType::F32);
  ops::RopeScratch sc = make_scratch(2, 2);
  EXPECT_THROW(ops::rope(x, cos, sin, sc, out), std::invalid_argument);
}

TEST(RopeOps, WrongTableShapeThrows) {
  Tensor x = make_f32({2, 8}, std::vector<float>(16, 1.0f));
  Tensor cos = make_f32({2, 3}, std::vector<float>(6, 1.0f));  // d/2 is 4
  Tensor sin = make_f32({2, 4}, std::vector<float>(8, 1.0f));
  Tensor out = Tensor::empty({2, 8}, DType::F32);
  ops::RopeScratch sc = make_scratch(2, 4);
  EXPECT_THROW(ops::rope(x, cos, sin, sc, out), std::invalid_argument);
}

TEST(RopeOps, WrongScratchShapeThrows) {
  Tensor x = make_f32({2, 8}, std::vector<float>(16, 1.0f));
  Tensor cos = make_f32({2, 4}, std::vector<float>(8, 1.0f));
  Tensor sin = make_f32({2, 4}, std::vector<float>(8, 1.0f));
  Tensor out = Tensor::empty({2, 8}, DType::F32);
  ops::RopeScratch sc = make_scratch(2, 3);  // wrong half width
  EXPECT_THROW(ops::rope(x, cos, sin, sc, out), std::invalid_argument);
}

TEST(RopeOps, NonContiguousXThrows) {
  float buf[16] = {};
  Tensor x = Tensor::view(buf, {2, 8}, DType::F32, {8, 1});  // contiguous
  Tensor cos = make_f32({2, 4}, std::vector<float>(8, 1.0f));
  Tensor sin = make_f32({2, 4}, std::vector<float>(8, 1.0f));
  Tensor out = Tensor::empty({2, 8}, DType::F32);
  ops::RopeScratch sc = make_scratch(2, 4);
  (void)x;
  // A strided (transposed) x throws; the contiguous case runs to prove the
  // helper accepts only contiguous inputs.
  Tensor xt = Tensor::view(buf, {2, 8}, DType::F32, {1, 2});
  EXPECT_THROW(ops::rope(xt, cos, sin, sc, out), std::invalid_argument);
  ops::rope(x, cos, sin, sc, out);
}

TEST(RopeOps, AliasedOutThrows) {
  Tensor x = make_f32({2, 8}, std::vector<float>(16, 1.0f));
  Tensor cos = make_f32({2, 4}, std::vector<float>(8, 1.0f));
  Tensor sin = make_f32({2, 4}, std::vector<float>(8, 1.0f));
  ops::RopeScratch sc = make_scratch(2, 4);
  EXPECT_THROW(ops::rope(x, cos, sin, sc, x), std::invalid_argument);
}

TEST(RopeOps, ThrowLeavesOutUnchanged) {
  const float sentinel = 77.5f;
  Tensor x = make_f32({2, 8}, std::vector<float>(16, 1.0f));
  Tensor cos = make_f32({2, 3}, std::vector<float>(6, 1.0f));  // wrong shape
  Tensor sin = make_f32({2, 4}, std::vector<float>(8, 1.0f));
  Tensor out = Tensor::empty({2, 8}, DType::F32);
  auto* p = static_cast<float*>(out.data());
  for (Dim i = 0; i < out.numel(); ++i) {
    p[i] = sentinel;
  }
  ops::RopeScratch sc = make_scratch(2, 4);
  EXPECT_THROW(ops::rope(x, cos, sin, sc, out), std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(p[i], sentinel);
  }
}

}  // namespace
}  // namespace forge
