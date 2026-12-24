#include <gtest/gtest.h>

#include <cstring>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <functional>
#include <stdexcept>
#include <string>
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

// --- scratch disjointness (ops.hpp rope section) -----------------------------
// Scratch members are written before out is written, so an overlap with x,
// cos, sin or out (or with another member) corrupts a stage input. The rule
// is validated before any write and names the member.

// A contiguous [S, half] view over the first S*half floats starting at
// `offset` floats into `base`.
Tensor half_view(float* base, Dim s, Dim half, std::size_t offset = 0) {
  return Tensor::view(static_cast<void*>(base + offset), {s, half},
                      DType::F32, {half, 1});
}

void expect_throw_naming(const std::function<void()>& call,
                         const std::string& member) {
  try {
    call();
    FAIL() << "expected std::invalid_argument naming " << member;
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find(member), std::string::npos)
        << e.what();
  }
}

TEST(RopeOps, ScratchMembersSharingAStorageThrow) {
  const Dim s = 2, d = 8, half = 4;
  Tensor x = make_f32({s, d}, std::vector<float>(s * d, 1.0f));
  Tensor cos = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor sin = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor out = Tensor::empty({s, d}, DType::F32);
  ops::RopeScratch sc = make_scratch(s, half);
  sc.t2 = sc.t1;  // same storage as t1
  expect_throw_naming([&] { ops::rope(x, cos, sin, sc, out); },
                      "scratch.t2");
}

TEST(RopeOps, ScratchOverlappingXThrows) {
  const Dim s = 2, d = 8, half = 4;
  Tensor x = make_f32({s, d}, std::vector<float>(s * d, 1.0f));
  Tensor cos = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor sin = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor out = Tensor::empty({s, d}, DType::F32);
  ops::RopeScratch sc = make_scratch(s, half);
  // x1c aliases x's first half columns: the copy path would read its own
  // writes.
  sc.x1c = half_view(static_cast<float*>(x.data()), s, half);
  expect_throw_naming([&] { ops::rope(x, cos, sin, sc, out); },
                      "scratch.x1c");
}

TEST(RopeOps, ScratchOverlappingOutThrows) {
  const Dim s = 2, d = 8, half = 4;
  Tensor x = make_f32({s, d}, std::vector<float>(s * d, 1.0f));
  Tensor cos = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor sin = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor out = Tensor::empty({s, d}, DType::F32);
  ops::RopeScratch sc = make_scratch(s, half);
  sc.t3 = half_view(static_cast<float*>(out.data()), s, half, half);
  expect_throw_naming([&] { ops::rope(x, cos, sin, sc, out); },
                      "scratch.t3");
}

TEST(RopeOps, ScratchOverlappingCosOrSinThrows) {
  const Dim s = 2, d = 8, half = 4;
  Tensor x = make_f32({s, d}, std::vector<float>(s * d, 1.0f));
  Tensor cos = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor sin = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor out = Tensor::empty({s, d}, DType::F32);
  ops::RopeScratch sc = make_scratch(s, half);
  sc.t1 = half_view(static_cast<float*>(cos.data()), s, half);
  expect_throw_naming([&] { ops::rope(x, cos, sin, sc, out); },
                      "scratch.t1");
  ops::RopeScratch sc2 = make_scratch(s, half);
  sc2.x2c = half_view(static_cast<float*>(sin.data()), s, half);
  expect_throw_naming([&] { ops::rope(x, cos, sin, sc2, out); },
                      "scratch.x2c");
}

TEST(RopeOps, PartiallyOverlappingScratchThrows) {
  // Not identical storage: t2 starts half a row into t1's buffer.
  const Dim s = 2, d = 8, half = 4;
  Tensor x = make_f32({s, d}, std::vector<float>(s * d, 1.0f));
  Tensor cos = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor sin = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
  Tensor out = Tensor::empty({s, d}, DType::F32);
  ops::RopeScratch sc = make_scratch(s, half);
  std::vector<float> backing(static_cast<std::size_t>(s * half + half / 2));
  sc.t1 = half_view(backing.data(), s, half, 0);
  sc.t2 = half_view(backing.data(), s, half, half / 2);
  expect_throw_naming([&] { ops::rope(x, cos, sin, sc, out); },
                      "scratch.t2");
}

TEST(RopeOps, EmptyScratchAndInputsNeverCountAsOverlap) {
  // S = 0: every tensor is empty, and they all point at one live buffer.
  // Zero-length byte ranges cannot alias, so this succeeds.
  std::vector<float> buf(8, 5.0f);
  float* base = buf.data();
  Tensor x = Tensor::view(static_cast<void*>(base), {0, 8}, DType::F32);
  Tensor cos = Tensor::view(static_cast<void*>(base), {0, 4}, DType::F32);
  Tensor sin = Tensor::view(static_cast<void*>(base), {0, 4}, DType::F32);
  Tensor out = Tensor::view(static_cast<void*>(base), {0, 8}, DType::F32);
  ops::RopeScratch sc{
      Tensor::view(static_cast<void*>(base), {0, 4}, DType::F32),
      Tensor::view(static_cast<void*>(base), {0, 4}, DType::F32),
      Tensor::view(static_cast<void*>(base), {0, 4}, DType::F32),
      Tensor::view(static_cast<void*>(base), {0, 4}, DType::F32),
      Tensor::view(static_cast<void*>(base), {0, 4}, DType::F32)};
  EXPECT_NO_THROW(ops::rope(x, cos, sin, sc, out));
  for (float v : buf) EXPECT_EQ(v, 5.0f);
}

TEST(RopeOps, ScratchOverlapThrowLeavesOutAndInputsUnchanged) {
  const float sentinel = 77.5f;
  const Dim s = 2, d = 8, half = 4;
  auto fill = [&](Tensor& t, float v) {
    auto* p = static_cast<float*>(t.data());
    for (Dim i = 0; i < t.numel(); ++i) p[i] = v + float(i);
  };
  auto fill_const = [](Tensor& t, float v) {
    auto* p = static_cast<float*>(t.data());
    for (Dim i = 0; i < t.numel(); ++i) p[i] = v;
  };
  auto snapshot = [](const Tensor& t) { return read_back(t); };

  // Scratch aliasing x: x1c over x's first half columns.
  {
    Tensor x = make_f32({s, d}, std::vector<float>(s * d, 0.0f));
    Tensor cos = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
    Tensor sin = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
    Tensor out = Tensor::empty({s, d}, DType::F32);
    fill(x, 1.0f);
    fill_const(out, sentinel);
    ops::RopeScratch sc = make_scratch(s, half);
    sc.x1c = half_view(static_cast<float*>(x.data()), s, half);
    const auto x0 = snapshot(x), c0 = snapshot(cos), s0 = snapshot(sin);
    EXPECT_THROW(ops::rope(x, cos, sin, sc, out), std::invalid_argument);
    EXPECT_EQ(snapshot(x), x0);
    EXPECT_EQ(snapshot(cos), c0);
    EXPECT_EQ(snapshot(sin), s0);
    for (float v : snapshot(out)) EXPECT_EQ(v, sentinel);
  }
  // Scratch aliasing out: t1 over out's second half columns.
  {
    Tensor x = make_f32({s, d}, std::vector<float>(s * d, 0.0f));
    Tensor cos = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
    Tensor sin = make_f32({s, half}, std::vector<float>(s * half, 1.0f));
    Tensor out = Tensor::empty({s, d}, DType::F32);
    fill(x, 2.0f);
    fill_const(out, sentinel);
    ops::RopeScratch sc = make_scratch(s, half);
    sc.t1 = half_view(static_cast<float*>(out.data()), s, half, half);
    const auto x0 = snapshot(x), c0 = snapshot(cos), s0 = snapshot(sin);
    EXPECT_THROW(ops::rope(x, cos, sin, sc, out), std::invalid_argument);
    EXPECT_EQ(snapshot(x), x0);
    EXPECT_EQ(snapshot(cos), c0);
    EXPECT_EQ(snapshot(sin), s0);
    for (float v : snapshot(out)) EXPECT_EQ(v, sentinel);
  }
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
