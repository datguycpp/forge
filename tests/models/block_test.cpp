// F-13: models-layer transformer block tests. Structural + exact: the
// composed reference runs the same ops in the block's order (built from the
// ops themselves — never one fused expression, the FMA-contraction lesson),
// so every comparison is bitwise. The tolerance rows for the stages live in
// the vector batch.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <forge/models/block.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge {
namespace {

constexpr Dim kH = 2;
constexpr Dim kDh = 4;
constexpr Dim kD = kH * kDh;  // 8
constexpr Dim kFfn = 6;
constexpr Dim kS = 3;
constexpr float kEps = 1e-5f;

Tensor make_f32(std::vector<Dim> sizes, const std::vector<float>& vals) {
  Tensor t = Tensor::empty(std::move(sizes), DType::F32);
  EXPECT_EQ(t.numel(), static_cast<Dim>(vals.size()));
  auto* p = static_cast<float*>(t.data());
  for (std::size_t i = 0; i < vals.size(); ++i) p[i] = vals[i];
  return t;
}

std::vector<float> read_back(const Tensor& t) {
  const auto* p = static_cast<const float*>(t.data());
  return std::vector<float>(p, p + t.numel());
}

std::vector<float> pattern(std::size_t n, int seed) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) {
    v[i] =
        static_cast<float>(((static_cast<int>(i) * 7 + seed) % 19) - 9) / 16.0f;
  }
  return v;
}

Tensor make_causal_mask(Dim s) {
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> v(static_cast<std::size_t>(s * s), 0.0f);
  for (Dim i = 0; i < s; ++i) {
    for (Dim j = i + 1; j < s; ++j) {
      v[static_cast<std::size_t>(i * s + j)] = -inf;
    }
  }
  return make_f32({s, s}, v);
}

models::BlockScratch make_scratch(Dim s, Dim d, Dim h, Dim dh, Dim ffn) {
  return models::BlockScratch{
      models::AttentionScratch{Tensor::empty({s, dh}, DType::F32),
                               Tensor::empty({dh, s}, DType::F32),
                               Tensor::empty({s, s}, DType::F32),
                               Tensor::empty({s, s}, DType::F32)},
      ops::RopeScratch{Tensor::empty({s, dh / 2}, DType::F32),
                       Tensor::empty({s, dh / 2}, DType::F32),
                       Tensor::empty({s, dh / 2}, DType::F32),
                       Tensor::empty({s, dh / 2}, DType::F32),
                       Tensor::empty({s, dh / 2}, DType::F32)},
      Tensor::empty({s, d}, DType::F32),      // norm1
      Tensor::empty({s, d}, DType::F32),      // norm2
      Tensor::empty({s, d}, DType::F32),      // proj
      Tensor::empty({h, s, dh}, DType::F32),  // q
      Tensor::empty({h, s, dh}, DType::F32),  // k
      Tensor::empty({h, s, dh}, DType::F32),  // v
      Tensor::empty({h, s, dh}, DType::F32),  // q_rope
      Tensor::empty({h, s, dh}, DType::F32),  // k_rope
      Tensor::empty({h, s, dh}, DType::F32),  // attn_out
      Tensor::empty({s, d}, DType::F32),      // attn_merge
      Tensor::empty({s, d}, DType::F32),      // o_proj
      Tensor::empty({s, d}, DType::F32),      // x_resid
      Tensor::empty({s, ffn}, DType::F32),    // mlp_gate
      Tensor::empty({s, ffn}, DType::F32),    // mlp_up
      Tensor::empty({s, ffn}, DType::F32),    // mlp_act
      Tensor::empty({s, d}, DType::F32),      // mlp_down
  };
}

struct BlockFixture {
  Tensor x;
  Tensor cos;
  Tensor sin;
  Tensor mask;
  Tensor wq;
  Tensor wk;
  Tensor wv;
  Tensor wo;
  Tensor w_gate;
  Tensor w_up;
  Tensor w_down;
  models::BlockWeights weights;
  models::BlockScratch scratch;
  Tensor out;

  BlockFixture()
      : x(make_f32({kS, kD}, pattern(kS * kD, 1))),
        cos(make_f32({kS, kDh / 2}, pattern(kS * kDh / 2, 3))),
        sin(make_f32({kS, kDh / 2}, pattern(kS * kDh / 2, 5))),
        mask(make_causal_mask(kS)),
        wq(make_f32({kD, kD}, pattern(kD * kD, 2))),
        wk(make_f32({kD, kD}, pattern(kD * kD, 4))),
        wv(make_f32({kD, kD}, pattern(kD * kD, 6))),
        wo(make_f32({kD, kD}, pattern(kD * kD, 8))),
        w_gate(make_f32({kD, kFfn}, pattern(kD * kFfn, 10))),
        w_up(make_f32({kD, kFfn}, pattern(kD * kFfn, 12))),
        w_down(make_f32({kFfn, kD}, pattern(kFfn * kD, 14))),
        weights{wq, wk, wv, wo, w_gate, w_up, w_down},
        scratch(make_scratch(kS, kD, kH, kDh, kFfn)),
        out(Tensor::empty({kS, kD}, DType::F32)) {}
};

void scatter_to_heads(const Tensor& src, Tensor& dst) {
  const auto* s = static_cast<const float*>(src.data());
  auto* d = static_cast<float*>(dst.data());
  for (Dim i = 0; i < kS; ++i) {
    for (Dim h = 0; h < kH; ++h) {
      std::copy_n(s + i * kD + h * kDh, kDh, d + (h * kS + i) * kDh);
    }
  }
}

void scatter_from_heads(const Tensor& src, Tensor& dst) {
  const auto* s = static_cast<const float*>(src.data());
  auto* d = static_cast<float*>(dst.data());
  for (Dim i = 0; i < kS; ++i) {
    for (Dim h = 0; h < kH; ++h) {
      std::copy_n(s + (h * kS + i) * kDh, kDh, d + i * kD + h * kDh);
    }
  }
}

// Composed reference: the same ops in the block's order, on its own buffers.
void reference_block(const BlockFixture& f, const Tensor& x_in, Tensor& out) {
  Tensor norm1 = Tensor::empty({kS, kD}, DType::F32);
  Tensor proj = Tensor::empty({kS, kD}, DType::F32);
  Tensor q = Tensor::empty({kH, kS, kDh}, DType::F32);
  Tensor k = Tensor::empty({kH, kS, kDh}, DType::F32);
  Tensor v = Tensor::empty({kH, kS, kDh}, DType::F32);
  Tensor q_rope = Tensor::empty({kH, kS, kDh}, DType::F32);
  Tensor k_rope = Tensor::empty({kH, kS, kDh}, DType::F32);
  Tensor attn_out = Tensor::empty({kH, kS, kDh}, DType::F32);
  Tensor attn_merge = Tensor::empty({kS, kD}, DType::F32);
  Tensor o_proj = Tensor::empty({kS, kD}, DType::F32);
  Tensor x_resid = Tensor::empty({kS, kD}, DType::F32);
  Tensor norm2 = Tensor::empty({kS, kD}, DType::F32);
  Tensor mlp_gate = Tensor::empty({kS, kFfn}, DType::F32);
  Tensor mlp_up = Tensor::empty({kS, kFfn}, DType::F32);
  Tensor mlp_act = Tensor::empty({kS, kFfn}, DType::F32);
  Tensor mlp_down = Tensor::empty({kS, kD}, DType::F32);

  ops::rmsnorm(x_in, norm1, kEps);
  ops::matmul(norm1, f.wq, proj);
  scatter_to_heads(proj, q);
  ops::matmul(norm1, f.wk, proj);
  scatter_to_heads(proj, k);
  ops::matmul(norm1, f.wv, proj);
  scatter_to_heads(proj, v);

  ops::RopeScratch rope{Tensor::empty({kS, kDh / 2}, DType::F32),
                        Tensor::empty({kS, kDh / 2}, DType::F32),
                        Tensor::empty({kS, kDh / 2}, DType::F32),
                        Tensor::empty({kS, kDh / 2}, DType::F32),
                        Tensor::empty({kS, kDh / 2}, DType::F32)};
  for (Dim h = 0; h < kH; ++h) {
    const Tensor q_h =
        Tensor::view(static_cast<const float*>(q.data()) + h * kS * kDh,
                     {kS, kDh}, DType::F32, {kDh, 1});
    Tensor q_r = Tensor::view(static_cast<float*>(q_rope.data()) + h * kS * kDh,
                              {kS, kDh}, DType::F32, {kDh, 1});
    ops::rope(q_h, f.cos, f.sin, rope, q_r);
    const Tensor k_h =
        Tensor::view(static_cast<const float*>(k.data()) + h * kS * kDh,
                     {kS, kDh}, DType::F32, {kDh, 1});
    Tensor k_r = Tensor::view(static_cast<float*>(k_rope.data()) + h * kS * kDh,
                              {kS, kDh}, DType::F32, {kDh, 1});
    ops::rope(k_h, f.cos, f.sin, rope, k_r);
  }

  models::AttentionScratch attn{Tensor::empty({kS, kDh}, DType::F32),
                                Tensor::empty({kDh, kS}, DType::F32),
                                Tensor::empty({kS, kS}, DType::F32),
                                Tensor::empty({kS, kS}, DType::F32)};
  models::attention(q_rope, k_rope, v, f.mask, attn, attn_out);
  scatter_from_heads(attn_out, attn_merge);
  ops::matmul(attn_merge, f.wo, o_proj);
  ops::add(x_in, o_proj, x_resid);
  ops::rmsnorm(x_resid, norm2, kEps);
  ops::matmul(norm2, f.w_gate, mlp_gate);
  ops::matmul(norm2, f.w_up, mlp_up);
  ops::swiglu(mlp_gate, mlp_up, mlp_act);
  ops::matmul(mlp_act, f.w_down, mlp_down);
  ops::add(x_resid, mlp_down, out);
}

TEST(Block, MatchesComposedChainBitwise) {
  BlockFixture f;
  models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh, kFfn, kEps,
                f.scratch, f.out);
  Tensor want = Tensor::empty({kS, kD}, DType::F32);
  reference_block(f, f.x, want);
  EXPECT_EQ(std::memcmp(f.out.data(), want.data(), kS * kD * 4), 0);
  // Checkpoints: x_resid is never clobbered and equals the reference's.
  Tensor want_xr = Tensor::empty({kS, kD}, DType::F32);
  Tensor o_proj = Tensor::empty({kS, kD}, DType::F32);
  ops::matmul(f.scratch.attn_merge, f.wo, o_proj);
  ops::add(f.x, o_proj, want_xr);
  EXPECT_EQ(std::memcmp(f.scratch.x_resid.data(), want_xr.data(), kS * kD * 4),
            0);
}

TEST(Block, TwoLayerPingPongMatchesComposedChain) {
  BlockFixture f;
  Tensor x1 = Tensor::empty({kS, kD}, DType::F32);
  Tensor x2 = Tensor::empty({kS, kD}, DType::F32);
  models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh, kFfn, kEps,
                f.scratch, x1);
  models::block(x1, f.weights, f.cos, f.sin, f.mask, kH, kDh, kFfn, kEps,
                f.scratch, x2);
  Tensor want1 = Tensor::empty({kS, kD}, DType::F32);
  Tensor want2 = Tensor::empty({kS, kD}, DType::F32);
  reference_block(f, f.x, want1);
  reference_block(f, want1, want2);
  EXPECT_EQ(std::memcmp(x1.data(), want1.data(), kS * kD * 4), 0);
  EXPECT_EQ(std::memcmp(x2.data(), want2.data(), kS * kD * 4), 0);
}

TEST(Block, ScratchReuseAcrossCallsIsBitIdentical) {
  BlockFixture f;
  // NaN-prefill every scratch buffer to prove every member is written
  // before read on each call.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto fill = [&](Tensor& t) {
    auto* p = static_cast<float*>(t.data());
    for (Dim i = 0; i < t.numel(); ++i) p[i] = nan;
  };
  fill(f.scratch.attn.q_s);
  fill(f.scratch.attn.k_t);
  fill(f.scratch.attn.scores);
  fill(f.scratch.attn.masked);
  fill(f.scratch.rope.x1c);
  fill(f.scratch.rope.x2c);
  fill(f.scratch.rope.t1);
  fill(f.scratch.rope.t2);
  fill(f.scratch.rope.t3);
  fill(f.scratch.norm1);
  fill(f.scratch.norm2);
  fill(f.scratch.proj);
  fill(f.scratch.q);
  fill(f.scratch.k);
  fill(f.scratch.v);
  fill(f.scratch.q_rope);
  fill(f.scratch.k_rope);
  fill(f.scratch.attn_out);
  fill(f.scratch.attn_merge);
  fill(f.scratch.o_proj);
  fill(f.scratch.x_resid);
  fill(f.scratch.mlp_gate);
  fill(f.scratch.mlp_up);
  fill(f.scratch.mlp_act);
  fill(f.scratch.mlp_down);
  Tensor out1 = Tensor::empty({kS, kD}, DType::F32);
  Tensor out2 = Tensor::empty({kS, kD}, DType::F32);
  models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh, kFfn, kEps,
                f.scratch, out1);
  models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh, kFfn, kEps,
                f.scratch, out2);
  EXPECT_EQ(std::memcmp(out1.data(), out2.data(), kS * kD * 4), 0);
}

// --- block-level prelude / out-contract class --------------------------------

TEST(Block, OutAliasingXInThrows) {
  BlockFixture f;
  EXPECT_THROW(models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh,
                             kFfn, kEps, f.scratch, f.x),
               std::invalid_argument);
}

TEST(Block, WrongOutShapeThrows) {
  BlockFixture f;
  Tensor bad = Tensor::empty({kS, kD - 1}, DType::F32);
  EXPECT_THROW(models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh,
                             kFfn, kEps, f.scratch, bad),
               std::invalid_argument);
}

TEST(Block, WrongScratchShapeThrowsNamed) {
  BlockFixture f;
  f.scratch.norm2 = Tensor::empty({kS, kD + 1}, DType::F32);
  try {
    models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh, kFfn, kEps,
                  f.scratch, f.out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("block: scratch.norm2"),
              std::string::npos)
        << e.what();
  }
}

TEST(Block, BadWeightShapeThrowsNamed) {
  BlockFixture f;
  Tensor bad_w = make_f32({kD, kFfn + 1}, pattern(kD * (kFfn + 1), 9));
  models::BlockWeights bad{f.wq, f.wk, f.wv, f.wo, f.w_gate, f.w_up, bad_w};
  try {
    models::block(f.x, bad, f.cos, f.sin, f.mask, kH, kDh, kFfn, kEps,
                  f.scratch, f.out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("block: weights.w_down"),
              std::string::npos)
        << e.what();
  }
}

TEST(Block, BadEpsThrowsNamed) {
  BlockFixture f;
  for (float eps : {0.0f, -1e-5f, std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity()}) {
    try {
      models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh, kFfn, eps,
                    f.scratch, f.out);
      FAIL() << "expected throw for eps=" << eps;
    } catch (const std::invalid_argument& e) {
      EXPECT_NE(std::string(e.what()).find("block: eps"), std::string::npos)
          << e.what();
    }
  }
}

TEST(Block, CosWrongShapeThrows) {
  BlockFixture f;
  Tensor bad_cos = make_f32({kS, kDh / 2 + 1}, pattern(kS * (kDh / 2 + 1), 7));
  EXPECT_THROW(models::block(f.x, f.weights, bad_cos, f.sin, f.mask, kH, kDh,
                             kFfn, kEps, f.scratch, f.out),
               std::invalid_argument);
}

TEST(Block, GeometryMismatchThrows) {
  BlockFixture f;
  // d_model != heads * d_head (heads=3 with d_head=4 on an 8-wide block).
  EXPECT_THROW(models::block(f.x, f.weights, f.cos, f.sin, f.mask, 3, kDh, kFfn,
                             kEps, f.scratch, f.out),
               std::invalid_argument);
  // d_head odd (rope half-split requires even).
  EXPECT_THROW(models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, 3, kFfn,
                             kEps, f.scratch, f.out),
               std::invalid_argument);
}

TEST(Block, NonContiguousInputThrows) {
  BlockFixture f;
  std::vector<float> buf(kS * kD, 0.5f);
  Tensor x_bad = Tensor::view(buf.data(), {kS, kD}, DType::F32, {1, kS});
  EXPECT_THROW(models::block(x_bad, f.weights, f.cos, f.sin, f.mask, kH, kDh,
                             kFfn, kEps, f.scratch, f.out),
               std::invalid_argument);
}

TEST(Block, ReadOnlyOutThrows) {
  BlockFixture f;
  static const float ro[kS * kD] = {};
  Tensor out_ro = Tensor::view(ro, {kS, kD}, DType::F32);
  EXPECT_THROW(models::block(f.x, f.weights, f.cos, f.sin, f.mask, kH, kDh,
                             kFfn, kEps, f.scratch, out_ro),
               std::invalid_argument);
}

TEST(Block, ThrowLeavesOutUnchanged) {
  BlockFixture f;
  const float sentinel = 123.456f;
  auto* p = static_cast<float*>(f.out.data());
  for (Dim i = 0; i < f.out.numel(); ++i) p[i] = sentinel;
  Tensor bad_mask = make_f32({kS, kS - 1}, std::vector<float>(kS * (kS - 1)));
  EXPECT_THROW(models::block(f.x, f.weights, f.cos, f.sin, bad_mask, kH, kDh,
                             kFfn, kEps, f.scratch, f.out),
               std::invalid_argument);
  for (Dim i = 0; i < f.out.numel(); ++i) EXPECT_EQ(p[i], sentinel);
}

}  // namespace
}  // namespace forge
