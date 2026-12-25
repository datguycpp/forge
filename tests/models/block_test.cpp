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

// --- grouped-query geometry (ADR 0008 §2) ------------------------------------
// H = 6 query heads over KV = 3 KV heads (group 2), d_head = 4 (d_model = 24),
// S = 5, ffn = 10. S, H, KV, d_head, ffn and H/KV are pairwise distinct, so
// index mix-ups cannot cancel. KV = 3 keeps h / KV in range, so the wrong
// mapping h / KV is caught by value (ADR 0008 §2).

constexpr Dim kGH = 6;
constexpr Dim kGKV = 3;
constexpr Dim kGDh = 4;
constexpr Dim kGD = kGH * kGDh;
constexpr Dim kGFfn = 10;
constexpr Dim kGS = 5;
constexpr Dim kGKvDim = kGKV * kGDh;

// Row bias as ops: the bias is expanded to [S, width] and added with ops::add
// (the reference never shares the block's row-add loop).
Tensor add_row_bias(const Tensor& proj, const Tensor& bias) {
  const Dim rows = proj.sizes()[0], width = proj.sizes()[1];
  Tensor full = Tensor::empty({rows, width}, DType::F32);
  const auto* b = static_cast<const float*>(bias.data());
  auto* f = static_cast<float*>(full.data());
  for (Dim i = 0; i < rows; ++i)
    for (Dim j = 0; j < width; ++j) f[i * width + j] = b[j];
  Tensor out = Tensor::empty({rows, width}, DType::F32);
  ops::add(proj, full, out);
  return out;
}

// Composed grouped reference: the same ops in the block's order, with query
// head h reading KV head h / (H / KV). Built from ops, never fused.
void gqa_reference(const Tensor& x_in, const Tensor& wq, const Tensor& wk,
                   const Tensor& wv, const Tensor& wo, const Tensor& wg,
                   const Tensor& wu, const Tensor& wd, const Tensor& cos,
                   const Tensor& sin, const Tensor& mask, Tensor& out,
                   const Tensor* bq = nullptr, const Tensor* bk = nullptr,
                   const Tensor* bv = nullptr) {
  const Dim S = kGS, H = kGH, KV = kGKV, dh = kGDh, D = kGD, F = kGFfn;
  auto view_hd = [&](const Tensor& t, Dim h, Dim rows) {
    return Tensor::view(static_cast<const float*>(t.data()) + h * rows * dh,
                        {rows, dh}, DType::F32, {dh, 1});
  };
  auto scatter = [&](const Tensor& src, Dim heads, Tensor& dst) {
    const auto* sp = static_cast<const float*>(src.data());
    auto* dp = static_cast<float*>(dst.data());
    for (Dim i = 0; i < S; ++i)
      for (Dim h = 0; h < heads; ++h)
        std::copy_n(sp + i * heads * dh + h * dh, dh, dp + (h * S + i) * dh);
  };
  Tensor norm1 = Tensor::empty({S, D}, DType::F32);
  ops::rmsnorm(x_in, norm1, kEps);
  Tensor proj_q = Tensor::empty({S, D}, DType::F32);
  Tensor proj_kv = Tensor::empty({S, kGKvDim}, DType::F32);
  Tensor q = Tensor::empty({H, S, dh}, DType::F32);
  Tensor k = Tensor::empty({KV, S, dh}, DType::F32);
  Tensor v = Tensor::empty({KV, S, dh}, DType::F32);
  ops::matmul(norm1, wq, proj_q);
  if (bq) proj_q = add_row_bias(proj_q, *bq);
  scatter(proj_q, H, q);
  ops::matmul(norm1, wk, proj_kv);
  if (bk) proj_kv = add_row_bias(proj_kv, *bk);
  scatter(proj_kv, KV, k);
  ops::matmul(norm1, wv, proj_kv);
  if (bv) proj_kv = add_row_bias(proj_kv, *bv);
  scatter(proj_kv, KV, v);

  ops::RopeScratch rope{Tensor::empty({S, dh / 2}, DType::F32),
                        Tensor::empty({S, dh / 2}, DType::F32),
                        Tensor::empty({S, dh / 2}, DType::F32),
                        Tensor::empty({S, dh / 2}, DType::F32),
                        Tensor::empty({S, dh / 2}, DType::F32)};
  Tensor q_r = Tensor::empty({H, S, dh}, DType::F32);
  Tensor k_r = Tensor::empty({KV, S, dh}, DType::F32);
  for (Dim h = 0; h < H; ++h) {
    Tensor dst = Tensor::view(static_cast<float*>(q_r.data()) + h * S * dh,
                              {S, dh}, DType::F32, {dh, 1});
    ops::rope(view_hd(q, h, S), cos, sin, rope, dst);
  }
  for (Dim kv = 0; kv < KV; ++kv) {
    Tensor dst = Tensor::view(static_cast<float*>(k_r.data()) + kv * S * dh,
                              {S, dh}, DType::F32, {dh, 1});
    ops::rope(view_hd(k, kv, S), cos, sin, rope, dst);
  }

  Tensor attn = Tensor::empty({H, S, dh}, DType::F32);
  for (Dim h = 0; h < H; ++h) {
    const Dim kv = h / (H / KV);
    Tensor q_s = Tensor::empty({S, dh}, DType::F32);
    Tensor k_t = Tensor::empty({dh, S}, DType::F32);
    Tensor scores = Tensor::empty({S, S}, DType::F32);
    Tensor masked = Tensor::empty({S, S}, DType::F32);
    const Tensor q_h = view_hd(q_r, h, S);
    const Tensor k_h = view_hd(k_r, kv, S);
    const Tensor v_h = view_hd(v, kv, S);
    Tensor out_h = Tensor::view(static_cast<float*>(attn.data()) + h * S * dh,
                                {S, dh}, DType::F32, {dh, 1});
    const float alpha = 1.0f / std::sqrt(static_cast<float>(dh));
    ops::scale(q_h, alpha, q_s);
    for (Dim r = 0; r < S; ++r)
      for (Dim c = 0; c < dh; ++c)
        static_cast<float*>(k_t.data())[c * S + r] =
            static_cast<const float*>(k_h.data())[r * dh + c];
    ops::matmul(q_s, k_t, scores);
    ops::add(scores, mask, masked);
    ops::softmax(masked, scores);
    ops::matmul(scores, v_h, out_h);
  }
  Tensor merged = Tensor::empty({S, D}, DType::F32);
  {
    const auto* ap = static_cast<const float*>(attn.data());
    auto* mp = static_cast<float*>(merged.data());
    for (Dim i = 0; i < S; ++i)
      for (Dim h = 0; h < H; ++h)
        std::copy_n(ap + (h * S + i) * dh, dh, mp + i * D + h * dh);
  }
  Tensor o = Tensor::empty({S, D}, DType::F32);
  Tensor xr = Tensor::empty({S, D}, DType::F32);
  Tensor norm2 = Tensor::empty({S, D}, DType::F32);
  Tensor g = Tensor::empty({S, F}, DType::F32);
  Tensor u = Tensor::empty({S, F}, DType::F32);
  Tensor act = Tensor::empty({S, F}, DType::F32);
  Tensor down = Tensor::empty({S, D}, DType::F32);
  ops::matmul(merged, wo, o);
  ops::add(x_in, o, xr);
  ops::rmsnorm(xr, norm2, kEps);
  ops::matmul(norm2, wg, g);
  ops::matmul(norm2, wu, u);
  ops::swiglu(g, u, act);
  ops::matmul(act, wd, down);
  ops::add(xr, down, out);
}

struct GqaFixture {
  Tensor x, cos, sin, mask, wq, wk, wv, wo, wg, wu, wd;
  GqaFixture()
      : x(make_f32({kGS, kGD}, pattern(kGS * kGD, 21))),
        cos(make_f32({kGS, kGDh / 2}, pattern(kGS * kGDh / 2, 23))),
        sin(make_f32({kGS, kGDh / 2}, pattern(kGS * kGDh / 2, 25))),
        mask(make_causal_mask(kGS)),
        wq(make_f32({kGD, kGD}, pattern(kGD * kGD, 27))),
        wk(make_f32({kGD, kGKvDim}, pattern(kGD * kGKvDim, 29))),
        wv(make_f32({kGD, kGKvDim}, pattern(kGD * kGKvDim, 31))),
        wo(make_f32({kGD, kGD}, pattern(kGD * kGD, 33))),
        wg(make_f32({kGD, kGFfn}, pattern(kGD * kGFfn, 35))),
        wu(make_f32({kGD, kGFfn}, pattern(kGD * kGFfn, 37))),
        wd(make_f32({kGFfn, kGD}, pattern(kGFfn * kGD, 39))) {}

  models::BlockWeights weights() const {
    return models::BlockWeights{wq, wk, wv, wo, wg, wu, wd};
  }
  models::BlockScratch scratch() const {
    const Dim S = kGS, dh = kGDh, D = kGD, F = kGFfn, half = kGDh / 2;
    auto e = [](std::vector<Dim> sz) { return Tensor::empty(sz, DType::F32); };
    return models::BlockScratch{
        models::AttentionScratch{e({S, dh}), e({dh, S}), e({S, S}), e({S, S})},
        ops::RopeScratch{e({S, half}), e({S, half}), e({S, half}), e({S, half}),
                         e({S, half})},
        e({S, D}),
        e({S, D}),
        e({S, D}),
        e({kGH, S, dh}),   // q
        e({kGKV, S, dh}),  // k
        e({kGKV, S, dh}),  // v
        e({kGH, S, dh}),   // q_rope
        e({kGKV, S, dh}),  // k_rope
        e({kGH, S, dh}),   // attn_out
        e({S, D}),
        e({S, D}),
        e({S, D}),
        e({S, F}),
        e({S, F}),
        e({S, F}),
        e({S, D})};
  }
};

TEST(BlockGqa, MatchesComposedGroupedChainBitwise) {
  GqaFixture f;
  models::BlockScratch sc = f.scratch();
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  models::block(f.x, f.weights(), f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn,
                kEps, sc, out);
  Tensor want = Tensor::empty({kGS, kGD}, DType::F32);
  gqa_reference(f.x, f.wq, f.wk, f.wv, f.wo, f.wg, f.wu, f.wd, f.cos, f.sin,
                f.mask, want);
  EXPECT_EQ(std::memcmp(out.data(), want.data(), kGS * kGD * 4), 0);
}

TEST(BlockGqa, KvHeadsMustDivideHeads) {
  GqaFixture f;
  models::BlockScratch sc = f.scratch();
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  try {
    models::block(f.x, f.weights(), f.cos, f.sin, f.mask, kGH, 4, kGDh, kGFfn,
                  kEps, sc, out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("block: heads must be a multiple"),
              std::string::npos)
        << e.what();
  }
}

TEST(BlockGqa, WkWrongWidthThrowsNamed) {
  GqaFixture f;
  // wk at the full query width is the ungrouped shape, not the GQA one.
  Tensor wk_full = make_f32({kGD, kGD}, pattern(kGD * kGD, 41));
  models::BlockWeights w{f.wq, wk_full, f.wv, f.wo, f.wg, f.wu, f.wd};
  models::BlockScratch sc = f.scratch();
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  try {
    models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn, kEps,
                  sc, out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("block: weights.wk"),
              std::string::npos)
        << e.what();
  }
}

TEST(BlockGqa, KScratchMustBeKvHeadsShaped) {
  GqaFixture f;
  models::BlockScratch sc = f.scratch();
  sc.k = Tensor::empty({kGH, kGS, kGDh}, DType::F32);  // H, not KV
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  try {
    models::block(f.x, f.weights(), f.cos, f.sin, f.mask, kGH, kGKV, kGDh,
                  kGFfn, kEps, sc, out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("block: scratch.k"), std::string::npos)
        << e.what();
  }
}

TEST(BlockGqa, ThrowLeavesOutAndScratchUntouched) {
  GqaFixture f;
  Tensor wk_bad = make_f32({kGD, kGD}, pattern(kGD * kGD, 43));
  models::BlockWeights w{f.wq, wk_bad, f.wv, f.wo, f.wg, f.wu, f.wd};
  models::BlockScratch sc = f.scratch();
  const float sentinel = 9.5f;
  auto fill = [&](Tensor& t) {
    auto* p = static_cast<float*>(t.data());
    for (Dim i = 0; i < t.numel(); ++i) p[i] = sentinel;
  };
  fill(sc.k_rope);
  fill(sc.q_rope);
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  fill(out);
  EXPECT_THROW(models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh,
                             kGFfn, kEps, sc, out),
               std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(static_cast<const float*>(out.data())[i], sentinel);
  }
  for (Dim i = 0; i < sc.k_rope.numel(); ++i) {
    EXPECT_EQ(static_cast<const float*>(sc.k_rope.data())[i], sentinel);
  }
}

// --- q/k/v biases (ADR 0008 §3) ---------------------------------------------

TEST(BlockBias, QwenLikeBiasesMatchComposedReferenceBitwise) {
  GqaFixture f;
  Tensor bq = make_f32({kGD}, pattern(kGD, 51));
  Tensor bk = make_f32({kGKvDim}, pattern(kGKvDim, 53));
  Tensor bv = make_f32({kGKvDim}, pattern(kGKvDim, 55));
  models::BlockWeights w = f.weights();
  w.bq = &bq;
  w.bk = &bk;
  w.bv = &bv;
  models::BlockScratch sc = f.scratch();
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn, kEps, sc,
                out);
  Tensor want = Tensor::empty({kGS, kGD}, DType::F32);
  gqa_reference(f.x, f.wq, f.wk, f.wv, f.wo, f.wg, f.wu, f.wd, f.cos, f.sin,
                f.mask, want, &bq, &bk, &bv);
  EXPECT_EQ(std::memcmp(out.data(), want.data(), kGS * kGD * 4), 0);
}

TEST(BlockBias, EachBiasIsIndependentlyOptional) {
  // Only bk is present: the other projections run without a bias.
  GqaFixture f;
  Tensor bk = make_f32({kGKvDim}, pattern(kGKvDim, 57));
  models::BlockWeights w = f.weights();
  w.bk = &bk;
  models::BlockScratch sc = f.scratch();
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn, kEps, sc,
                out);
  Tensor want = Tensor::empty({kGS, kGD}, DType::F32);
  gqa_reference(f.x, f.wq, f.wk, f.wv, f.wo, f.wg, f.wu, f.wd, f.cos, f.sin,
                f.mask, want, nullptr, &bk, nullptr);
  EXPECT_EQ(std::memcmp(out.data(), want.data(), kGS * kGD * 4), 0);
  // Biases are not silently dropped: the result differs from the bias-free
  // block.
  models::BlockScratch sc0 = f.scratch();
  Tensor free_out = Tensor::empty({kGS, kGD}, DType::F32);
  models::block(f.x, f.weights(), f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn,
                kEps, sc0, free_out);
  EXPECT_NE(std::memcmp(out.data(), free_out.data(), kGS * kGD * 4), 0);
}

TEST(BlockBias, BiasShapesAreCheckedNamed) {
  GqaFixture f;
  Tensor bq_bad = make_f32({kGD + 1}, pattern(kGD + 1, 59));
  Tensor bv_bad = make_f32({kGD}, pattern(kGD, 61));  // not kGKvDim
  models::BlockScratch sc = f.scratch();
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  models::BlockWeights w = f.weights();
  w.bq = &bq_bad;
  try {
    models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn, kEps,
                  sc, out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("block: weights.bq"),
              std::string::npos)
        << e.what();
  }
  w.bq = nullptr;
  w.bv = &bv_bad;
  try {
    models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn, kEps,
                  sc, out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("block: weights.bv"),
              std::string::npos)
        << e.what();
  }
  EXPECT_THROW(models::validate_block_weights(w, kGD, kGKvDim, kGFfn),
               std::invalid_argument);
}

TEST(BlockBias, BiasOverlappingScratchThrowsNamed) {
  GqaFixture f;
  models::BlockScratch sc = f.scratch();
  Tensor bq_alias =
      Tensor::view(static_cast<float*>(sc.proj.data()), {kGD}, DType::F32, {1});
  models::BlockWeights w = f.weights();
  w.bq = &bq_alias;
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  try {
    models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn, kEps,
                  sc, out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("block: scratch.proj overlaps "
                                         "weights.bq"),
              std::string::npos)
        << e.what();
  }
}

TEST(BlockBias, ThrowLeavesOutAndScratchUntouched) {
  GqaFixture f;
  Tensor bq_bad = make_f32({kGD + 2}, pattern(kGD + 2, 63));
  models::BlockWeights w = f.weights();
  w.bq = &bq_bad;
  models::BlockScratch sc = f.scratch();
  const float sentinel = -4.5f;
  auto fill = [&](Tensor& t) {
    auto* p = static_cast<float*>(t.data());
    for (Dim i = 0; i < t.numel(); ++i) p[i] = sentinel;
  };
  fill(sc.proj);
  fill(sc.q);
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  fill(out);
  EXPECT_THROW(models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh,
                             kGFfn, kEps, sc, out),
               std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) {
    EXPECT_EQ(static_cast<const float*>(out.data())[i], sentinel);
  }
  for (Dim i = 0; i < sc.proj.numel(); ++i) {
    EXPECT_EQ(static_cast<const float*>(sc.proj.data())[i], sentinel);
  }
  for (Dim i = 0; i < sc.q.numel(); ++i) {
    EXPECT_EQ(static_cast<const float*>(sc.q.data())[i], sentinel);
  }
}

// --- norm gains (ADR 0010) ---------------------------------------------------

Tensor times_row_gain(const Tensor& x, const Tensor& gain) {
  const Dim rows = x.sizes()[0], width = x.sizes()[1];
  Tensor full = Tensor::empty({rows, width}, DType::F32);
  const auto* g = static_cast<const float*>(gain.data());
  auto* f = static_cast<float*>(full.data());
  for (Dim i = 0; i < rows; ++i)
    for (Dim j = 0; j < width; ++j) f[i * width + j] = g[j];
  Tensor out = Tensor::empty({rows, width}, DType::F32);
  ops::mul(x, full, out);
  return out;
}

// The whole layer with gains, from ops: the ungained reference cannot be
// reused, the gain sits between each norm and its projections.
struct GainFixture : GqaFixture {
  Tensor g1 = make_f32({kGD}, pattern(kGD, 71));
  Tensor g2 = make_f32({kGD}, pattern(kGD, 73));

  models::BlockWeights gained() const {
    models::BlockWeights w = weights();
    w.g1 = &g1;
    w.g2 = &g2;
    return w;
  }
};

TEST(BlockGain, GainedNormsAreWhatTheProjectionsConsume) {
  GainFixture f;
  models::BlockScratch sc = f.scratch();
  Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
  models::block(f.x, f.gained(), f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn,
                kEps, sc, out);

  // norm1 = g1 * rmsnorm(x_in); the un-gained norm is recomputable from x_in.
  Tensor raw = Tensor::empty({kGS, kGD}, DType::F32);
  ops::rmsnorm(f.x, raw, kEps);
  const Tensor n1 = times_row_gain(raw, f.g1);
  EXPECT_EQ(std::memcmp(sc.norm1.data(), n1.data(), kGS * kGD * 4), 0);
  // norm2 = g2 * rmsnorm(x_resid), x_resid never clobbered.
  ops::rmsnorm(sc.x_resid, raw, kEps);
  const Tensor n2 = times_row_gain(raw, f.g2);
  EXPECT_EQ(std::memcmp(sc.norm2.data(), n2.data(), kGS * kGD * 4), 0);

  // Both reach the weights: the projections of the gained norms.
  Tensor proj = Tensor::empty({kGS, kGD}, DType::F32);
  Tensor q = Tensor::empty({kGH, kGS, kGDh}, DType::F32);
  ops::matmul(n1, f.wq, proj);
  const auto* p = static_cast<const float*>(proj.data());
  for (Dim i = 0; i < kGS; ++i)
    for (Dim h = 0; h < kGH; ++h)
      std::copy_n(p + i * kGD + h * kGDh, kGDh,
                  static_cast<float*>(q.data()) + (h * kGS + i) * kGDh);
  EXPECT_EQ(std::memcmp(sc.q.data(), q.data(), kGH * kGS * kGDh * 4), 0);
  Tensor gate = Tensor::empty({kGS, kGFfn}, DType::F32);
  ops::matmul(n2, f.wg, gate);
  EXPECT_EQ(std::memcmp(sc.mlp_gate.data(), gate.data(), kGS * kGFfn * 4), 0);
}

TEST(BlockGain, OnesEqualNoGainBitwiseAndSwappingGainsDiffers) {
  GainFixture f;
  Tensor ones = make_f32({kGD}, std::vector<float>(kGD, 1.0f));
  auto run = [&](const models::BlockWeights& w) {
    models::BlockScratch sc = f.scratch();
    Tensor out = Tensor::empty({kGS, kGD}, DType::F32);
    models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn, kEps,
                  sc, out);
    return out;
  };
  models::BlockWeights with_ones = f.weights();
  with_ones.g1 = &ones;
  with_ones.g2 = &ones;
  const Tensor plain = run(f.weights());
  EXPECT_EQ(std::memcmp(plain.data(), run(with_ones).data(), kGS * kGD * 4), 0);
  models::BlockWeights swapped = f.gained();
  std::swap(swapped.g1, swapped.g2);
  const Tensor gained = run(f.gained());
  EXPECT_NE(std::memcmp(gained.data(), plain.data(), kGS * kGD * 4), 0);
  EXPECT_NE(std::memcmp(gained.data(), run(swapped).data(), kGS * kGD * 4), 0);
}

TEST(BlockGain, BadShapeAndOverlapThrowNamedAndLeaveOutUntouched) {
  GainFixture f;
  models::BlockScratch sc = f.scratch();
  Tensor out = make_f32({kGS, kGD}, std::vector<float>(kGS * kGD, 3.0f));
  Tensor bad = make_f32({kGD + 1}, pattern(kGD + 1, 75));
  Tensor bad2 = make_f32({1, kGD}, pattern(kGD, 77));
  auto view1 =
      Tensor::view(static_cast<float*>(sc.norm1.data()), {kGD}, DType::F32);
  Tensor over_out =
      Tensor::view(static_cast<float*>(out.data()), {kGD}, DType::F32);
  const std::pair<const Tensor*, const char*> cases[] = {
      {&bad, "block: weights.g"},
      {&bad2, "block: weights.g"},
      {&view1, "overlaps weights.g"},
      {&over_out, "out overlaps weights.g"}};
  for (const auto& [tensor, what] : cases) {
    for (int site = 0; site < 2; ++site) {
      models::BlockWeights w = f.gained();
      (site == 0 ? w.g1 : w.g2) = tensor;
      try {
        models::block(f.x, w, f.cos, f.sin, f.mask, kGH, kGKV, kGDh, kGFfn,
                      kEps, sc, out);
        FAIL() << "expected throw: " << what;
      } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find(what), std::string::npos)
            << e.what();
      }
      for (Dim i = 0; i < out.numel(); ++i) {
        ASSERT_EQ(static_cast<const float*>(out.data())[i], 3.0f);
      }
    }
  }
  models::BlockWeights w = f.weights();
  w.g2 = &bad;
  EXPECT_THROW(models::validate_block_weights(w, kGD, kGKvDim, kGFfn),
               std::invalid_argument);
}

}  // namespace
}  // namespace forge
