// F-11: models-layer attention helper tests (ADR 0006). Structural and
// exact-value assertions: the composed reference in the test runs the same
// M1 ops in ADR 0006's pinned order, so the comparison is exact; the
// tolerance-row vectors are the separate staged pipeline batch.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <forge/models/attention.hpp>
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

// Additive causal mask [S, S]: 0 on and below the diagonal, -inf above.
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

models::AttentionScratch make_scratch(Dim s, Dim d) {
  return models::AttentionScratch{
      Tensor::empty({s, d}, DType::F32), Tensor::empty({d, s}, DType::F32),
      Tensor::empty({s, s}, DType::F32), Tensor::empty({s, s}, DType::F32)};
}

// Deterministic small distinct values in [-1, 1].
std::vector<float> pattern(std::size_t n, int seed) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) {
    v[i] =
        static_cast<float>(((static_cast<int>(i) * 7 + seed) % 19) - 9) / 16.0f;
  }
  return v;
}

constexpr Dim kH = 2;
constexpr Dim kS = 4;
constexpr Dim kD = 4;

struct AttentionFixture {
  Tensor q;
  Tensor k;
  Tensor v;
  Tensor mask;
  models::AttentionScratch scratch;
  Tensor out;

  AttentionFixture()
      : q(make_f32({kH, kS, kD}, pattern(kH * kS * kD, 1))),
        k(make_f32({kH, kS, kD}, pattern(kH * kS * kD, 3))),
        v(make_f32({kH, kS, kD}, pattern(kH * kS * kD, 5))),
        mask(make_causal_mask(kS)),
        scratch(make_scratch(kS, kD)),
        out(Tensor::empty({kH, kS, kD}, DType::F32)) {}
};

TEST(Attention, MatchesComposedChainExactly) {
  AttentionFixture f;
  models::attention(f.q, f.k, f.v, f.mask, f.scratch, f.out);

  // Composed reference: the same ops in ADR 0006 §1.5's pinned order.
  Tensor want = Tensor::empty({kH, kS, kD}, DType::F32);
  Tensor q_s = Tensor::empty({kS, kD}, DType::F32);
  Tensor k_t = Tensor::empty({kD, kS}, DType::F32);
  Tensor scores = Tensor::empty({kS, kS}, DType::F32);
  Tensor masked = Tensor::empty({kS, kS}, DType::F32);
  const float alpha = 1.0f / std::sqrt(static_cast<float>(kD));
  const float* qb = static_cast<const float*>(f.q.data());
  const float* kb = static_cast<const float*>(f.k.data());
  const float* vb = static_cast<const float*>(f.v.data());
  float* wb = static_cast<float*>(want.data());
  for (Dim h = 0; h < kH; ++h) {
    const Tensor q_h =
        Tensor::view(qb + h * kS * kD, {kS, kD}, DType::F32, {kD, 1});
    const Tensor k_h =
        Tensor::view(kb + h * kS * kD, {kS, kD}, DType::F32, {kD, 1});
    const Tensor v_h =
        Tensor::view(vb + h * kS * kD, {kS, kD}, DType::F32, {kD, 1});
    Tensor out_h =
        Tensor::view(wb + h * kS * kD, {kS, kD}, DType::F32, {kD, 1});
    ops::scale(q_h, alpha, q_s);
    for (Dim r = 0; r < kS; ++r) {
      for (Dim c = 0; c < kD; ++c) {
        static_cast<float*>(k_t.data())[c * kS + r] =
            static_cast<const float*>(k_h.data())[r * kD + c];
      }
    }
    ops::matmul(q_s, k_t, scores);
    ops::add(scores, f.mask, masked);
    ops::softmax(masked, scores);
    ops::matmul(scores, v_h, out_h);
  }
  EXPECT_EQ(read_back(f.out), read_back(want));
  EXPECT_EQ(std::memcmp(f.out.data(), want.data(),
                        static_cast<std::size_t>(kH * kS * kD) * 4),
            0);
}

TEST(Attention, RowZeroIsExactOneHotInP) {
  AttentionFixture f;
  models::attention(f.q, f.k, f.v, f.mask, f.scratch, f.out);
  // scratch.scores holds P after the call (the softmax output buffer).
  // Causal row 0 has one allowed position: p[0] = exp(0)/1 = 1 exactly.
  const float* p = static_cast<const float*>(f.scratch.scores.data());
  EXPECT_EQ(p[0], 1.0f);
  for (Dim j = 1; j < kS; ++j) {
    EXPECT_EQ(p[j], 0.0f);
  }
}

TEST(Attention, MaskedPositionsAreExactZero) {
  AttentionFixture f;
  models::attention(f.q, f.k, f.v, f.mask, f.scratch, f.out);
  const float* p = static_cast<const float*>(f.scratch.scores.data());
  for (Dim i = 0; i < kS; ++i) {
    for (Dim j = i + 1; j < kS; ++j) {
      EXPECT_EQ(p[i * kS + j], 0.0f);
    }
  }
}

TEST(Attention, SingleTokenReturnsV) {
  Tensor q = make_f32({1, 1, 2}, {0.5f, -1.0f});
  Tensor k = make_f32({1, 1, 2}, {2.0f, 3.0f});
  Tensor v = make_f32({1, 1, 2}, {1.25f, -0.5f});
  Tensor mask = make_f32({1, 1}, {0.0f});
  models::AttentionScratch scratch = make_scratch(1, 2);
  Tensor out = Tensor::empty({1, 1, 2}, DType::F32);
  models::attention(q, k, v, mask, scratch, out);
  // P = [[1]] exactly, so out = 1 * v bit-exactly.
  EXPECT_EQ(read_back(out), read_back(v));
}

// --- out-contract class ------------------------------------------------------

TEST(Attention, WrongOutShapeThrows) {
  AttentionFixture f;
  Tensor bad = Tensor::empty({kH, kS, kD + 1}, DType::F32);
  EXPECT_THROW(models::attention(f.q, f.k, f.v, f.mask, f.scratch, bad),
               std::invalid_argument);
}

TEST(Attention, NonContiguousInputThrows) {
  AttentionFixture f;
  float buf[8] = {};
  Tensor q_bad = Tensor::view(buf, {1, 2, 4}, DType::F32, {8, 4, 1});
  EXPECT_THROW(models::attention(q_bad, f.k, f.v, f.mask, f.scratch, f.out),
               std::invalid_argument);
}

TEST(Attention, ReadOnlyOutThrows) {
  AttentionFixture f;
  static const float ro[32] = {};
  Tensor out_ro = Tensor::view(ro, {kH, kS, kD}, DType::F32);
  EXPECT_THROW(models::attention(f.q, f.k, f.v, f.mask, f.scratch, out_ro),
               std::invalid_argument);
}

TEST(Attention, AliasedOutThrows) {
  AttentionFixture f;
  EXPECT_THROW(models::attention(f.q, f.k, f.v, f.mask, f.scratch, f.q),
               std::invalid_argument);
}

TEST(Attention, ScratchWrongShapeThrows) {
  AttentionFixture f;
  f.scratch.k_t = Tensor::empty({kS + 1, kD}, DType::F32);  // not [d, S]
  EXPECT_THROW(models::attention(f.q, f.k, f.v, f.mask, f.scratch, f.out),
               std::invalid_argument);
}

TEST(Attention, ScratchOverlappingInputThrows) {
  AttentionFixture f;
  f.scratch.q_s = f.q;  // shares q's storage
  EXPECT_THROW(models::attention(f.q, f.k, f.v, f.mask, f.scratch, f.out),
               std::invalid_argument);
}

TEST(Attention, ThrowLeavesOutUnchanged) {
  AttentionFixture f;
  const float sentinel = 123.456f;
  auto* p = static_cast<float*>(f.out.data());
  for (Dim i = 0; i < f.out.numel(); ++i) p[i] = sentinel;
  Tensor bad_mask = make_f32({kS, kS - 1}, std::vector<float>(kS * (kS - 1)));
  EXPECT_THROW(models::attention(f.q, f.k, f.v, bad_mask, f.scratch, f.out),
               std::invalid_argument);
  for (Dim i = 0; i < f.out.numel(); ++i) {
    EXPECT_EQ(p[i], sentinel);
  }
}

// --- grouped-query attention (ADR 0008 §2) -----------------------------------

// Head-major [H, S, d] KV tensor with KV heads, filled with a distinct
// pattern per head so a wrong KV mapping cannot pass by coincidence.
Tensor make_kv(Dim kv, Dim s, Dim d, int seed) {
  return make_f32({kv, s, d},
                  pattern(static_cast<std::size_t>(kv * s * d), seed));
}

// Composed reference for one query head: the ADR 0006 §1.5 chain on the
// given KV head's k and v, written into out_h (the same ops, same order).
void composed_head(const Tensor& q, const Tensor& k, const Tensor& v,
                   const Tensor& mask, Dim h, Dim kv_h, Dim s, Dim d,
                   Tensor& out) {
  const float alpha = 1.0f / std::sqrt(static_cast<float>(d));
  Tensor q_s = Tensor::empty({s, d}, DType::F32);
  Tensor k_t = Tensor::empty({d, s}, DType::F32);
  Tensor scores = Tensor::empty({s, s}, DType::F32);
  Tensor masked = Tensor::empty({s, s}, DType::F32);
  const auto* qb = static_cast<const float*>(q.data());
  const auto* kb = static_cast<const float*>(k.data());
  const auto* vb = static_cast<const float*>(v.data());
  const Tensor q_h = Tensor::view(qb + h * s * d, {s, d}, DType::F32, {d, 1});
  const Tensor k_h =
      Tensor::view(kb + kv_h * s * d, {s, d}, DType::F32, {d, 1});
  const Tensor v_h =
      Tensor::view(vb + kv_h * s * d, {s, d}, DType::F32, {d, 1});
  Tensor out_h = Tensor::view(static_cast<float*>(out.data()) + h * s * d,
                              {s, d}, DType::F32, {d, 1});
  ops::scale(q_h, alpha, q_s);
  for (Dim r = 0; r < s; ++r) {
    for (Dim c = 0; c < d; ++c) {
      static_cast<float*>(k_t.data())[c * s + r] =
          static_cast<const float*>(k_h.data())[r * d + c];
    }
  }
  ops::matmul(q_s, k_t, scores);
  ops::add(scores, mask, masked);
  ops::softmax(masked, scores);
  ops::matmul(scores, v_h, out_h);
}

TEST(AttentionGqa, MatchesPerGroupComposedChainExactly) {
  // H = 6, KV = 3: query heads 0,1 read KV 0; 2,3 read KV 1; 4,5 read KV 2.
  // S, H, KV, D and H/KV are pairwise distinct (5, 6, 3, 4, 2).
  const Dim H = 6, KV = 3, S = 5, D = 4;
  Tensor q = make_f32({H, S, D}, pattern(H * S * D, 1));
  Tensor k = make_kv(KV, S, D, 3);
  Tensor v = make_kv(KV, S, D, 5);
  Tensor mask = make_causal_mask(S);
  models::AttentionScratch scratch = make_scratch(S, D);
  Tensor out = Tensor::empty({H, S, D}, DType::F32);
  models::attention(q, k, v, mask, scratch, out);

  Tensor want = Tensor::empty({H, S, D}, DType::F32);
  for (Dim h = 0; h < H; ++h) {
    composed_head(q, k, v, mask, h, h / (H / KV), S, D, want);
  }
  EXPECT_EQ(std::memcmp(out.data(), want.data(),
                        static_cast<std::size_t>(H * S * D) * 4),
            0);
}

TEST(AttentionGqa, ScratchKtHoldsLastGroupsTranspose) {
  // S, H, KV, D and H/KV are pairwise distinct (5, 6, 2, 4, 3).
  const Dim H = 6, KV = 2, S = 5, D = 4;
  Tensor q = make_f32({H, S, D}, pattern(H * S * D, 2));
  Tensor k = make_kv(KV, S, D, 4);
  Tensor v = make_kv(KV, S, D, 6);
  models::AttentionScratch scratch = make_scratch(S, D);
  Tensor out = Tensor::empty({H, S, D}, DType::F32);
  models::attention(q, k, v, make_causal_mask(S), scratch, out);
  // The last head (5) reads KV head 1; k_t must hold that head's k^T.
  const auto* kb = static_cast<const float*>(k.data()) + 1 * S * D;
  const auto* kt = static_cast<const float*>(scratch.k_t.data());
  for (Dim r = 0; r < S; ++r) {
    for (Dim c = 0; c < D; ++c) {
      EXPECT_EQ(kt[c * S + r], kb[r * D + c]);
    }
  }
}

TEST(AttentionGqa, KvHeadCountMustDivideQueryHeads) {
  Tensor q = make_f32({3, 2, 2}, pattern(12, 1));
  Tensor k = make_kv(2, 2, 2, 3);  // 2 does not divide 3
  Tensor v = make_kv(2, 2, 2, 5);
  models::AttentionScratch scratch = make_scratch(2, 2);
  Tensor out = Tensor::empty({3, 2, 2}, DType::F32);
  try {
    models::attention(q, k, v, make_causal_mask(2), scratch, out);
    FAIL() << "expected throw";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("attention:"), std::string::npos);
  }
}

TEST(AttentionGqa, ZeroKvHeadsThrows) {
  Tensor q = make_f32({2, 2, 2}, pattern(8, 1));
  Tensor k = Tensor::empty({0, 2, 2}, DType::F32);
  Tensor v = Tensor::empty({0, 2, 2}, DType::F32);
  models::AttentionScratch scratch = make_scratch(2, 2);
  Tensor out = Tensor::empty({2, 2, 2}, DType::F32);
  EXPECT_THROW(models::attention(q, k, v, make_causal_mask(2), scratch, out),
               std::invalid_argument);
}

TEST(AttentionGqa, ValueHeadCountMismatchThrows) {
  Tensor q = make_f32({4, 2, 2}, pattern(16, 1));
  Tensor k = make_kv(2, 2, 2, 3);
  Tensor v = make_kv(4, 2, 2, 5);  // v must carry the same KV count as k
  models::AttentionScratch scratch = make_scratch(2, 2);
  Tensor out = Tensor::empty({4, 2, 2}, DType::F32);
  EXPECT_THROW(models::attention(q, k, v, make_causal_mask(2), scratch, out),
               std::invalid_argument);
}

TEST(AttentionGqa, ThrowLeavesOutUnchanged) {
  Tensor q = make_f32({4, 2, 2}, pattern(16, 1));
  Tensor k = make_kv(3, 2, 2, 3);  // 3 does not divide 4
  Tensor v = make_kv(3, 2, 2, 5);
  models::AttentionScratch scratch = make_scratch(2, 2);
  Tensor out = Tensor::empty({4, 2, 2}, DType::F32);
  const float sentinel = -3.25f;
  auto* p = static_cast<float*>(out.data());
  for (Dim i = 0; i < out.numel(); ++i) p[i] = sentinel;
  EXPECT_THROW(models::attention(q, k, v, make_causal_mask(2), scratch, out),
               std::invalid_argument);
  for (Dim i = 0; i < out.numel(); ++i) EXPECT_EQ(p[i], sentinel);
}

}  // namespace
}  // namespace forge
