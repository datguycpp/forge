#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <forge/models/block.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "slice_view.hpp"

namespace forge::models {
namespace {

void require_f32_contiguous(const Tensor& t, const std::string& what) {
  if (t.dtype() != DType::F32) {
    throw std::invalid_argument("block: " + what + ": dtype is not F32");
  }
  if (!t.is_contiguous()) {
    throw std::invalid_argument("block: " + what +
                                ": tensor is not contiguous");
  }
}

void require_rank2(const Tensor& t, Dim r, Dim c, const std::string& what) {
  if (t.sizes().size() != 2 || t.sizes()[0] != r || t.sizes()[1] != c) {
    throw std::invalid_argument("block: " + what + ": shape mismatch");
  }
}

bool overlaps(const Tensor& a, const Tensor& b) {
  const auto a0 = reinterpret_cast<std::uintptr_t>(a.data());
  const auto b0 = reinterpret_cast<std::uintptr_t>(b.data());
  const auto a1 = a0 + static_cast<std::uintptr_t>(a.numel()) * sizeof(float);
  const auto b1 = b0 + static_cast<std::uintptr_t>(b.numel()) * sizeof(float);
  return a0 < b1 && b0 < a1;
}

// [S, H*d] row-major <-> head-major [H, S, d]: exact copies, zero arithmetic.
void scatter_to_heads(const float* src, Dim s, Dim h, Dim d, float* dst) {
  for (Dim i = 0; i < s; ++i) {
    for (Dim hh = 0; hh < h; ++hh) {
      std::copy_n(src + i * (h * d) + hh * d, d, dst + (hh * s + i) * d);
    }
  }
}

void scatter_from_heads(const float* src, Dim s, Dim h, Dim d, float* dst) {
  for (Dim i = 0; i < s; ++i) {
    for (Dim hh = 0; hh < h; ++hh) {
      std::copy_n(src + (hh * s + i) * d, d, dst + i * (h * d) + hh * d);
    }
  }
}

void check_weight(const Tensor& t, Dim rows, Dim cols, const char* name) {
  const std::string what = std::string("weights.") + name;
  require_f32_contiguous(t, what);
  require_rank2(t, rows, cols, what);
}

// Optional bias or gain: rank-1 F32 contiguous [width]; the caller checks
// nullptr.
void check_vector(const Tensor& t, Dim width, const char* name) {
  const std::string what = std::string("weights.") + name;
  require_f32_contiguous(t, what);
  if (t.sizes().size() != 1 || t.sizes()[0] != width) {
    throw std::invalid_argument("block: " + what + ": shape mismatch");
  }
}

// Row-wise bias add on a contiguous [rows, width] buffer: one F32 add per
// element, applied after the matmul has rounded its output (ADR 0008 §3).
// ops::add has no broadcasting (ADR 0002 §6), so the row add lives here. It is
// a plain add with no multiply, so no FMA contraction can cross the matmul
// boundary: the matmul result is already stored in `m`.
void add_bias_rows(float* m, Dim rows, Dim width, const float* bias) {
  for (Dim i = 0; i < rows; ++i) {
    float* row = m + i * width;
    for (Dim j = 0; j < width; ++j) {
      row[j] = row[j] + bias[j];
    }
  }
}

// Norm gain on a contiguous [rows, width] buffer, in place: one F32 multiply
// per element (ADR 0010). A lone multiply, so nothing can be fused into it.
void mul_gain_rows(float* m, Dim rows, Dim width, const float* gain) {
  for (Dim i = 0; i < rows; ++i) {
    float* row = m + i * width;
    for (Dim j = 0; j < width; ++j) {
      row[j] = row[j] * gain[j];
    }
  }
}

struct Member {
  const Tensor* t;
  const std::string* name;
  std::vector<Dim> shape;
};

}  // namespace

void validate_block_weights(const BlockWeights& weights, Dim d_model, Dim ffn) {
  validate_block_weights(weights, d_model, d_model, ffn);
}

void validate_block_weights(const BlockWeights& weights, Dim d_model,
                            Dim kv_dim, Dim ffn) {
  if (d_model <= 0 || kv_dim <= 0 || ffn <= 0) {
    throw std::invalid_argument("block: weights: geometry must be positive");
  }
  check_weight(weights.wq, d_model, d_model, "wq");
  check_weight(weights.wk, d_model, kv_dim, "wk");
  check_weight(weights.wv, d_model, kv_dim, "wv");
  check_weight(weights.wo, d_model, d_model, "wo");
  check_weight(weights.w_gate, d_model, ffn, "w_gate");
  check_weight(weights.w_up, d_model, ffn, "w_up");
  check_weight(weights.w_down, ffn, d_model, "w_down");
  if (weights.bq != nullptr) check_vector(*weights.bq, d_model, "bq");
  if (weights.bk != nullptr) check_vector(*weights.bk, kv_dim, "bk");
  if (weights.bv != nullptr) check_vector(*weights.bv, kv_dim, "bv");
  if (weights.g1 != nullptr) check_vector(*weights.g1, d_model, "g1");
  if (weights.g2 != nullptr) check_vector(*weights.g2, d_model, "g2");
}

void block(const Tensor& x_in, const BlockWeights& weights, const Tensor& cos,
           const Tensor& sin, const Tensor& mask, Dim heads, Dim d_head,
           Dim ffn, float eps, BlockScratch& scratch, Tensor& out) {
  block(x_in, weights, cos, sin, mask, heads, heads, d_head, ffn, eps, scratch,
        out);
}

void block(const Tensor& x_in, const BlockWeights& weights, const Tensor& cos,
           const Tensor& sin, const Tensor& mask, Dim heads, Dim kv_heads,
           Dim d_head, Dim ffn, float eps, BlockScratch& scratch, Tensor& out) {
  // --- block-level prelude (before any stage runs) -------------------------
  if (heads <= 0 || kv_heads <= 0 || d_head <= 0 || ffn <= 0) {
    throw std::invalid_argument(
        "block: heads, kv_heads, d_head, ffn must be positive");
  }
  if (heads % kv_heads != 0) {
    throw std::invalid_argument("block: heads must be a multiple of kv_heads");
  }
  if (d_head % 2 != 0) {
    throw std::invalid_argument("block: d_head must be even (rope half-split)");
  }
  if (!(eps > 0.0f) || !std::isfinite(eps)) {
    throw std::invalid_argument("block: eps must be finite and positive");
  }
  if (x_in.sizes().size() != 2) {
    throw std::invalid_argument("block: x_in must be rank 2 [S, d_model]");
  }
  const Dim s = x_in.sizes()[0];
  const Dim d_model = x_in.sizes()[1];
  if (s <= 0 || d_model <= 0) {
    throw std::invalid_argument("block: S and d_model must be positive");
  }
  if (d_model != heads * d_head) {
    throw std::invalid_argument("block: d_model must equal heads * d_head");
  }
  const Dim half = d_head / 2;

  require_f32_contiguous(x_in, "x_in");
  require_f32_contiguous(mask, "mask");
  require_rank2(mask, s, s, "mask");
  require_f32_contiguous(cos, "cos");
  require_rank2(cos, s, half, "cos");
  require_f32_contiguous(sin, "sin");
  require_rank2(sin, s, half, "sin");
  require_f32_contiguous(out, "out");
  require_rank2(out, s, d_model, "out");
  if (out.is_read_only()) {
    throw std::invalid_argument("block: out: tensor is read-only");
  }

  // Weights: the per-call shape/dtype/layout pass (cheap, O(1)); the
  // load-time home for the same checks is validate_block_weights().
  const Dim kv_dim = kv_heads * d_head;  // wk/wv column count
  validate_block_weights(weights, d_model, kv_dim, ffn);

  // Scratch sizing: every member against the geometry (allocate-once,
  // validate-per-call at block granularity).
  const std::string n_attn_qs = "scratch.attn.q_s";
  const std::string n_attn_kt = "scratch.attn.k_t";
  const std::string n_attn_sc = "scratch.attn.scores";
  const std::string n_attn_mk = "scratch.attn.masked";
  const std::string n_rope_x1 = "scratch.rope.x1c";
  const std::string n_rope_x2 = "scratch.rope.x2c";
  const std::string n_rope_t1 = "scratch.rope.t1";
  const std::string n_rope_t2 = "scratch.rope.t2";
  const std::string n_rope_t3 = "scratch.rope.t3";
  const std::string n_norm1 = "scratch.norm1";
  const std::string n_norm2 = "scratch.norm2";
  const std::string n_proj = "scratch.proj";
  const std::string n_q = "scratch.q";
  const std::string n_k = "scratch.k";
  const std::string n_v = "scratch.v";
  const std::string n_qr = "scratch.q_rope";
  const std::string n_kr = "scratch.k_rope";
  const std::string n_ao = "scratch.attn_out";
  const std::string n_am = "scratch.attn_merge";
  const std::string n_op = "scratch.o_proj";
  const std::string n_xr = "scratch.x_resid";
  const std::string n_mg = "scratch.mlp_gate";
  const std::string n_mu = "scratch.mlp_up";
  const std::string n_ma = "scratch.mlp_act";
  const std::string n_md = "scratch.mlp_down";
  const std::string n_xin = "x_in";
  const std::string n_mask = "mask";
  const std::string n_cos = "cos";
  const std::string n_sin = "sin";
  const std::string n_wq = "weights.wq";
  const std::string n_wk = "weights.wk";
  const std::string n_wv = "weights.wv";
  const std::string n_wo = "weights.wo";
  const std::string n_wg = "weights.w_gate";
  const std::string n_wu = "weights.w_up";
  const std::string n_wd = "weights.w_down";
  const std::string n_bq = "weights.bq";
  const std::string n_bk = "weights.bk";
  const std::string n_bv = "weights.bv";
  const std::string n_g1 = "weights.g1";
  const std::string n_g2 = "weights.g2";

  const std::vector<Member> members = {
      {&scratch.attn.q_s, &n_attn_qs, {s, d_head}},
      {&scratch.attn.k_t, &n_attn_kt, {d_head, s}},
      {&scratch.attn.scores, &n_attn_sc, {s, s}},
      {&scratch.attn.masked, &n_attn_mk, {s, s}},
      {&scratch.rope.x1c, &n_rope_x1, {s, half}},
      {&scratch.rope.x2c, &n_rope_x2, {s, half}},
      {&scratch.rope.t1, &n_rope_t1, {s, half}},
      {&scratch.rope.t2, &n_rope_t2, {s, half}},
      {&scratch.rope.t3, &n_rope_t3, {s, half}},
      {&scratch.norm1, &n_norm1, {s, d_model}},
      {&scratch.norm2, &n_norm2, {s, d_model}},
      {&scratch.proj, &n_proj, {s, d_model}},
      {&scratch.q, &n_q, {heads, s, d_head}},
      {&scratch.k, &n_k, {kv_heads, s, d_head}},
      {&scratch.v, &n_v, {kv_heads, s, d_head}},
      {&scratch.q_rope, &n_qr, {heads, s, d_head}},
      {&scratch.k_rope, &n_kr, {kv_heads, s, d_head}},
      {&scratch.attn_out, &n_ao, {heads, s, d_head}},
      {&scratch.attn_merge, &n_am, {s, d_model}},
      {&scratch.o_proj, &n_op, {s, d_model}},
      {&scratch.x_resid, &n_xr, {s, d_model}},
      {&scratch.mlp_gate, &n_mg, {s, ffn}},
      {&scratch.mlp_up, &n_mu, {s, ffn}},
      {&scratch.mlp_act, &n_ma, {s, ffn}},
      {&scratch.mlp_down, &n_md, {s, d_model}},
  };
  for (const Member& m : members) {
    require_f32_contiguous(*m.t, *m.name);
    if (m.t->sizes().size() != m.shape.size() ||
        !std::equal(m.t->sizes().begin(), m.t->sizes().end(),
                    m.shape.begin())) {
      throw std::invalid_argument("block: " + *m.name + ": shape mismatch");
    }
    if (m.t->is_read_only()) {
      throw std::invalid_argument("block: " + *m.name +
                                  ": tensor is read-only");
    }
  }

  // Disjointness: out + every scratch member against every input (weights
  // included) and pairwise among themselves.
  std::vector<std::pair<const Tensor*, const std::string*>> inputs = {
      {&x_in, &n_xin},        {&mask, &n_mask},        {&cos, &n_cos},
      {&sin, &n_sin},         {&weights.wq, &n_wq},    {&weights.wk, &n_wk},
      {&weights.wv, &n_wv},   {&weights.wo, &n_wo},    {&weights.w_gate, &n_wg},
      {&weights.w_up, &n_wu}, {&weights.w_down, &n_wd}};
  if (weights.bq != nullptr) inputs.emplace_back(weights.bq, &n_bq);
  if (weights.bk != nullptr) inputs.emplace_back(weights.bk, &n_bk);
  if (weights.bv != nullptr) inputs.emplace_back(weights.bv, &n_bv);
  if (weights.g1 != nullptr) inputs.emplace_back(weights.g1, &n_g1);
  if (weights.g2 != nullptr) inputs.emplace_back(weights.g2, &n_g2);
  for (std::size_t i = 0; i < members.size(); ++i) {
    const Tensor& owned = *members[i].t;
    const std::string& oname = *members[i].name;
    for (const auto& in : inputs) {
      if (overlaps(owned, *in.first)) {
        throw std::invalid_argument("block: " + oname + " overlaps " +
                                    *in.second);
      }
    }
    if (overlaps(out, owned)) {
      throw std::invalid_argument("block: out overlaps " + oname);
    }
    for (std::size_t j = i + 1; j < members.size(); ++j) {
      if (overlaps(owned, *members[j].t)) {
        throw std::invalid_argument("block: " + oname + " overlaps " +
                                    *members[j].name);
      }
    }
  }
  for (const auto& in : inputs) {
    if (overlaps(out, *in.first)) {
      throw std::invalid_argument("block: out overlaps " + *in.second);
    }
  }

  // --- the layer -----------------------------------------------------------
  ops::rmsnorm(x_in, scratch.norm1, eps);
  if (weights.g1 != nullptr) {
    mul_gain_rows(static_cast<float*>(scratch.norm1.data()), s, d_model,
                  static_cast<const float*>(weights.g1->data()));
  }

  // proj is rewritten per projection; the matmul output is a contiguous
  // [S, kv_dim] prefix view of proj's storage when kv_dim < d_model (the
  // GQA K/V projections; zero extra allocation). Data pointers are re-read
  // after each matmul.
  ops::matmul(scratch.norm1, weights.wq, scratch.proj);
  if (weights.bq != nullptr) {
    add_bias_rows(static_cast<float*>(scratch.proj.data()), s, d_model,
                  static_cast<const float*>(weights.bq->data()));
  }
  scatter_to_heads(static_cast<const float*>(scratch.proj.data()), s, heads,
                   d_head, static_cast<float*>(scratch.q.data()));
  Tensor kv_proj = Tensor::view(static_cast<float*>(scratch.proj.data()),
                                {s, kv_dim}, DType::F32, {kv_dim, 1});
  ops::matmul(scratch.norm1, weights.wk, kv_proj);
  if (weights.bk != nullptr) {
    add_bias_rows(static_cast<float*>(kv_proj.data()), s, kv_dim,
                  static_cast<const float*>(weights.bk->data()));
  }
  scatter_to_heads(static_cast<const float*>(kv_proj.data()), s, kv_heads,
                   d_head, static_cast<float*>(scratch.k.data()));
  ops::matmul(scratch.norm1, weights.wv, kv_proj);
  if (weights.bv != nullptr) {
    add_bias_rows(static_cast<float*>(kv_proj.data()), s, kv_dim,
                  static_cast<const float*>(weights.bv->data()));
  }
  scatter_to_heads(static_cast<const float*>(kv_proj.data()), s, kv_heads,
                   d_head, static_cast<float*>(scratch.v.data()));

  for (Dim h = 0; h < heads; ++h) {
    const Tensor q_h = detail::head_ro_view(scratch.q, h, s, d_head);
    Tensor q_rope_h = detail::head_rw_view(scratch.q_rope, h, s, d_head);
    ops::rope(q_h, cos, sin, scratch.rope, q_rope_h);
  }
  // Rope on k runs once per KV head (not per query head).
  for (Dim kv = 0; kv < kv_heads; ++kv) {
    const Tensor k_h = detail::head_ro_view(scratch.k, kv, s, d_head);
    Tensor k_rope_h = detail::head_rw_view(scratch.k_rope, kv, s, d_head);
    ops::rope(k_h, cos, sin, scratch.rope, k_rope_h);
  }

  attention(scratch.q_rope, scratch.k_rope, scratch.v, mask, scratch.attn,
            scratch.attn_out);

  scatter_from_heads(static_cast<const float*>(scratch.attn_out.data()), s,
                     heads, d_head,
                     static_cast<float*>(scratch.attn_merge.data()));
  ops::matmul(scratch.attn_merge, weights.wo, scratch.o_proj);
  ops::add(x_in, scratch.o_proj, scratch.x_resid);

  ops::rmsnorm(scratch.x_resid, scratch.norm2, eps);
  if (weights.g2 != nullptr) {
    mul_gain_rows(static_cast<float*>(scratch.norm2.data()), s, d_model,
                  static_cast<const float*>(weights.g2->data()));
  }
  ops::matmul(scratch.norm2, weights.w_gate, scratch.mlp_gate);
  ops::matmul(scratch.norm2, weights.w_up, scratch.mlp_up);
  ops::swiglu(scratch.mlp_gate, scratch.mlp_up, scratch.mlp_act);
  ops::matmul(scratch.mlp_act, weights.w_down, scratch.mlp_down);
  ops::add(scratch.x_resid, scratch.mlp_down, out);
}

}  // namespace forge::models
