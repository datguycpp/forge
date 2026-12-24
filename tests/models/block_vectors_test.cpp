// F-13: block_pipeline vector runner (ADR 0008 §5, ADR 0006 §2).
//
// Lives in forge_models_tests because it drives the real models::block(),
// which forge_core_tests does not link. The core AllHermeticVectors loop
// skips exactly the ops listed in kModelsRunnerOps; this runner must find
// every expected file, so a missing file fails here instead of passing
// silently.
//
// Two protocols, neither of which compares a block checkpoint against a file
// reference through upstream drift:
//
//  stage-fed (values, tolerance rows): every stage's F32 input bits are
//    carried in the file as "l{L}.s.<stage>" inputs, and each stage's F64
//    reference is computed from exactly those bits. The runner runs each stage
//    op on the carried bits and scores it under that stage's own row. A
//    correct kernel within its rows cannot fail here, however the upstream
//    stages round.
//
//  composed (wiring, bitwise): models::block() runs for real on the layer
//    input (layer 0: the file's x; layer l: the previous block's out, which
//    is checked bitwise against the runner's own chain). Every block
//    checkpoint is recomputed with the same ops from the block's own consumed
//    bits and the file's named weights, biases, cos/sin, mask and eps. Any
//    wiring difference is a bitwise difference, so no tolerance is involved.
//
// Set FORGE_BLOCK_RATIO_REPORT=1 to print the per-checkpoint worst |d|/bound
// ratio of the stage-fed checks (the drift table of ADR 0008 §3).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <forge/models/block.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "fixtures.hpp"
#include "vector_reader.hpp"

namespace forge::testing {
namespace {

#ifndef FORGE_VECTORS_DIR
#error "FORGE_VECTORS_DIR compile definition missing"
#endif

const std::filesystem::path kVectorsDir = FORGE_VECTORS_DIR;

// Cases this runner must see (ADR 0008 §3). Adding a block case means adding
// its name here as well as the generator entry.
const char* const kExpectedCases[] = {
    "block_pipeline_small",
    "block_pipeline_qwen_like",
};

bool ratio_report_enabled() {
  const char* v = std::getenv("FORGE_BLOCK_RATIO_REPORT");
  return v != nullptr && *v != '\0' && *v != '0';
}

// Deterministic finite garbage: an unwritten element fails by magnitude.
void fill_garbage(Tensor& t) {
  auto rng = seeded_rng(0xC0FFEE);
  std::uniform_real_distribution<float> dist(-1000.0f, 1000.0f);
  auto* p = static_cast<float*>(t.data());
  for (Dim i = 0; i < t.numel(); ++i) p[i] = dist(rng);
}

Tensor scratch_t(std::vector<Dim> sizes) {
  Tensor t = Tensor::empty(std::move(sizes), DType::F32);
  fill_garbage(t);
  return t;
}

models::BlockScratch make_block_scratch(Dim S, Dim d, Dim H, Dim KV, Dim dh,
                                        Dim ffn) {
  const Dim half = dh / 2;
  return models::BlockScratch{
      models::AttentionScratch{scratch_t({S, dh}), scratch_t({dh, S}),
                               scratch_t({S, S}), scratch_t({S, S})},
      ops::RopeScratch{scratch_t({S, half}), scratch_t({S, half}),
                       scratch_t({S, half}), scratch_t({S, half}),
                       scratch_t({S, half})},
      scratch_t({S, d}),       // norm1
      scratch_t({S, d}),       // norm2
      scratch_t({S, d}),       // proj
      scratch_t({H, S, dh}),   // q
      scratch_t({KV, S, dh}),  // k
      scratch_t({KV, S, dh}),  // v
      scratch_t({H, S, dh}),   // q_rope
      scratch_t({KV, S, dh}),  // k_rope
      scratch_t({H, S, dh}),   // attn_out
      scratch_t({S, d}),       // attn_merge
      scratch_t({S, d}),       // o_proj
      scratch_t({S, d}),       // x_resid
      scratch_t({S, ffn}),     // mlp_gate
      scratch_t({S, ffn}),     // mlp_up
      scratch_t({S, ffn}),     // mlp_act
      scratch_t({S, d}),       // mlp_down
  };
}

ops::RopeScratch make_rope_scratch(Dim S, Dim dh) {
  const Dim half = dh / 2;
  return ops::RopeScratch{scratch_t({S, half}), scratch_t({S, half}),
                          scratch_t({S, half}), scratch_t({S, half}),
                          scratch_t({S, half})};
}

// Writable / read-only [rows, cols] slice of head h of a contiguous
// [H, rows, cols] tensor.
Tensor head_rw(Tensor& t, Dim h, Dim rows, Dim cols) {
  return Tensor::view(
      static_cast<void*>(static_cast<float*>(t.data()) + h * rows * cols),
      std::vector<Dim>{rows, cols}, DType::F32, std::vector<Dim>{cols, 1});
}

Tensor head_ro(const Tensor& t, Dim h, Dim rows, Dim cols) {
  return Tensor::view(
      static_cast<const void*>(static_cast<const float*>(t.data()) +
                               h * rows * cols),
      std::vector<Dim>{rows, cols}, DType::F32, std::vector<Dim>{cols, 1});
}

// Exact layout copies (zero arithmetic). [S, heads*dh] -> [heads, S, dh].
Tensor scatter_heads(const Tensor& rows, Dim heads, Dim dh) {
  const Dim S = rows.sizes()[0];
  Tensor out = Tensor::empty({heads, S, dh}, DType::F32);
  const auto* src = static_cast<const float*>(rows.data());
  auto* dst = static_cast<float*>(out.data());
  for (Dim i = 0; i < S; ++i)
    for (Dim h = 0; h < heads; ++h)
      std::memcpy(dst + (h * S + i) * dh, src + i * heads * dh + h * dh,
                  static_cast<std::size_t>(dh) * sizeof(float));
  return out;
}

// [heads, S, dh] -> [S, heads*dh].
Tensor merge_heads(const Tensor& hm) {
  const Dim heads = hm.sizes()[0], S = hm.sizes()[1], dh = hm.sizes()[2];
  Tensor out = Tensor::empty({S, heads * dh}, DType::F32);
  const auto* src = static_cast<const float*>(hm.data());
  auto* dst = static_cast<float*>(out.data());
  for (Dim i = 0; i < S; ++i)
    for (Dim h = 0; h < heads; ++h)
      std::memcpy(dst + i * heads * dh + h * dh, src + (h * S + i) * dh,
                  static_cast<std::size_t>(dh) * sizeof(float));
  return out;
}

// Transposed copy of head h of a [H, rows, cols] tensor: [cols, rows].
Tensor transposed_head(const Tensor& t, Dim h, Dim rows, Dim cols) {
  Tensor out = Tensor::empty({cols, rows}, DType::F32);
  const auto* src = static_cast<const float*>(t.data()) + h * rows * cols;
  auto* dst = static_cast<float*>(out.data());
  for (Dim r = 0; r < rows; ++r)
    for (Dim c = 0; c < cols; ++c) dst[c * rows + r] = src[r * cols + c];
  return out;
}

// Row bias as ops: the bias is expanded to [rows, width] and added with
// ops::add (the runner never shares the block's row-add loop).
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

// Worst |d|/bound over the finite elements of one checkpoint, from the row's
// own constants (ADR 0003 §2). Identity (non-finite) pairs are excluded, as
// the criterion excludes them.
double worst_ratio(const Tensor& got, std::span<const double> want,
                   const ToleranceRow& row) {
  const auto* p = static_cast<const float*>(got.data());
  double scale = 0.0;
  for (double w : want) {
    if (std::isfinite(w)) scale = std::max(scale, std::abs(w));
  }
  const double atol = row.atol_scale * scale;
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double g = static_cast<double>(p[i]);
    if (!std::isfinite(g) || !std::isfinite(want[i])) continue;
    const double bound = atol + row.rtol * std::abs(want[i]);
    const double d = std::abs(g - want[i]);
    const double r =
        bound > 0.0 ? d / bound
                    : (d > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
    worst = std::max(worst, r);
  }
  return worst;
}

// The file name of the case being run, for the ratio report.
std::string g_case_name;  // set per file by the test driver

// One stage-fed checkpoint: the stage's row decides the verdict.
void stage_checkpoint(const std::string& label, const Tensor& got,
                      std::span<const double> want, const ToleranceRow& row) {
  expect_close(label.c_str(), got, want, row);
  if (ratio_report_enabled()) {
    std::printf("RATIO %s %s row=%s ratio=%.6g\n", g_case_name.c_str(),
                label.c_str(), row.name, worst_ratio(got, want, row));
  }
}

// One composed (wiring) checkpoint: bitwise equality with the recomputation
// from the block's own consumed bits. No tolerance, no ratio.
void expect_bitwise(const std::string& label, const Tensor& got,
                    const Tensor& want) {
  const auto gs = got.sizes();
  const auto ws = want.sizes();
  if (!std::equal(gs.begin(), gs.end(), ws.begin(), ws.end())) {
    ADD_FAILURE() << label << ": shape mismatch";
    return;
  }
  const auto* g = static_cast<const float*>(got.data());
  const auto* w = static_cast<const float*>(want.data());
  for (Dim i = 0; i < got.numel(); ++i) {
    if (std::memcmp(g + i, w + i, sizeof(float)) != 0) {
      ADD_FAILURE() << label << " not bitwise equal to the composed "
                    << "recomputation at flat index " << i << ": " << g[i]
                    << " vs " << w[i];
      return;
    }
  }
}

// The file's references, keyed by stage name ("l0.q", "l1.out", ...). The
// reader hands out spans over aligned storage it owns (vector_reader.hpp).
struct Refs {
  std::map<std::string, std::span<const double>> by_name;
  std::span<const double> get(const std::string& name) const {
    const auto it = by_name.find(name);
    if (it == by_name.end()) {
      ADD_FAILURE() << "vector file has no reference named " << name;
      return {};
    }
    return it->second;
  }
};

void run_block_pipeline(const VectorFile& vf) {
  // Inputs and references by block name ("in:" / "ref:" prefixes).
  std::map<std::string, Tensor> in;
  Refs refs;
  std::size_t ref_index = 0;
  for (std::size_t i = 0; i < vf.block_count(); ++i) {
    const TensorBlock& b = vf.block(i);
    if (b.kind == 0) {
      const std::optional<Tensor>& v = vf.input_view(i);
      if (!v) {
        ADD_FAILURE() << "block pipeline input is 0-element: " << b.name;
        return;
      }
      in.emplace(b.name.substr(3), *v);
    } else {
      refs.by_name.emplace(b.name.substr(4), vf.reference(ref_index++));
    }
  }
  auto need = [&](const std::string& name) -> const Tensor& {
    const auto it = in.find(name);
    if (it == in.end()) throw std::runtime_error("missing input " + name);
    return it->second;
  };

  // Geometry from the file's exact-integer geom input and the shapes.
  const auto* geom = static_cast<const float*>(need("geom").data());
  const Dim H = static_cast<Dim>(geom[0]);
  const Dim KV = static_cast<Dim>(geom[1]);
  const Dim dh = static_cast<Dim>(geom[2]);
  const Dim S = need("x").sizes()[0];
  const Dim d = need("x").sizes()[1];
  const Dim ffn = need("l0.w_gate").sizes()[1];
  const float eps = static_cast<const float*>(need("eps").data())[0];
  const Tensor& cos = need("cos");
  const Tensor& sin = need("sin");
  const Tensor& mask = need("mask");
  Dim layers = 0;
  while (in.count("l" + std::to_string(layers) + ".wq") != 0) ++layers;
  ASSERT_GE(layers, 2) << "block pipeline needs more than one layer";
  ASSERT_EQ(H % KV, 0) << "vector geometry: kv_heads must divide heads";
  ASSERT_EQ(d, H * dh) << "vector geometry: d_model must be heads * d_head";
  const Dim group =
      H / KV;  // query head h reads KV head h / group (ADR 0008 §2)

  const ToleranceRow& row_elem = row_by_name("elementwise");
  const ToleranceRow& row_mm = row_by_name("matmul");
  const ToleranceRow& row_rms = row_by_name("rmsnorm");
  const ToleranceRow& row_rope = row_by_name("rope");
  const ToleranceRow& row_mask = row_by_name("mask_stage");
  const ToleranceRow& row_msm = row_by_name("masked_softmax");
  const ToleranceRow& row_swi = row_by_name("swiglu");
  const float alpha = 1.0f / std::sqrt(static_cast<float>(dh));  // ADR 0006

  models::BlockScratch sc = make_block_scratch(S, d, H, KV, dh, ffn);
  // The previous layer's block out; layer 0 reads the file's x instead, so
  // this initial value is never read.
  Tensor x_prev = need("x");
  for (Dim layer = 0; layer < layers; ++layer) {
    const std::string p = "l" + std::to_string(layer) + ".";
    SCOPED_TRACE("layer " + std::to_string(layer));
    const bool biased = in.count(p + "bq") != 0;
    const Tensor& x_l = layer == 0 ? need("x") : x_prev;

    // ---- stage-fed: every stage op on the file's carried F32 bits ----------
    {
      const Tensor& s_x = need(p + "s.x");
      Tensor n1 = scratch_t({S, d});
      ops::rmsnorm(s_x, n1, eps);
      stage_checkpoint("stage " + p + "norm1", n1, refs.get(p + "norm1"),
                       row_rms);

      // Projections: the matmul (and, if biased, the bias add on the carried
      // pre-bias bits) and the head scatter (exact).
      const Tensor& s_n1 = need(p + "s.n1");
      auto project = [&](const char* tag, const char* wname, Dim heads) {
        const Dim width = heads * dh;
        const std::string w_key = p + wname;
        const std::string b_key = p + "b" + std::string(1, tag[0]);
        Tensor rows = Tensor::empty({S, width}, DType::F32);
        if (biased) {
          Tensor pre = scratch_t({S, width});
          ops::matmul(s_n1, need(w_key), pre);
          stage_checkpoint("stage " + p + tag + "_pre", pre,
                           refs.get(p + tag + "_pre"), row_mm);
          rows = add_row_bias(need(p + "s." + tag + "_pre"), need(b_key));
        } else {
          ops::matmul(s_n1, need(w_key), rows);
        }
        const Tensor hm = scatter_heads(rows, heads, dh);
        stage_checkpoint("stage " + p + tag, hm, refs.get(p + tag),
                         biased ? row_elem : row_mm);
      };
      project("q", "wq", H);
      project("k", "wk", KV);
      project("v", "wv", KV);

      // RoPE on the carried post-bias q and k (head-major).
      ops::RopeScratch rs = make_rope_scratch(S, dh);
      Tensor q_rope = scratch_t({H, S, dh});
      const Tensor& s_q = need(p + "s.q");
      for (Dim h = 0; h < H; ++h) {
        Tensor dst = head_rw(q_rope, h, S, dh);
        ops::rope(head_ro(s_q, h, S, dh), cos, sin, rs, dst);
      }
      stage_checkpoint("stage " + p + "q_rope", q_rope, refs.get(p + "q_rope"),
                       row_rope);
      Tensor k_rope = scratch_t({KV, S, dh});
      const Tensor& s_k = need(p + "s.k");
      for (Dim h = 0; h < KV; ++h) {
        Tensor dst = head_rw(k_rope, h, S, dh);
        ops::rope(head_ro(s_k, h, S, dh), cos, sin, rs, dst);
      }
      stage_checkpoint("stage " + p + "k_rope", k_rope, refs.get(p + "k_rope"),
                       row_rope);

      // Attention, every head, each stage on its carried inputs.
      Tensor q_s = scratch_t({H, S, dh});
      Tensor scores = scratch_t({H, S, S});
      Tensor masked = scratch_t({H, S, S});
      Tensor probs = scratch_t({H, S, S});
      Tensor attn_out = scratch_t({H, S, dh});
      const Tensor& s_qr = need(p + "s.q_rope");
      const Tensor& s_qs = need(p + "s.q_s");
      const Tensor& s_kr = need(p + "s.k_rope");
      const Tensor& s_sc = need(p + "s.scores");
      const Tensor& s_ms = need(p + "s.masked");
      const Tensor& s_p = need(p + "s.p");
      const Tensor& s_v = need(p + "s.v");
      for (Dim h = 0; h < H; ++h) {
        Tensor qs_h = head_rw(q_s, h, S, dh);
        ops::scale(head_ro(s_qr, h, S, dh), alpha, qs_h);
      }
      stage_checkpoint("stage " + p + "q_s", q_s, refs.get(p + "q_s"),
                       row_elem);
      for (Dim h = 0; h < H; ++h) {
        const Dim kv = h / group;
        Tensor sc_h = head_rw(scores, h, S, S);
        const Tensor k_t = transposed_head(s_kr, kv, S, dh);
        ops::matmul(head_ro(s_qs, h, S, dh), k_t, sc_h);
      }
      stage_checkpoint("stage " + p + "scores", scores, refs.get(p + "scores"),
                       row_mm);
      for (Dim h = 0; h < H; ++h) {
        Tensor ms_h = head_rw(masked, h, S, S);
        ops::add(head_ro(s_sc, h, S, S), mask, ms_h);
      }
      stage_checkpoint("stage " + p + "masked", masked, refs.get(p + "masked"),
                       row_mask);
      for (Dim h = 0; h < H; ++h) {
        Tensor pr_h = head_rw(probs, h, S, S);
        ops::softmax(head_ro(s_ms, h, S, S), pr_h);
      }
      stage_checkpoint("stage " + p + "p", probs, refs.get(p + "p"), row_msm);
      for (Dim h = 0; h < H; ++h) {
        const Dim kv = h / group;
        Tensor ao_h = head_rw(attn_out, h, S, dh);
        ops::matmul(head_ro(s_p, h, S, S), head_ro(s_v, kv, S, dh), ao_h);
      }
      stage_checkpoint("stage " + p + "attn_out", attn_out,
                       refs.get(p + "attn_out"), row_mm);

      const Tensor attn_merge = merge_heads(need(p + "s.attn_out"));
      stage_checkpoint("stage " + p + "attn_merge", attn_merge,
                       refs.get(p + "attn_merge"), row_elem);
      Tensor o_proj = scratch_t({S, d});
      ops::matmul(need(p + "s.attn_merge"), need(p + "wo"), o_proj);
      stage_checkpoint("stage " + p + "o_proj", o_proj, refs.get(p + "o_proj"),
                       row_mm);
      Tensor x_resid = scratch_t({S, d});
      ops::add(need(p + "s.x"), need(p + "s.o_proj"), x_resid);
      stage_checkpoint("stage " + p + "x_resid", x_resid,
                       refs.get(p + "x_resid"), row_elem);
      Tensor norm2 = scratch_t({S, d});
      ops::rmsnorm(need(p + "s.x_resid"), norm2, eps);
      stage_checkpoint("stage " + p + "norm2", norm2, refs.get(p + "norm2"),
                       row_rms);
      Tensor mlp_gate = scratch_t({S, ffn});
      ops::matmul(need(p + "s.norm2"), need(p + "w_gate"), mlp_gate);
      stage_checkpoint("stage " + p + "mlp_gate", mlp_gate,
                       refs.get(p + "mlp_gate"), row_mm);
      Tensor mlp_up = scratch_t({S, ffn});
      ops::matmul(need(p + "s.norm2"), need(p + "w_up"), mlp_up);
      stage_checkpoint("stage " + p + "mlp_up", mlp_up, refs.get(p + "mlp_up"),
                       row_mm);
      Tensor mlp_act = scratch_t({S, ffn});
      ops::swiglu(need(p + "s.mlp_gate"), need(p + "s.mlp_up"), mlp_act);
      stage_checkpoint("stage " + p + "mlp_act", mlp_act,
                       refs.get(p + "mlp_act"), row_swi);
      Tensor mlp_down = scratch_t({S, d});
      ops::matmul(need(p + "s.mlp_act"), need(p + "w_down"), mlp_down);
      stage_checkpoint("stage " + p + "mlp_down", mlp_down,
                       refs.get(p + "mlp_down"), row_mm);
      Tensor out_s = scratch_t({S, d});
      ops::add(need(p + "s.x_resid"), need(p + "s.mlp_down"), out_s);
      stage_checkpoint("stage " + p + "out", out_s, refs.get(p + "out"),
                       row_elem);
    }

    // ---- composed: the real block, checked bitwise against recomputation --
    models::BlockWeights w{
        need(p + "wq"),     need(p + "wk"),   need(p + "wv"),    need(p + "wo"),
        need(p + "w_gate"), need(p + "w_up"), need(p + "w_down")};
    if (biased) {
      w.bq = &need(p + "bq");
      w.bk = &need(p + "bk");
      w.bv = &need(p + "bv");
    }

    Tensor out = scratch_t({S, d});
    models::block(x_l, w, cos, sin, mask, H, KV, dh, ffn, eps, sc, out);
    expect_bitwise(p + "x_in", x_l, layer == 0 ? need("x") : x_prev);

    {
      Tensor r = scratch_t({S, d});
      ops::rmsnorm(x_l, r, eps);
      expect_bitwise(p + "norm1", sc.norm1, r);

      // q/k/v from the block's own norm1, with the named weights and biases.
      auto recompute_proj = [&](const char* wname, const char* bname,
                                Dim heads) {
        const Dim width = heads * dh;
        Tensor rows = scratch_t({S, width});
        ops::matmul(sc.norm1, need(p + wname), rows);
        if (biased) rows = add_row_bias(rows, need(p + bname));
        return scatter_heads(rows, heads, dh);
      };
      expect_bitwise(p + "q", sc.q, recompute_proj("wq", "bq", H));
      expect_bitwise(p + "k", sc.k, recompute_proj("wk", "bk", KV));
      expect_bitwise(p + "v", sc.v, recompute_proj("wv", "bv", KV));

      ops::RopeScratch rs = make_rope_scratch(S, dh);
      Tensor qr = scratch_t({H, S, dh});
      for (Dim h = 0; h < H; ++h) {
        Tensor dst = head_rw(qr, h, S, dh);
        ops::rope(head_ro(sc.q, h, S, dh), cos, sin, rs, dst);
      }
      expect_bitwise(p + "q_rope", sc.q_rope, qr);
      Tensor kr = scratch_t({KV, S, dh});
      for (Dim h = 0; h < KV; ++h) {
        Tensor dst = head_rw(kr, h, S, dh);
        ops::rope(head_ro(sc.k, h, S, dh), cos, sin, rs, dst);
      }
      expect_bitwise(p + "k_rope", sc.k_rope, kr);

      // Attention for every head from the block's own rotated q and k and its
      // v. The block keeps only the last head's attention scratch, so that
      // head is compared stage by stage; all heads through attn_out.
      Tensor attn_all = scratch_t({H, S, dh});
      for (Dim h = 0; h < H; ++h) {
        const Dim kv = h / group;
        Tensor q_s_h = scratch_t({S, dh});
        ops::scale(head_ro(sc.q_rope, h, S, dh), alpha, q_s_h);
        const Tensor k_t = transposed_head(sc.k_rope, kv, S, dh);
        Tensor scores_h = scratch_t({S, S});
        ops::matmul(q_s_h, k_t, scores_h);
        Tensor masked_h = scratch_t({S, S});
        ops::add(scores_h, mask, masked_h);
        Tensor probs_h = scratch_t({S, S});
        ops::softmax(masked_h, probs_h);
        Tensor ao_h = head_rw(attn_all, h, S, dh);
        ops::matmul(probs_h, head_ro(sc.v, kv, S, dh), ao_h);
        if (h == H - 1) {
          expect_bitwise(p + "attn.q_s", sc.attn.q_s, q_s_h);
          expect_bitwise(p + "attn.k_t", sc.attn.k_t, k_t);
          expect_bitwise(p + "attn.masked", sc.attn.masked, masked_h);
          expect_bitwise(p + "attn.P", sc.attn.scores, probs_h);
        }
      }
      expect_bitwise(p + "attn_out", sc.attn_out, attn_all);

      expect_bitwise(p + "attn_merge", sc.attn_merge, merge_heads(sc.attn_out));
      Tensor o_r = scratch_t({S, d});
      ops::matmul(sc.attn_merge, need(p + "wo"), o_r);
      expect_bitwise(p + "o_proj", sc.o_proj, o_r);
      Tensor xr = scratch_t({S, d});
      ops::add(x_l, sc.o_proj, xr);
      expect_bitwise(p + "x_resid", sc.x_resid, xr);
      Tensor n2 = scratch_t({S, d});
      ops::rmsnorm(sc.x_resid, n2, eps);
      expect_bitwise(p + "norm2", sc.norm2, n2);
      Tensor g = scratch_t({S, ffn});
      ops::matmul(sc.norm2, need(p + "w_gate"), g);
      expect_bitwise(p + "mlp_gate", sc.mlp_gate, g);
      Tensor u = scratch_t({S, ffn});
      ops::matmul(sc.norm2, need(p + "w_up"), u);
      expect_bitwise(p + "mlp_up", sc.mlp_up, u);
      Tensor act = scratch_t({S, ffn});
      ops::swiglu(sc.mlp_gate, sc.mlp_up, act);
      expect_bitwise(p + "mlp_act", sc.mlp_act, act);
      Tensor dn = scratch_t({S, d});
      ops::matmul(sc.mlp_act, need(p + "w_down"), dn);
      expect_bitwise(p + "mlp_down", sc.mlp_down, dn);
      Tensor o_out = scratch_t({S, d});
      ops::add(sc.x_resid, sc.mlp_down, o_out);
      expect_bitwise(p + "out", out, o_out);
    }
    x_prev = out;
  }
}

TEST(BlockVectors, BlockPipelineFilesPassPerLayerReferences) {
  std::vector<std::filesystem::path> files;
  std::error_code ec;
  for (const auto& entry :
       std::filesystem::directory_iterator(kVectorsDir, ec)) {
    if (entry.path().extension() == ".frgv") files.push_back(entry.path());
  }
  ASSERT_EQ(ec, std::error_code{}) << "cannot list " << kVectorsDir;

  std::map<std::string, bool> seen;
  for (const char* name : kExpectedCases) seen[name] = false;
  for (const auto& path : files) {
    VectorFile vf;
    try {
      vf = VectorFile::load(path.string());
    } catch (const std::exception& e) {
      ADD_FAILURE() << "load failed: " << e.what();
      continue;
    }
    if (vf.op_name() != "block_pipeline") continue;
    SCOPED_TRACE(path.filename().string());
    const std::string stem = path.stem().string();
    if (seen.count(stem) != 0) seen[stem] = true;
    g_case_name = stem;
    run_block_pipeline(vf);
  }
  for (const auto& [name, found] : seen) {
    EXPECT_TRUE(found) << "expected block_pipeline vector file missing: "
                       << name;
  }
}

}  // namespace
}  // namespace forge::testing
