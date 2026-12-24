// F-13: block_pipeline vector runner (ADR 0008 §3, ADR 0006 §2 protocol).
//
// Lives in forge_models_tests because it drives the real models::block(),
// which forge_core_tests does not link. The core AllHermeticVectors loop
// skips exactly the ops listed in kModelsRunnerOps; this runner must find
// every expected file, so a missing file fails here instead of passing
// silently.
//
// Per layer, after one models::block() call on the kernel's own layer input:
//   - the block's scratch checkpoints (norm1, q, k, v, q_rope, k_rope,
//     attn_out, attn_merge, o_proj, x_resid, norm2, mlp_gate, mlp_up,
//     mlp_act, mlp_down) and out, compared to that layer's references;
//   - the attention internals for EVERY head by op-level replay of the
//     block's own q_rope/k_rope/v bits (q_s, scores, masked, P), since the
//     block's attention scratch holds only the last head;
//   - the last head's attention scratch and k^T (exact) from the block;
//   - the pre-bias projections (biased cases) by op-level matmul on the
//     block's own norm1.
// Each checkpoint is scored by the row named in the reference's stage.
//
// Set FORGE_BLOCK_RATIO_REPORT=1 to print the per-checkpoint worst
// |d|/bound ratio (the drift table of ADR 0008 §3 / the F-13 report).

#include <gtest/gtest.h>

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

// One scored checkpoint: the row decides the verdict; the ratio is reported
// with the case name so the drift table can be read per file.
std::string g_case_name;  // set per file by the test driver

void checkpoint(const std::string& label, const Tensor& got,
                std::span<const double> want, const ToleranceRow& row) {
  expect_close(label.c_str(), got, want, row);
  if (ratio_report_enabled()) {
    std::printf("RATIO %s %s row=%s ratio=%.6g\n", g_case_name.c_str(),
                label.c_str(), row.name, worst_ratio(got, want, row));
  }
}

// Owned, aligned copy of a reader view. The reader's payload views sit at
// the file's byte offsets (not necessarily 4- or 8-byte aligned), so typed
// loads through them are undefined behaviour; memcpy is not a typed load.
Tensor owned_copy(const Tensor& view) {
  const auto sz = view.sizes();
  Tensor t = Tensor::empty(std::vector<Dim>(sz.begin(), sz.end()), DType::F32);
  const std::size_t bytes =
      static_cast<std::size_t>(view.numel()) * sizeof(float);
  if (bytes != 0) std::memcpy(t.data(), view.data(), bytes);
  return t;
}

// The file's references, keyed by stage name ("l0.q", "l1.out", ...), as
// owned aligned copies (same reason as owned_copy).
struct Refs {
  std::map<std::string, std::vector<double>> by_name;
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
      in.emplace(b.name.substr(3), owned_copy(*v));
    } else {
      const std::span<const double> span = vf.reference(ref_index++);
      std::vector<double> owned(span.size());
      if (!owned.empty()) {
        // The reader's payload may be misaligned for double: copy as bytes.
        const auto* raw = reinterpret_cast<const unsigned char*>(span.data());
        std::memcpy(owned.data(), raw, span.size() * sizeof(double));
      }
      refs.by_name.emplace(b.name.substr(4), std::move(owned));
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

  const ToleranceRow& row_elem = row_by_name("elementwise");
  const ToleranceRow& row_mm = row_by_name("matmul");
  const ToleranceRow& row_rms = row_by_name("rmsnorm");
  const ToleranceRow& row_rope = row_by_name("rope");
  const ToleranceRow& row_mask = row_by_name("mask_stage");
  const ToleranceRow& row_msm = row_by_name("masked_softmax");
  const ToleranceRow& row_swi = row_by_name("swiglu");
  const float alpha = 1.0f / std::sqrt(static_cast<float>(dh));  // ADR 0006
  const Dim group = H / KV;

  models::BlockScratch sc = make_block_scratch(S, d, H, KV, dh, ffn);
  // The previous layer's kernel out; layer 0 reads the file's x instead, so
  // this initial value is never read.
  Tensor x_prev = need("x");
  for (Dim layer = 0; layer < layers; ++layer) {
    const std::string p = "l" + std::to_string(layer) + ".";
    SCOPED_TRACE("layer " + std::to_string(layer));
    const Tensor& x_l = layer == 0 ? need("x") : x_prev;
    models::BlockWeights w{
        need(p + "wq"),     need(p + "wk"),   need(p + "wv"),    need(p + "wo"),
        need(p + "w_gate"), need(p + "w_up"), need(p + "w_down")};
    const bool biased = in.count(p + "bq") != 0;
    if (biased) {
      w.bq = &need(p + "bq");
      w.bk = &need(p + "bk");
      w.bv = &need(p + "bv");
    }

    Tensor out = scratch_t({S, d});
    models::block(x_l, w, cos, sin, mask, H, KV, dh, ffn, eps, sc, out);

    // Pre-bias projections, op-level on the block's own norm1.
    if (biased) {
      Tensor pre_q = scratch_t({S, d});
      ops::matmul(sc.norm1, w.wq, pre_q);
      checkpoint(p + "q_pre", pre_q, refs.get(p + "q_pre"), row_mm);
      Tensor pre_k = scratch_t({S, KV * dh});
      ops::matmul(sc.norm1, w.wk, pre_k);
      checkpoint(p + "k_pre", pre_k, refs.get(p + "k_pre"), row_mm);
      Tensor pre_v = scratch_t({S, KV * dh});
      ops::matmul(sc.norm1, w.wv, pre_v);
      checkpoint(p + "v_pre", pre_v, refs.get(p + "v_pre"), row_mm);
    }

    checkpoint(p + "norm1", sc.norm1, refs.get(p + "norm1"), row_rms);
    checkpoint(p + "q", sc.q, refs.get(p + "q"), row_mm);
    checkpoint(p + "k", sc.k, refs.get(p + "k"), row_mm);
    checkpoint(p + "v", sc.v, refs.get(p + "v"), row_mm);
    checkpoint(p + "q_rope", sc.q_rope, refs.get(p + "q_rope"), row_rope);
    checkpoint(p + "k_rope", sc.k_rope, refs.get(p + "k_rope"), row_rope);

    // Attention for every head: op-level replay of the stages the block
    // overwrites, from the block's own rotated q and k and its v.
    Tensor q_s = scratch_t({H, S, dh});
    Tensor scores = scratch_t({H, S, S});
    Tensor masked = scratch_t({H, S, S});
    Tensor probs = scratch_t({H, S, S});
    Tensor k_t = scratch_t({dh, S});
    for (Dim h = 0; h < H; ++h) {
      const Dim kv = h / group;  // ADR 0008 §2
      Tensor qs_h = head_rw(q_s, h, S, dh);
      Tensor sc_h = head_rw(scores, h, S, S);
      Tensor ms_h = head_rw(masked, h, S, S);
      Tensor pr_h = head_rw(probs, h, S, S);
      ops::scale(head_ro(sc.q_rope, h, S, dh), alpha, qs_h);
      const auto* kp =
          static_cast<const float*>(sc.k_rope.data()) + kv * S * dh;
      auto* ktp = static_cast<float*>(k_t.data());
      for (Dim r = 0; r < S; ++r)
        for (Dim c = 0; c < dh; ++c) ktp[c * S + r] = kp[r * dh + c];
      ops::matmul(qs_h, k_t, sc_h);
      ops::add(sc_h, mask, ms_h);
      ops::softmax(ms_h, pr_h);
    }
    checkpoint(p + "q_s", q_s, refs.get(p + "q_s"), row_elem);
    checkpoint(p + "scores", scores, refs.get(p + "scores"), row_mm);
    checkpoint(p + "masked", masked, refs.get(p + "masked"), row_mask);
    checkpoint(p + "p", probs, refs.get(p + "p"), row_msm);

    // The block's own attention scratch: last head only (ADR 0006 §1.6).
    {
      const std::string last = "last-head.";
      const auto span_last = [&](const char* name, Dim rows, Dim cols) {
        const std::span<const double> all = refs.get(p + name);
        if (all.size() != static_cast<std::size_t>(H * rows * cols)) {
          ADD_FAILURE() << name << " reference has the wrong size";
          return std::span<const double>{};
        }
        return all.subspan(static_cast<std::size_t>((H - 1) * rows * cols),
                           static_cast<std::size_t>(rows * cols));
      };
      checkpoint(p + last + "attn.q_s", sc.attn.q_s, span_last("q_s", S, dh),
                 row_elem);
      checkpoint(p + last + "attn.masked", sc.attn.masked,
                 span_last("masked", S, S), row_mask);
      checkpoint(p + last + "attn.scores(P)", sc.attn.scores,
                 span_last("p", S, S), row_msm);
      // k^T is an exact copy of the last KV head's rotated k: bitwise.
      const auto* kl =
          static_cast<const float*>(sc.k_rope.data()) + (KV - 1) * S * dh;
      const auto* kt_got = static_cast<const float*>(sc.attn.k_t.data());
      for (Dim r = 0; r < S; ++r)
        for (Dim c = 0; c < dh; ++c)
          EXPECT_EQ(kt_got[c * S + r], kl[r * dh + c])
              << p << "attn.k_t not the last KV head's k^T at (" << c << ","
              << r << ")";
    }

    checkpoint(p + "attn_out", sc.attn_out, refs.get(p + "attn_out"), row_mm);
    checkpoint(p + "attn_merge", sc.attn_merge, refs.get(p + "attn_merge"),
               row_elem);
    checkpoint(p + "o_proj", sc.o_proj, refs.get(p + "o_proj"), row_mm);
    checkpoint(p + "x_resid", sc.x_resid, refs.get(p + "x_resid"), row_elem);
    checkpoint(p + "norm2", sc.norm2, refs.get(p + "norm2"), row_rms);
    checkpoint(p + "mlp_gate", sc.mlp_gate, refs.get(p + "mlp_gate"), row_mm);
    checkpoint(p + "mlp_up", sc.mlp_up, refs.get(p + "mlp_up"), row_mm);
    checkpoint(p + "mlp_act", sc.mlp_act, refs.get(p + "mlp_act"), row_swi);
    checkpoint(p + "mlp_down", sc.mlp_down, refs.get(p + "mlp_down"), row_mm);
    checkpoint(p + "out", out, refs.get(p + "out"), row_elem);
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
