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
//    input (layer 0: the file's x; layer l: the previous block's out). Every
//    block checkpoint is recomputed with the same ops from the block's own
//    consumed bits and the file's named weights, biases, cos/sin, mask and eps.
//    Any wiring difference is a bitwise difference, so no tolerance is
//    involved.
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
#include "stage_checks.hpp"
#include "vector_reader.hpp"

namespace forge::testing {
namespace {

using namespace stages;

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

void run_block_pipeline(const VectorFile& vf) {
  Inputs in;
  Refs refs;
  if (!load_blocks(vf, in, refs)) return;
  auto need = [&](const std::string& name) -> const Tensor& {
    return need_input(in, name);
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
    run_stage_fed_layer(in, refs, p, S, d, H, KV, dh, ffn, eps);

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
