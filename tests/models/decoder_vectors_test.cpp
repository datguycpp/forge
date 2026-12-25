// F-16: decoder_pipeline vector runner (ADR 0010, protocol of ADR 0008 §5).
//
// Three levels per file:
//  stage-fed: every stage of every layer, the final norm, its gain and the
//    logits, each on the file's carried F32 bits and scored by its own row.
//    The embedding is compared from the decoder's own output (exact row).
//  composed (wiring, bitwise): decoder_forward runs from the ids; its
//    embedding, layer outputs, final norm and logits equal, bit for bit, the
//    op-by-op composition of decoder_reference.hpp over the file's weights.
//  end to end: decoder_forward's logits against the F64 run of the whole
//    decoder from the ids, under the decoder_e2e row.

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <forge/models/decoder.hpp>
#include <map>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "decoder_reference.hpp"
#include "fixtures.hpp"
#include "stage_checks.hpp"
#include "vector_reader.hpp"

namespace forge::testing {
namespace {

using namespace stages;

#ifndef FORGE_VECTORS_DIR
#error "FORGE_VECTORS_DIR compile definition missing"
#endif

const char* const kExpectedDecoderCases[] = {
    "decoder_pipeline_tied",
    "decoder_pipeline_untied",
};

float scalar(const Tensor& t) { return static_cast<const float*>(t.data())[0]; }

// The table bits of the decoder and of the generator may differ by one F32 ulp
// (two libms, ADR 0005 §3).
void expect_within_one_ulp(const Tensor& got, const Tensor& file, Dim count) {
  for (Dim i = 0; i < count; ++i) {
    const float a = f32(got)[i];
    const float b = f32(file)[i];
    ASSERT_TRUE(a == b || std::nextafter(a, b) == b)
        << "table element " << i << ": " << a << " vs " << b;
  }
}

void run_decoder_pipeline(const VectorFile& vf) {
  Inputs in;
  Refs refs;
  if (!load_blocks(vf, in, refs)) return;
  auto need = [&](const std::string& name) -> const Tensor& {
    return need_input(in, name);
  };

  // Geometry from the file.
  const Dim d = need("embedding").sizes()[0];
  const Dim vocab = need("embedding").sizes()[1];
  const Dim s = need("ids").sizes()[0];
  const Dim heads = static_cast<Dim>(f32(need("geom"))[0]);
  const Dim kv = static_cast<Dim>(f32(need("geom"))[1]);
  const Dim dh = static_cast<Dim>(f32(need("geom"))[2]);
  const Dim ffn = need("l0.w_gate").sizes()[1];
  const bool tied = in.count("head") == 0;
  Dim layers = 0;
  while (in.count("l" + std::to_string(layers) + ".wq") != 0) ++layers;
  ASSERT_GE(layers, 2);
  ASSERT_EQ(d, heads * dh);
  const float eps = scalar(need("eps"));
  const models::DecoderConfig config{
      vocab, d,   layers, heads, kv,
      dh,    ffn, s,      eps,   static_cast<double>(scalar(need("rope_base"))),
      tied};

  // ---- stage-fed -----------------------------------------------------------
  for (Dim layer = 0; layer < layers; ++layer) {
    SCOPED_TRACE("layer " + std::to_string(layer));
    run_stage_fed_layer(in, refs, "l" + std::to_string(layer) + ".", s, d,
                        heads, kv, dh, ffn, eps);
  }
  const Tensor& head = need(tied ? "embedding" : "head");
  Tensor final_raw = scratch_t({s, d});
  ops::rmsnorm(need("s.final_in"), final_raw, eps);
  stage_norm_checkpoint(in, refs, "final_norm", "s.final_raw", "final_gain",
                        final_raw);
  Tensor stage_logits = scratch_t({s, vocab});
  ops::matmul(need("s.final_norm"), head, stage_logits);
  stage_checkpoint("stage logits", stage_logits, refs.get("logits"),
                   row_by_name("matmul"));

  // ---- the decoder's weights: read-only views of the file's blocks ---------
  std::vector<models::DecoderLayerWeights> layer_weights;
  for (Dim layer = 0; layer < layers; ++layer) {
    const std::string p = "l" + std::to_string(layer) + ".";
    models::DecoderLayerWeights w{
        need(p + "wq"),     need(p + "wk"),     need(p + "wv"),
        need(p + "wo"),     need(p + "w_gate"), need(p + "w_up"),
        need(p + "w_down"), need(p + "g1"),     need(p + "g2")};
    if (in.count(p + "bq") != 0) {
      w.bq = need(p + "bq");
      w.bk = need(p + "bk");
      w.bv = need(p + "bv");
    }
    layer_weights.push_back(std::move(w));
  }
  models::DecoderWeights weights{need("embedding"), std::move(layer_weights),
                                 need("final_gain")};
  if (!tied) weights.head = need("head");

  std::vector<std::int32_t> ids;
  for (Dim i = 0; i < s; ++i) {
    ids.push_back(static_cast<std::int32_t>(f32(need("ids"))[i]));
  }

  // ---- composed ------------------------------------------------------------
  models::DecoderWorkspace ws(config, s);
  expect_within_one_ulp(ws.rope_cos(), need("cos"), s * (dh / 2));
  expect_within_one_ulp(ws.rope_sin(), need("sin"), s * (dh / 2));

  const Trace want = compose_decoder(config, weights, ids, machine_arith());
  Tensor logits = scratch_t({s, vocab});
  std::size_t calls = 0;
  models::decoder_forward(
      config, weights, ids, ws, logits,
      [&](models::DecoderStage stage, Dim layer, const Tensor& got) {
        ++calls;
        switch (stage) {
          case models::DecoderStage::Embedding:
            expect_bitwise("embedding", got, want.embedding);
            stage_checkpoint("embedding", got, refs.get("embed"),
                             row_by_name("embed"));
            break;
          case models::DecoderStage::Layer:
            expect_bitwise("layer " + std::to_string(layer), got,
                           want.layers[static_cast<std::size_t>(layer)]);
            break;
          case models::DecoderStage::FinalNorm:
            expect_bitwise("final norm", got, want.final_norm);
            break;
        }
      });
  EXPECT_EQ(calls, static_cast<std::size_t>(layers) + 2);
  expect_bitwise("logits", logits, want.logits);

  // ---- end to end ----------------------------------------------------------
  stage_checkpoint("e2e logits", logits, refs.get("e2e_logits"),
                   row_by_name("decoder_e2e"));
}

TEST(DecoderVectors, DecoderPipelineFilesPassAllLevels) {
  std::map<std::string, bool> seen;
  for (const char* name : kExpectedDecoderCases) seen[name] = false;
  std::error_code ec;
  for (const auto& entry :
       std::filesystem::directory_iterator(FORGE_VECTORS_DIR, ec)) {
    if (entry.path().extension() != ".frgv") continue;
    VectorFile vf;
    try {
      vf = VectorFile::load(entry.path().string());
    } catch (const std::exception& e) {
      ADD_FAILURE() << "load failed: " << e.what();
      continue;
    }
    if (vf.op_name() != "decoder_pipeline") continue;
    SCOPED_TRACE(entry.path().filename().string());
    const std::string stem = entry.path().stem().string();
    if (seen.count(stem) != 0) seen[stem] = true;
    g_case_name = stem;
    run_decoder_pipeline(vf);
  }
  ASSERT_EQ(ec, std::error_code{});
  for (const auto& [name, found] : seen) {
    EXPECT_TRUE(found) << "expected decoder_pipeline vector file missing: "
                       << name;
  }
}

}  // namespace
}  // namespace forge::testing
