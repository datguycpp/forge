// Opt-in: Qwen2.5-0.5B-Instruct on the GPU against the F64 reference, at every
// position the CPU is checked at (loader_real_test.cpp, whose rules for the two
// environment variables apply). Every position is computed twice: as part of a
// prompt, and as a generation's single step. The two use different matmul
// kernels.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <forge/accelerators/metal_decoder.hpp>
#include <forge/models/loader.hpp>
#include <span>
#include <string>
#include <vector>

#include "../models/loader_reference.hpp"
#include "metal_test_util.hpp"

namespace forge::testing {
namespace {

void check_logits(std::span<const float> got, const std::vector<double>& want,
                  const std::string& what, CheckResult& result) {
  const std::vector<double> row(got.begin(), got.end());
  detail::check_row(row, want, row_by_name("metal_model_logits"), what,
                    result.logits, result);
  const auto got_top = std::max_element(row.begin(), row.end()) - row.begin();
  const auto want_top =
      std::max_element(want.begin(), want.end()) - want.begin();
  if (got_top != want_top) {
    ++result.argmax_differs;
    // The gap tells a wrong model from a near tie.
    ADD_FAILURE() << what << ": argmax differs; the reference puts them "
                  << want[static_cast<std::size_t>(want_top)] -
                         want[static_cast<std::size_t>(got_top)]
                  << " apart";
  }
  ++result.positions;
}

TEST(MetalRealModel, MatchesTheF64Reference) {
  const char* model_dir = std::getenv("FORGE_MODEL_DIR");
  const char* reference_dir = std::getenv("FORGE_REFERENCE_DIR");
  if (model_dir == nullptr && reference_dir == nullptr) {
    GTEST_SKIP() << "FORGE_MODEL_DIR and FORGE_REFERENCE_DIR are not set";
  }
  if (model_dir == nullptr) {
    FAIL() << "FORGE_REFERENCE_DIR is set, but FORGE_MODEL_DIR is not set";
  }
  FORGE_METAL_CONTEXT(context);
  models::LoadOptions load;
  load.allocator = &context->allocator();
  const models::LoadedModel model = models::load_model(model_dir, load);
  if (reference_dir == nullptr) {
    GTEST_SKIP() << "FORGE_REFERENCE_DIR is not set";
  }
  const Reference ref = read_reference(reference_dir);
  ASSERT_GE(ref.prompts.size(), 8u);

  CheckResult prompt, step;
  std::size_t longest = 0;
  const auto vocab = static_cast<std::size_t>(model.config.vocab);
  for (const ReferencePrompt& p : ref.prompts) {
    longest = std::max(longest, p.ids.size());
    const Dim s = static_cast<Dim>(p.ids.size());
    metal::Decoder decoder(context, model.config, model.weights, {s, 0});
    EXPECT_EQ(decoder.stats().weight_bytes_copied, 0u);
    std::vector<float> all(p.ids.size() * vocab);
    decoder.append_all_logits(p.ids, all);
    decoder.truncate(0);
    RowFile reference(ref.dir / (p.name + ".logits"), s, model.config.vocab);
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
      const std::vector<double>& want = reference.next();
      const std::string at = p.name + " position " + std::to_string(i);
      check_logits(std::span(all).subspan(i * vocab, vocab), want,
                   at + " in the prompt", prompt);
      check_logits(decoder.append(std::span(p.ids).subspan(i, 1)), want,
                   at + " as one step", step);
    }
  }
  ASSERT_GE(longest, 1024u);
  EXPECT_EQ(prompt.failed_rows + step.failed_rows, 0u);
  for (const auto& [name, r] :
       {std::pair("prompt", &prompt), {"step", &step}}) {
    std::printf(
        "metal %s: %zu positions, atol_scale needed %.3g, argmax differs at "
        "%zu\n",
        name, r->positions, r->logits, r->argmax_differs);
  }
}

}  // namespace
}  // namespace forge::testing
