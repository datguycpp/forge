// Opt-in: Qwen2.5-0.5B-Instruct against the F64 reference (the Phase 3 exit
// criterion). Both FORGE_MODEL_DIR and FORGE_REFERENCE_DIR unset: skipped. Only
// FORGE_REFERENCE_DIR set: failed. Only FORGE_MODEL_DIR set: loads the model
// first (so a wrong path fails), then skips. Set to an empty string counts as
// set. The reference is made by tools/reference_qwen2.py and is too large to
// commit (ADR 0014).

#include <gtest/gtest.h>

#include <cstdio>
#include <cstdlib>
#include <forge/models/loader.hpp>

#include "loader_reference.hpp"

namespace forge::testing {
namespace {

TEST(LoaderRealModel, MatchesTheF64Reference) {
  const char* model_dir = std::getenv("FORGE_MODEL_DIR");
  const char* reference_dir = std::getenv("FORGE_REFERENCE_DIR");
  if (model_dir == nullptr && reference_dir == nullptr) {
    GTEST_SKIP() << "FORGE_MODEL_DIR and FORGE_REFERENCE_DIR are not set";
  }
  if (model_dir == nullptr) {
    FAIL() << "FORGE_REFERENCE_DIR is set, but FORGE_MODEL_DIR is not set";
  }

  const models::LoadedModel model = models::load_model(model_dir);
  if (reference_dir == nullptr) {
    GTEST_SKIP() << "FORGE_REFERENCE_DIR is not set";
  }
  EXPECT_EQ(model.config.layers, 24);
  const Reference ref = read_reference(reference_dir);
  // The exit criterion names a set of at least eight prompts, one of them of
  // at least 1024 tokens: a cut-down reference must not pass.
  ASSERT_GE(ref.prompts.size(), 8u);
  std::size_t longest = 0;
  for (const ReferencePrompt& p : ref.prompts) {
    longest = std::max(longest, p.ids.size());
  }
  ASSERT_GE(longest, 1024u);

  const CheckResult r = check_model(model, ref, row_by_name("model_hidden"),
                                    row_by_name("model_logits"));
  std::printf(
      "%zu positions: atol_scale needed: hidden %.3g, hidden trimmed %.3g, "
      "logits %.3g; argmax differs at %zu\n",
      r.positions, r.hidden, r.hidden_trimmed, r.logits, r.argmax_differs);
}

}  // namespace
}  // namespace forge::testing
