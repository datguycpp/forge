// Opt-in: the weight types (ADR 0018) on the real model, on the CPU. The rules
// of loader_real_test.cpp for the two environment variables apply. Takes a few
// minutes; the GPU has metal/decoder_real_test.cpp.

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/loader.hpp>
#include <forge/ops.hpp>
#include <span>
#include <string>
#include <vector>

#include "../../lab/logit_stats.hpp"
#include "loader_reference.hpp"

namespace forge::testing {
namespace {

using models::WeightType;

models::LoadedModel load(const char* dir, WeightType type) {
  models::LoadOptions options;
  options.weights = type;
  return models::load_model(dir, options);
}

std::vector<float> all_logits(const models::LoadedModel& model,
                              std::span<const std::int32_t> ids, Dim chunk) {
  const Dim n = static_cast<Dim>(ids.size());
  models::CachedDecoder decoder(model.config, model.weights,
                                {.capacity = n, .max_chunk = chunk});
  models::KvCache cache(model.config, n);
  std::vector<float> out(ids.size() *
                         static_cast<std::size_t>(model.config.vocab));
  decoder.prefill_all_logits(cache, ids, out);
  return out;
}

struct Environment {
  const char* model = std::getenv("FORGE_MODEL_DIR");
  const char* reference = std::getenv("FORGE_REFERENCE_DIR");
};

TEST(WeightTypesRealModel, Bf16HasTheBitsOfF32) {
  const Environment env;
  if (env.model == nullptr || env.reference == nullptr) {
    ASSERT_EQ(env.reference, nullptr) << "FORGE_MODEL_DIR is not set";
    GTEST_SKIP() << "FORGE_MODEL_DIR and FORGE_REFERENCE_DIR are not set";
  }
  const Reference ref = read_reference(env.reference);
  const models::LoadedModel f32 = load(env.model, WeightType::F32);
  const models::LoadedModel bf16 = load(env.model, WeightType::Auto);
  ASSERT_EQ(bf16.weight_type, WeightType::BF16) << "the files hold BF16";
  for (const ReferencePrompt& p : ref.prompts) {
    const std::vector<float> want = all_logits(f32, p.ids, 128);
    for (const Dim chunk : {Dim{128}, Dim{7}}) {
      const std::vector<float> got = all_logits(bf16, p.ids, chunk);
      ASSERT_EQ(std::memcmp(got.data(), want.data(), got.size() * 4), 0)
          << p.name << " in chunks of " << chunk;
    }
  }
}

// The limits are about twice the loss measured on Qwen2.5-0.5B-Instruct
// (docs/benchmarks/2026-12-26-quantization.md); INT4's loss is the weights'
// own, the same on the CPU and on the GPU, whose inputs are not quantized.
void check_quality(WeightType type, double max_kl, double min_same_top) {
  const Environment env;
  if (env.model == nullptr || env.reference == nullptr) {
    ASSERT_EQ(env.reference, nullptr) << "FORGE_MODEL_DIR is not set";
    GTEST_SKIP() << "FORGE_MODEL_DIR and FORGE_REFERENCE_DIR are not set";
  }
  const Reference ref = read_reference(env.reference);
  const models::LoadedModel model = load(env.model, type);
  const auto vocab = static_cast<std::size_t>(model.config.vocab);
  const int threads = ops::num_threads();
  lab::LogitStats stats;
  for (const ReferencePrompt& p : ref.prompts) {
    const std::vector<float> got = all_logits(model, p.ids, 128);
    ops::set_num_threads(3);
    const std::vector<float> again = all_logits(model, p.ids, 5);
    ops::set_num_threads(threads);
    ASSERT_EQ(std::memcmp(got.data(), again.data(), got.size() * 4), 0)
        << p.name << ": chunks or threads changed a bit";
    RowFile rows(ref.dir / (p.name + ".logits"), static_cast<Dim>(p.ids.size()),
                 model.config.vocab);
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
      lab::add_position<double>(stats, rows.next(),
                                std::span(got).subspan(i * vocab, vocab), -1);
    }
  }
  const double same_top = static_cast<double>(stats.same_top) /
                          static_cast<double>(stats.positions);
  std::printf("%s: %zu positions, mean KL %.5f, same top token %.2f%%\n",
              models::weight_type_name(type), stats.positions, stats.mean_kl(),
              100 * same_top);
  EXPECT_LT(stats.mean_kl(), max_kl);
  EXPECT_GT(same_top, min_same_top);
}

TEST(WeightTypesRealModel, Int8StaysClose) {
  check_quality(WeightType::Int8, 0.012, 0.98);
}

TEST(WeightTypesRealModel, Int4StaysUsable) {
  check_quality(WeightType::Int4, 0.9, 0.7);
}

}  // namespace
}  // namespace forge::testing
