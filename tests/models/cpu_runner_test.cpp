#include <gtest/gtest.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <forge/dtype.hpp>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/kv_cache.hpp>
#include <forge/models/loader.hpp>
#include <forge/models/sequence_runner.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace forge::testing {
namespace {

using models::CachedDecoder;
using models::CachedDecoderOptions;
using models::DecoderWeights;
using models::KvCache;
using models::KvCacheOverflow;
using models::LoadedModel;
using models::RunnerOptions;
using models::RunnerStats;
using models::SequenceRunner;

std::string model_dir(const char* name) {
  return (std::filesystem::path(FORGE_TINY_MODEL_DIR) / name).string();
}

std::size_t expected_weight_bytes(const DecoderWeights& w) {
  std::size_t total = 0;
  const auto add = [&](const Tensor& t) {
    total += static_cast<std::size_t>(t.numel()) * dtype_size(t.dtype());
  };
  add(w.embedding);
  add(w.final_gain);
  if (w.head) add(*w.head);
  for (const models::DecoderLayerWeights& l : w.layers) {
    for (const Tensor* t : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up,
                            &l.w_down, &l.g1, &l.g2}) {
      add(*t);
    }
    for (const auto* t : {&l.bq, &l.bk, &l.bv}) {
      if (*t) add(**t);
    }
  }
  return total;
}

TEST(CpuRunner, BitsEqualCachedDecoderAcrossDivisionsAndDefaults) {
  for (const char* name : {"tied", "untied"}) {
    SCOPED_TRACE(name);
    const LoadedModel m = models::load_model(model_dir(name));
    const std::vector<std::int32_t> seq = {1,  2,  3,  4,  5,  6,  7,  8, 9,
                                           10, 11, 12, 13, 14, 15, 16, 17};
    const Dim cap = 32;

    CachedDecoderOptions ref_opts;
    ref_opts.capacity = cap;
    KvCache ref_cache(m.config, cap);
    CachedDecoder ref_decoder(m.config, m.weights, ref_opts);
    const std::span<const float> ref_span = ref_decoder.prefill(ref_cache, seq);
    const std::vector<float> ref_logits(ref_span.begin(), ref_span.end());

    // max_chunk 0 picks CachedDecoderOptions' default, clamped to capacity.
    RunnerOptions def_opts{cap, 0};
    auto def_runner = models::make_cpu_runner(m.config, m.weights, def_opts);
    EXPECT_EQ(def_runner->max_chunk(), std::min<Dim>(128, cap));
    EXPECT_EQ(def_runner->capacity(), cap);
    EXPECT_EQ(def_runner->length(), 0);

    const std::span<const float> whole = def_runner->append(seq);
    ASSERT_EQ(whole.size(), ref_logits.size());
    EXPECT_EQ(std::memcmp(whole.data(), ref_logits.data(),
                          ref_logits.size() * sizeof(float)),
              0);
    EXPECT_EQ(def_runner->length(), static_cast<Dim>(seq.size()));

    // Different chunk sizes and call divisions match bit for bit.
    const std::vector<std::vector<std::size_t>> divisions = {
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
        {3, 5, 4, 5},
        {10, 7},
    };
    for (const Dim chunk : {Dim{1}, Dim{4}, Dim{100}}) {
      RunnerOptions opts{cap, chunk};
      EXPECT_EQ(models::cpu_runner_bytes(m.config, opts),
                KvCache::bytes_required(m.config, cap) +
                    CachedDecoder::bytes_required(
                        m.config, CachedDecoderOptions{cap, chunk}));
      for (const auto& cuts : divisions) {
        auto runner = models::make_cpu_runner(m.config, m.weights, opts);
        EXPECT_EQ(runner->max_chunk(), std::min(chunk, cap));
        std::size_t pos = 0;
        std::span<const float> got;
        for (const std::size_t n : cuts) {
          got = runner->append(std::span(seq).subspan(pos, n));
          pos += n;
        }
        ASSERT_EQ(got.size(), ref_logits.size());
        EXPECT_EQ(std::memcmp(got.data(), ref_logits.data(),
                              ref_logits.size() * sizeof(float)),
                  0);
      }
    }
  }
}

TEST(CpuRunner, BadOptionsThrow) {
  const LoadedModel m = models::load_model(model_dir("untied"));
  EXPECT_THROW(models::cpu_runner_bytes(m.config, {0, 0}),
               std::invalid_argument);
  EXPECT_THROW(
      models::cpu_runner_bytes(m.config, {m.config.max_positions + 1, 0}),
      std::invalid_argument);
  EXPECT_THROW(models::cpu_runner_bytes(m.config, {8, -1}),
               std::invalid_argument);
  EXPECT_THROW(models::make_cpu_runner(m.config, m.weights, {0, 0}),
               std::invalid_argument);
  EXPECT_THROW(models::make_cpu_runner(m.config, m.weights, {8, -1}),
               std::invalid_argument);
}

TEST(CpuRunner, RefusalsFollowOrderAndChangeNothing) {
  const LoadedModel m = models::load_model(model_dir("untied"));
  auto runner = models::make_cpu_runner(m.config, m.weights, {6, 2});
  const std::vector<std::int32_t> initial = {1, 2, 3, 4};
  const std::span<const float> before_span = runner->append(initial);
  const std::vector<float> before(before_span.begin(), before_span.end());
  ASSERT_EQ(runner->length(), 4);

  // Empty ids -> std::invalid_argument.
  EXPECT_THROW(runner->append({}), std::invalid_argument);
  // Both overflowing and out-of-vocab: overflow is checked before vocab ids,
  // matching CachedDecoder::prefill.
  const std::int32_t overflow_and_bad[3] = {-1, 2, 3};
  EXPECT_THROW(runner->append(overflow_and_bad), KvCacheOverflow);
  // Fitting out-of-vocab ids -> std::invalid_argument.
  const std::int32_t bad_low[1] = {-1};
  const std::int32_t bad_high[1] = {static_cast<std::int32_t>(m.config.vocab)};
  EXPECT_THROW(runner->append(bad_low), std::invalid_argument);
  EXPECT_THROW(runner->append(bad_high), std::invalid_argument);
  // Bad truncate arguments.
  EXPECT_THROW(runner->truncate(-1), std::invalid_argument);
  EXPECT_THROW(runner->truncate(5), std::invalid_argument);

  // Nothing changed: length and continuation bits match a clean runner.
  EXPECT_EQ(runner->length(), 4);
  EXPECT_EQ(std::memcmp(before_span.data(), before.data(),
                        before.size() * sizeof(float)),
            0);
  auto control = models::make_cpu_runner(m.config, m.weights, {6, 2});
  control->append(initial);
  const std::int32_t tail[2] = {5, 6};
  const auto got = runner->append(tail);
  const auto want = control->append(tail);
  ASSERT_EQ(got.size(), want.size());
  EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)),
            0);
}

TEST(CpuRunner, TruncateAndCancel) {
  const LoadedModel m = models::load_model(model_dir("untied"));
  auto runner = models::make_cpu_runner(m.config, m.weights, {16, 2});
  const std::vector<std::int32_t> seq = {1, 2, 3, 4, 5, 6};
  runner->append(seq);
  runner->truncate(2);
  EXPECT_EQ(runner->length(), 2);

  std::atomic<bool> cancel{true};
  EXPECT_TRUE(runner->append(std::span(seq).subspan(2), &cancel).empty());
  EXPECT_EQ(runner->length(), 2);

  cancel = false;
  const auto got = runner->append(std::span(seq).subspan(2), &cancel);
  auto control = models::make_cpu_runner(m.config, m.weights, {16, 2});
  const auto want = control->append(seq);
  ASSERT_EQ(got.size(), want.size());
  EXPECT_EQ(std::memcmp(got.data(), want.data(), want.size() * sizeof(float)),
            0);
}

TEST(CpuRunner, StatsReportStateSharedWeightsAndZeroGpu) {
  const LoadedModel m = models::load_model(model_dir("untied"));
  const RunnerOptions opts{16, 4};
  auto runner = models::make_cpu_runner(m.config, m.weights, opts);
  const RunnerStats s = runner->stats();
  EXPECT_EQ(s.state_bytes, models::cpu_runner_bytes(m.config, opts));
  EXPECT_EQ(s.weight_bytes_shared, expected_weight_bytes(m.weights));
  EXPECT_EQ(s.weight_bytes_copied, 0u);
  EXPECT_EQ(s.gpu_command_buffers, 0u);
  EXPECT_EQ(s.gpu_dispatches, 0u);
  EXPECT_EQ(s.gpu_seconds, 0.0);
}

}  // namespace
}  // namespace forge::testing
