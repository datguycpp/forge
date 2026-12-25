#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <forge/accelerators/metal_decoder.hpp>
#include <forge/allocator.hpp>
#include <forge/dtype.hpp>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/kv_cache.hpp>
#include <forge/models/loader.hpp>
#include <forge/quant.hpp>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "commands.hpp"
#include "fixtures.hpp"
#include "metal_test_util.hpp"
#include "models/loader_reference.hpp"

#ifndef FORGE_TINY_MODEL_DIR
#error "FORGE_TINY_MODEL_DIR compile definition missing"
#endif

namespace forge::metal {
namespace {

constexpr forge::testing::ToleranceRow kMetalDecoderRow{
    "metal_decoder",
    2e-5,
    1e-5,
    forge::testing::ReductionClass::Deep,
    forge::testing::NonFinitePolicy::Undeclared,
    "random small configs vs CachedDecoder"};

struct BuiltModel {
  std::string name;
  models::DecoderConfig config;
  models::DecoderWeights weights;
};

struct BiasFlags {
  bool q = false;
  bool k = false;
  bool v = false;
};

Tensor make_tensor(std::vector<Dim> sizes, Allocator* alloc) {
  return alloc != nullptr ? Tensor::empty(std::move(sizes), DType::F32, alloc)
                          : Tensor::empty(std::move(sizes), DType::F32);
}

BuiltModel make_random_model(std::string name, const models::DecoderConfig& c,
                             std::uint64_t seed, BiasFlags bias,
                             Allocator* alloc = nullptr) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const auto draw = [&](std::vector<Dim> sizes, float scale, float shift) {
    Tensor t = make_tensor(std::move(sizes), alloc);
    auto* p = static_cast<float*>(t.data());
    for (Dim i = 0; i < t.numel(); ++i) p[i] = shift + scale * normal(rng);
    return t;
  };
  const auto matrix = [&](Dim in, Dim out) {
    return draw({in, out}, 1.0f / std::sqrt(static_cast<float>(in)), 0.0f);
  };

  const Dim d = c.d_model;
  const Dim kvd = c.kv_heads * c.d_head;
  std::vector<models::DecoderLayerWeights> layers;
  layers.reserve(static_cast<std::size_t>(c.layers));
  for (Dim l = 0; l < c.layers; ++l) {
    models::DecoderLayerWeights w{
        matrix(d, d),     matrix(d, kvd),         matrix(d, kvd),
        matrix(d, d),     matrix(d, c.ffn),       matrix(d, c.ffn),
        matrix(c.ffn, d), draw({d}, 0.25f, 1.0f), draw({d}, 0.25f, 1.0f)};
    if (bias.q) w.bq = draw({d}, 0.5f, 0.0f);
    if (bias.k) w.bk = draw({kvd}, 0.5f, 0.0f);
    if (bias.v) w.bv = draw({kvd}, 0.5f, 0.0f);
    layers.push_back(std::move(w));
  }

  models::DecoderWeights weights{draw({d, c.vocab}, 1.0f, 0.0f),
                                 std::move(layers), draw({d}, 0.25f, 1.0f)};
  if (!c.tied_embeddings) {
    weights.head = draw({d, c.vocab}, 1.0f, 0.0f);
  }
  return BuiltModel{std::move(name), c, std::move(weights)};
}

std::vector<std::int32_t> make_ids(const models::DecoderConfig& c, Dim len,
                                   std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(len));
  const auto vocab = static_cast<std::uint64_t>(c.vocab);
  for (std::int32_t& id : ids) {
    id = static_cast<std::int32_t>(rng() % vocab);
  }
  return ids;
}

std::size_t expected_state_bytes(const models::DecoderConfig& c,
                                 const models::RunnerOptions& o) {
  const Dim raw = o.max_chunk == 0 ? Decoder::kDefaultChunk : o.max_chunk;
  const auto m = static_cast<std::size_t>(std::min(raw, o.capacity));
  const auto cap = static_cast<std::size_t>(o.capacity);
  const auto d = static_cast<std::size_t>(c.d_model);
  const auto kv_dim = static_cast<std::size_t>(c.kv_heads * c.d_head);
  const auto half = static_cast<std::size_t>(c.d_head / 2);
  const auto ffn = static_cast<std::size_t>(c.ffn);
  const auto vocab = static_cast<std::size_t>(c.vocab);
  const auto layers = static_cast<std::size_t>(c.layers);
  return (2 * cap * half + 5 * m * d + 3 * m * ffn + 2 * layers * cap * kv_dim +
          vocab) *
             sizeof(float) +
         m * sizeof(std::int32_t);
}

std::size_t expected_weight_bytes(const models::DecoderWeights& w) {
  std::size_t total = static_cast<std::size_t>(w.embedding.numel());
  total += static_cast<std::size_t>(w.final_gain.numel());
  if (w.head) total += static_cast<std::size_t>(w.head->numel());
  for (const auto& l : w.layers) {
    total += static_cast<std::size_t>(l.wq.numel());
    total += static_cast<std::size_t>(l.wk.numel());
    total += static_cast<std::size_t>(l.wv.numel());
    total += static_cast<std::size_t>(l.wo.numel());
    total += static_cast<std::size_t>(l.w_gate.numel());
    total += static_cast<std::size_t>(l.w_up.numel());
    total += static_cast<std::size_t>(l.w_down.numel());
    total += static_cast<std::size_t>(l.g1.numel());
    total += static_cast<std::size_t>(l.g2.numel());
    if (l.bq) total += static_cast<std::size_t>(l.bq->numel());
    if (l.bk) total += static_cast<std::size_t>(l.bk->numel());
    if (l.bv) total += static_cast<std::size_t>(l.bv->numel());
  }
  return total * sizeof(float);
}

double max_rel_error(std::span<const double> got,
                     std::span<const double> want) {
  double scale = 0.0;
  for (const double v : want) scale = std::max(scale, std::abs(v));
  double max_d = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    max_d = std::max(max_d, std::abs(got[i] - want[i]));
  }
  return scale > 0.0 ? max_d / scale : max_d;
}

std::int32_t argmax_f32(std::span<const float> logits) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[best]) best = i;
  }
  return static_cast<std::int32_t>(best);
}

void expect_same_bits(const char* what, std::span<const float> got,
                      std::span<const float> want) {
  ASSERT_EQ(got.size(), want.size()) << what;
  for (std::size_t i = 0; i < got.size(); ++i) {
    std::uint32_t gb = 0;
    std::uint32_t wb = 0;
    std::memcpy(&gb, &got[i], sizeof(gb));
    std::memcpy(&wb, &want[i], sizeof(wb));
    ASSERT_EQ(gb, wb) << what << " first_bad_idx=" << i << " got=" << got[i]
                      << " (0x" << std::hex << gb << ") want=" << want[i]
                      << " (0x" << wb << ")" << std::dec;
  }
}

void check_logits_row(const std::string& what, std::span<const float> got_f32,
                      std::span<const double> want,
                      const forge::testing::ToleranceRow& row,
                      double& worst_rel) {
  ASSERT_EQ(got_f32.size(), want.size()) << what;
  std::vector<double> got(got_f32.size());
  for (std::size_t i = 0; i < got_f32.size(); ++i) {
    got[i] = static_cast<double>(got_f32[i]);
  }
  worst_rel = std::max(worst_rel, max_rel_error(got, want));
  const auto report =
      forge::testing::evaluate_close(what.c_str(), got, want, row);
  EXPECT_TRUE(report.pass) << what << ": " << report.detail;
  const auto got_top = std::max_element(got.begin(), got.end());
  const auto want_top = std::max_element(want.begin(), want.end());
  if (got_top - got.begin() != want_top - want.begin()) {
    const double gap =
        *want_top - want[static_cast<std::size_t>(got_top - got.begin())];
    ADD_FAILURE() << what << ": argmax got=" << (got_top - got.begin())
                  << " want=" << (want_top - want.begin())
                  << " reference_gap=" << gap;
  }
}

std::uint64_t dispatches_per_chunk(Dim layers, bool is_last) {
  return 1u + 15u * static_cast<std::uint64_t>(layers) + (is_last ? 2u : 0u);
}

models::DecoderConfig small_gqa_config(bool tied = true) {
  return models::DecoderConfig{/*vocab=*/37,
                               /*d_model=*/16,
                               /*layers=*/2,
                               /*heads=*/4,
                               /*kv_heads=*/2,
                               /*d_head=*/4,
                               /*ffn=*/19,
                               /*max_positions=*/32,
                               /*rms_eps=*/1e-6f,
                               /*rope_base=*/10000.0,
                               /*tied_embeddings=*/tied};
}

TEST(MetalDecoderTest, BytesRequiredAndBadOptionsNoDevice) {
  const auto cfg = small_gqa_config();
  EXPECT_EQ(Decoder::bytes_required(cfg, {16, 0}),
            expected_state_bytes(cfg, {16, 0}));
  EXPECT_EQ(Decoder::bytes_required(cfg, {16, 5}),
            expected_state_bytes(cfg, {16, 5}));
  EXPECT_EQ(Decoder::bytes_required(cfg, {16, 64}),
            expected_state_bytes(cfg, {16, 64}));

  models::DecoderConfig large_cap = cfg;
  large_cap.max_positions = 512;
  EXPECT_EQ(Decoder::bytes_required(large_cap, {300, 0}),
            expected_state_bytes(large_cap, {300, Decoder::kDefaultChunk}));

  EXPECT_THROW(Decoder::bytes_required(cfg, {0, 0}), std::invalid_argument);
  EXPECT_THROW(Decoder::bytes_required(cfg, {-1, 0}), std::invalid_argument);
  EXPECT_THROW(Decoder::bytes_required(cfg, {cfg.max_positions + 1, 0}),
               std::invalid_argument);
  EXPECT_THROW(Decoder::bytes_required(cfg, {4, -1}), std::invalid_argument);

  models::DecoderConfig bad_d_head = cfg;
  bad_d_head.heads = 1;
  bad_d_head.kv_heads = 1;
  bad_d_head.d_head = 258;
  bad_d_head.d_model = 258;
  EXPECT_THROW(Decoder::bytes_required(bad_d_head, {4, 1}),
               std::invalid_argument);

  models::DecoderConfig odd_d_head = cfg;
  odd_d_head.d_head = 3;
  odd_d_head.d_model = 12;
  EXPECT_THROW(Decoder::bytes_required(odd_d_head, {4, 1}),
               std::invalid_argument);

  models::DecoderConfig bad_group = cfg;
  bad_group.kv_heads = 3;
  EXPECT_THROW(Decoder::bytes_required(bad_group, {4, 1}),
               std::invalid_argument);

  models::DecoderConfig huge = cfg;
  huge.max_positions = std::numeric_limits<Dim>::max();
  huge.ffn = std::numeric_limits<Dim>::max() / 2;
  EXPECT_THROW(Decoder::bytes_required(huge, {huge.max_positions, 4}),
               std::invalid_argument);

  BuiltModel m = make_random_model("null_ctx", cfg, 1, {true, true, true});
  EXPECT_THROW(Decoder(nullptr, m.config, m.weights, {8, 4}),
               std::invalid_argument);
}

TEST(MetalDecoderTest, TinyModelsMatchCommittedReference) {
  FORGE_METAL_CONTEXT(ctx);
  const auto& logits_row = forge::testing::row_by_name("metal_model_logits");
  double worst_rel = 0.0;

  for (const char* variant : {"tied", "untied"}) {
    SCOPED_TRACE(variant);
    const auto dir = std::filesystem::path(FORGE_TINY_MODEL_DIR) / variant;
    models::LoadedModel model = models::load_model(
        dir, models::LoadOptions{.allocator = &ctx->allocator()});
    const auto ref = forge::testing::read_reference(dir / "reference");
    const auto vocab = static_cast<std::size_t>(model.config.vocab);

    ASSERT_EQ(model.config.vocab, ref.vocab);
    ASSERT_EQ(model.config.d_model, ref.d_model);
    ASSERT_EQ(model.config.layers, ref.layers);

    for (const auto& p : ref.prompts) {
      SCOPED_TRACE(p.name);
      const auto s = static_cast<Dim>(p.ids.size());
      forge::testing::RowFile ref_file(ref.dir / (p.name + ".logits"), s,
                                       model.config.vocab);
      std::vector<std::vector<double>> ref_rows(static_cast<std::size_t>(s));
      for (Dim i = 0; i < s; ++i) {
        ref_rows[static_cast<std::size_t>(i)] = ref_file.next();
      }

      // append_all_logits with full chunk and chunk=3.
      for (const Dim mc : {s, std::min<Dim>(3, s)}) {
        Decoder dec(ctx, model.config, model.weights, {s, mc});
        std::vector<float> all_logits(static_cast<std::size_t>(s) * vocab);
        dec.append_all_logits(p.ids, all_logits);
        EXPECT_EQ(dec.length(), s);
        for (Dim i = 0; i < s; ++i) {
          const auto off = static_cast<std::size_t>(i) * vocab;
          check_logits_row(
              std::string(variant) + "/" + p.name + " append_all_logits mc=" +
                  std::to_string(mc) + " pos=" + std::to_string(i),
              std::span<const float>(all_logits.data() + off, vocab),
              ref_rows[static_cast<std::size_t>(i)], logits_row, worst_rel);
        }
      }

      // append() id by id: check every position.
      {
        Decoder dec(ctx, model.config, model.weights, {s, s});
        for (Dim i = 0; i < s; ++i) {
          const std::span<const float> got =
              dec.append(std::span<const std::int32_t>(&p.ids[i], 1));
          ASSERT_EQ(dec.length(), i + 1);
          check_logits_row(std::string(variant) + "/" + p.name +
                               " id_by_id pos=" + std::to_string(i),
                           got, ref_rows[static_cast<std::size_t>(i)],
                           logits_row, worst_rel);
        }
      }

      // append() in chunks of 1, 2, 3, 5, and all.
      for (const Dim chunk : {Dim{1}, Dim{2}, Dim{3}, Dim{5}, s}) {
        Decoder dec(ctx, model.config, model.weights, {s, chunk});
        std::span<const float> last;
        for (Dim first = 0; first < s; first += chunk) {
          const Dim n = std::min(chunk, s - first);
          last = dec.append(std::span<const std::int32_t>(
              p.ids.data() + static_cast<std::size_t>(first),
              static_cast<std::size_t>(n)));
        }
        ASSERT_EQ(dec.length(), s);
        check_logits_row(std::string(variant) + "/" + p.name +
                             " chunk=" + std::to_string(chunk),
                         last, ref_rows.back(), logits_row, worst_rel);
      }
    }
  }

  std::printf("metal_decoder error %.3e\n", worst_rel);
}

TEST(MetalDecoderTest, MatchesCachedDecoderOnRandomConfigs) {
  FORGE_METAL_CONTEXT(ctx);

  struct Case {
    const char* name;
    models::DecoderConfig config;
    BiasFlags bias;
    std::uint64_t seed;
  };
  const std::vector<Case> cases = {
      {"gqa_dh2_nobias_tied",
       {37, 8, 2, 4, 2, 2, 19, 40, 1e-6f, 10000.0, true},
       {false, false, false},
       101},
      {"gqa_dh6_allbias_untied",
       {29, 24, 2, 4, 2, 6, 13, 40, 1e-5f, 1e6, false},
       {true, true, true},
       202},
      {"mha_dh6_bq_tied",
       {43, 18, 2, 3, 3, 6, 27, 40, 1e-6f, 10000.0, true},
       {true, false, false},
       303},
      {"gqa_dh64_bk_untied",
       {31, 256, 2, 4, 2, 64, 17, 40, 1e-6f, 10000.0, false},
       {false, true, false},
       404},
      {"gqa_dh64_bv_tied",
       {39, 256, 2, 4, 1, 64, 23, 40, 1e-6f, 50000.0, true},
       {false, false, true},
       505},
      {"mha_dh2_allbias_tied",
       {19, 6, 2, 3, 3, 2, 11, 40, 1e-6f, 10000.0, true},
       {true, true, true},
       606},
  };

  double worst_rel = 0.0;
  for (const auto& tc : cases) {
    SCOPED_TRACE(tc.name);
    BuiltModel m = make_random_model(tc.name, tc.config, tc.seed, tc.bias,
                                     &ctx->allocator());
    constexpr Dim kPromptLen = 5;
    constexpr Dim kGenTokens = 20;
    constexpr Dim kCap = kPromptLen + kGenTokens;
    const auto prompt = make_ids(tc.config, kPromptLen, tc.seed + 77);

    Decoder metal_dec(ctx, m.config, m.weights, {kCap, 2});
    models::CachedDecoderOptions cpu_opts;
    cpu_opts.capacity = kCap;
    cpu_opts.max_chunk = 2;
    models::CachedDecoder cpu_dec(m.config, m.weights, cpu_opts);
    models::KvCache cache(m.config, kCap);

    std::span<const float> m_logits = metal_dec.append(prompt);
    std::span<const float> c_logits = cpu_dec.prefill(cache, prompt);

    for (Dim step = 0; step <= kGenTokens; ++step) {
      std::vector<double> want(c_logits.size());
      std::vector<double> got(m_logits.size());
      for (std::size_t i = 0; i < want.size(); ++i) {
        want[i] = static_cast<double>(c_logits[i]);
        got[i] = static_cast<double>(m_logits[i]);
      }
      const double rel = max_rel_error(got, want);
      worst_rel = std::max(worst_rel, rel);
      const std::string label =
          std::string(tc.name) + " step=" + std::to_string(step);
      const auto report = forge::testing::evaluate_close(
          label.c_str(), got, want, kMetalDecoderRow);
      ASSERT_TRUE(report.pass)
          << label << " rel=" << rel << ": " << report.detail;
      const std::int32_t m_next = argmax_f32(m_logits);
      const std::int32_t c_next = argmax_f32(c_logits);
      ASSERT_EQ(m_next, c_next) << label << " rel=" << rel;

      if (step < kGenTokens) {
        m_logits = metal_dec.append(std::span<const std::int32_t>(&m_next, 1));
        c_logits = cpu_dec.decode(cache, c_next);
      }
    }
  }
  std::printf("metal_decoder vs_cpu error %.3e\n", worst_rel);
}

TEST(MetalDecoderTest, DeterminismAndChunkMultipleBoundaries) {
  FORGE_METAL_CONTEXT(ctx);
  const auto cfg = small_gqa_config();
  BuiltModel m =
      make_random_model("det", cfg, 707, {true, true, true}, &ctx->allocator());
  const auto ids = make_ids(cfg, 10, 708);

  Decoder d1(ctx, m.config, m.weights, {16, 3});
  Decoder d2(ctx, m.config, m.weights, {16, 3});
  const std::span<const float> r1_span = d1.append(ids);
  const std::vector<float> r1(r1_span.begin(), r1_span.end());
  d1.truncate(0);
  const std::span<const float> s1 = d1.append(ids);
  const std::vector<float> ref(s1.begin(), s1.end());
  const std::span<const float> s2 = d2.append(ids);
  expect_same_bits("repeat_same_calls", s2, ref);
  expect_same_bits("truncate0_same_calls", r1, ref);

  // Split on multiples of max_chunk (3): 3 + 6 + 1.
  Decoder d3(ctx, m.config, m.weights, {16, 3});
  d3.append(std::span<const std::int32_t>(ids.data(), 3));
  d3.append(std::span<const std::int32_t>(ids.data() + 3, 6));
  const std::span<const float> s3 =
      d3.append(std::span<const std::int32_t>(ids.data() + 9, 1));
  expect_same_bits("chunk_multiple_split", s3, ref);
}

TEST(MetalDecoderTest, TruncateAndRefusalsPreserveState) {
  FORGE_METAL_CONTEXT(ctx);
  const auto cfg = small_gqa_config();
  BuiltModel m = make_random_model("trunc", cfg, 808, {true, true, true},
                                   &ctx->allocator());
  const auto ids = make_ids(cfg, 9, 809);

  Decoder dec(ctx, m.config, m.weights, {16, 3});
  dec.append(std::span<const std::int32_t>(ids.data(), 4));
  const auto alt = make_ids(cfg, 3, 810);
  dec.append(alt);
  EXPECT_EQ(dec.length(), 7);

  EXPECT_THROW(dec.truncate(-1), std::invalid_argument);
  EXPECT_EQ(dec.length(), 7);
  EXPECT_THROW(dec.truncate(8), std::invalid_argument);
  EXPECT_EQ(dec.length(), 7);

  dec.truncate(4);
  EXPECT_EQ(dec.length(), 4);

  // Refusals leave length and subsequent bits unchanged.
  EXPECT_THROW(dec.append({}), std::invalid_argument);
  EXPECT_EQ(dec.length(), 4);
  const std::int32_t neg_id[1] = {-1};
  const std::int32_t oob_id[1] = {static_cast<std::int32_t>(cfg.vocab)};
  EXPECT_THROW(dec.append(neg_id), std::invalid_argument);
  EXPECT_THROW(dec.append(oob_id), std::invalid_argument);
  EXPECT_EQ(dec.length(), 4);

  std::vector<float> bad_buf(static_cast<std::size_t>(cfg.vocab) - 1);
  EXPECT_THROW(
      dec.append_all_logits(std::span<const std::int32_t>(&ids[4], 1), bad_buf),
      std::invalid_argument);
  EXPECT_THROW(dec.append_all_logits({}, {}), std::invalid_argument);
  std::vector<float> one_buf(static_cast<std::size_t>(cfg.vocab));
  EXPECT_THROW(dec.append_all_logits(oob_id, one_buf), std::invalid_argument);
  EXPECT_EQ(dec.length(), 4);

  const std::span<const float> after =
      dec.append(std::span<const std::int32_t>(ids.data() + 4, 5));

  // Compare with a fresh decoder with the same division (4, then 5).
  Decoder fresh(ctx, m.config, m.weights, {16, 3});
  fresh.append(std::span<const std::int32_t>(ids.data(), 4));
  const std::span<const float> want =
      fresh.append(std::span<const std::int32_t>(ids.data() + 4, 5));
  expect_same_bits("truncate_continue_matches_fresh", after, want);
}

TEST(MetalDecoderTest, ContextLimitAndOverflow) {
  FORGE_METAL_CONTEXT(ctx);
  const auto cfg = small_gqa_config();
  BuiltModel m = make_random_model("limit", cfg, 909, {false, false, false},
                                   &ctx->allocator());
  const auto ids = make_ids(cfg, 8, 910);

  Decoder dec(ctx, m.config, m.weights, {8, 3});
  const std::span<const float> last = dec.append(ids);
  ASSERT_EQ(last.size(), static_cast<std::size_t>(cfg.vocab));
  EXPECT_EQ(dec.length(), 8);

  // Refusal order: empty ids is invalid_argument even when full; overflow with
  // an out-of-range id throws KvCacheOverflow.
  EXPECT_THROW(dec.append({}), std::invalid_argument);
  const std::int32_t bad_id[1] = {static_cast<std::int32_t>(cfg.vocab + 5)};
  EXPECT_THROW(dec.append(bad_id), models::KvCacheOverflow);
  const std::int32_t ok_id[1] = {0};
  EXPECT_THROW(dec.append(ok_id), models::KvCacheOverflow);
  EXPECT_EQ(dec.length(), 8);
}

TEST(MetalDecoderTest, CancelBeforeDuringAndLastChunk) {
  FORGE_METAL_CONTEXT(unused_ctx);
  (void)unused_ctx;

  int seen_cbs = 0;
  int cancel_on = 0;
  std::atomic<bool> cancel{false};
  TestHooks hooks;
  hooks.any_family = testing::any_family();
  hooks.fail_command_buffer = [&] {
    ++seen_cbs;
    if (cancel_on > 0 && seen_cbs == cancel_on) {
      cancel.store(true);
    }
    return false;
  };
  auto ctx = create_context_for_test(hooks);
  const auto cfg = small_gqa_config();
  BuiltModel m = make_random_model("cancel", cfg, 1001, {true, true, true},
                                   &ctx->allocator());
  const auto ids = make_ids(cfg, 10, 1002);

  // Reference uninterrupted run (chunks: 3, 3, 3, 1).
  Decoder ref_dec(ctx, m.config, m.weights, {16, 3});
  const std::span<const float> ref_span = ref_dec.append(ids);
  const std::vector<float> ref(ref_span.begin(), ref_span.end());

  // Cancel set before the call.
  {
    Decoder dec(ctx, m.config, m.weights, {16, 3});
    cancel.store(true);
    seen_cbs = 0;
    cancel_on = 0;
    const std::span<const float> out = dec.append(ids, &cancel);
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(dec.length(), 0);
    EXPECT_EQ(dec.stats().gpu_command_buffers, 0u);
  }

  // Cancel after 2nd chunk (mid-sequence).
  {
    Decoder dec(ctx, m.config, m.weights, {16, 3});
    cancel.store(false);
    seen_cbs = 0;
    cancel_on = 2;
    const std::span<const float> out = dec.append(ids, &cancel);
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(dec.length(), 6);
    EXPECT_EQ(dec.stats().gpu_command_buffers, 2u);

    cancel.store(false);
    cancel_on = 0;
    const std::span<const float> resumed =
        dec.append(std::span<const std::int32_t>(ids.data() + 6, 4));
    EXPECT_EQ(dec.length(), 10);
    expect_same_bits("cancel_mid_resume", resumed, ref);
  }

  // Cancel on the last (4th) chunk: discarded, length stays 9.
  {
    Decoder dec(ctx, m.config, m.weights, {16, 3});
    cancel.store(false);
    seen_cbs = 0;
    cancel_on = 4;
    const std::span<const float> out = dec.append(ids, &cancel);
    EXPECT_TRUE(out.empty());
    EXPECT_EQ(dec.length(), 9);
    EXPECT_EQ(dec.stats().gpu_command_buffers, 4u);

    cancel.store(false);
    cancel_on = 0;
    const std::span<const float> resumed =
        dec.append(std::span<const std::int32_t>(ids.data() + 9, 1));
    EXPECT_EQ(dec.length(), 10);
    expect_same_bits("cancel_last_resume", resumed, ref);
  }
}

TEST(MetalDecoderTest, FailingCommandBufferRecoveryAndCounters) {
  FORGE_METAL_CONTEXT(unused_ctx);
  (void)unused_ctx;

  int seen_cbs = 0;
  int fail_on = 0;
  TestHooks hooks;
  hooks.any_family = testing::any_family();
  hooks.fail_command_buffer = [&] {
    ++seen_cbs;
    return fail_on > 0 && seen_cbs == fail_on;
  };
  auto ctx = create_context_for_test(hooks);
  const auto cfg = small_gqa_config();
  BuiltModel m = make_random_model("fail_cb", cfg, 1101, {true, true, true},
                                   &ctx->allocator());
  const auto ids = make_ids(cfg, 10, 1102);

  Decoder ref_dec(ctx, m.config, m.weights, {16, 3});
  const std::span<const float> ref_span = ref_dec.append(ids);
  const std::vector<float> ref(ref_span.begin(), ref_span.end());

  Decoder dec(ctx, m.config, m.weights, {16, 3});
  seen_cbs = 0;
  fail_on = 3;  // fail on 3rd chunk (after 2 * 3 = 6 ids committed)
  EXPECT_THROW(dec.append(ids), DeviceError);
  EXPECT_EQ(dec.length(), 6);
  EXPECT_EQ(dec.stats().gpu_command_buffers, 2u);
  EXPECT_EQ(dec.stats().gpu_dispatches,
            2u * dispatches_per_chunk(cfg.layers, false));

  fail_on = 0;
  const std::span<const float> resumed =
      dec.append(std::span<const std::int32_t>(ids.data() + 6, 4));
  EXPECT_EQ(dec.length(), 10);
  EXPECT_EQ(dec.stats().gpu_command_buffers, 4u);
  expect_same_bits("fail_cb_resume", resumed, ref);
}

TEST(MetalDecoderTest, RefuseBuffersAboveFirstMiddleAndLast) {
  FORGE_METAL_CONTEXT(unused_ctx);
  (void)unused_ctx;

  // Chosen so rope_cos (64B) is first, gate (1024B) is first middle alloc
  // above 1023B, and tied embedding (32000B) is strictly largest and last.
  const models::DecoderConfig cfg{/*vocab=*/1000,
                                  /*d_model=*/8,
                                  /*layers=*/1,
                                  /*heads=*/2,
                                  /*kv_heads=*/2,
                                  /*d_head=*/4,
                                  /*ffn=*/64,
                                  /*max_positions=*/16,
                                  /*rms_eps=*/1e-6f,
                                  /*rope_base=*/10000.0,
                                  /*tied_embeddings=*/true};
  BuiltModel m = make_random_model("refuse", cfg, 1201, {false, false, false});
  const models::RunnerOptions opts{8, 4};

  for (const std::size_t limit :
       {std::size_t{63}, std::size_t{1023}, std::size_t{31999}}) {
    TestHooks hooks;
    hooks.any_family = testing::any_family();
    hooks.refuse_buffers_above = limit;
    auto ctx = create_context_for_test(hooks);
    const std::size_t before = ctx->allocated_bytes();
    EXPECT_THROW(Decoder(ctx, m.config, m.weights, opts), std::bad_alloc)
        << "limit=" << limit;
    EXPECT_EQ(ctx->allocated_bytes(), before) << "limit=" << limit;
  }
}

TEST(MetalDecoderTest, SharedVsCopiedWeightsAndStats) {
  FORGE_METAL_CONTEXT(ctx);

  for (const bool tied : {true, false}) {
    SCOPED_TRACE(tied ? "tied" : "untied");
    const auto cfg = small_gqa_config(tied);
    BuiltModel cpu_m =
        make_random_model("cpu_w", cfg, 1301, {true, false, true});
    BuiltModel gpu_m = make_random_model(
        "gpu_w", cfg, 1301, {true, false, true}, &ctx->allocator());
    const std::size_t w_bytes = expected_weight_bytes(cpu_m.weights);
    ASSERT_EQ(w_bytes, expected_weight_bytes(gpu_m.weights));

    const models::RunnerOptions opts{12, 4};
    const std::size_t expected_state = Decoder::bytes_required(cfg, opts);
    Decoder d_copied(ctx, cpu_m.config, cpu_m.weights, opts);
    Decoder d_shared(ctx, gpu_m.config, gpu_m.weights, opts);

    const models::RunnerStats sc = d_copied.stats();
    const models::RunnerStats ss = d_shared.stats();
    EXPECT_EQ(sc.state_bytes, expected_state);
    EXPECT_EQ(ss.state_bytes, expected_state);
    EXPECT_EQ(sc.weight_bytes_shared, 0u);
    EXPECT_EQ(sc.weight_bytes_copied, w_bytes);
    EXPECT_EQ(ss.weight_bytes_shared, w_bytes);
    EXPECT_EQ(ss.weight_bytes_copied, 0u);

    const auto ids = make_ids(cfg, 7, 1302);
    expect_same_bits("shared_vs_copied", d_shared.append(ids),
                     d_copied.append(ids));
  }
}

TEST(MetalDecoderTest, BytesRequiredMatchesAllocatedAndBadOptionsNoAlloc) {
  FORGE_METAL_CONTEXT(ctx);
  const auto cfg = small_gqa_config();
  BuiltModel m = make_random_model("alloc_check", cfg, 1401, {true, true, true},
                                   &ctx->allocator());

  const std::size_t before = ctx->allocated_bytes();
  models::DecoderWeights bad_w = m.weights;
  bad_w.layers.pop_back();
  EXPECT_THROW(Decoder(ctx, m.config, bad_w, {8, 4}), std::invalid_argument);
  EXPECT_THROW(Decoder(ctx, m.config, m.weights, {0, 0}),
               std::invalid_argument);
  EXPECT_THROW(Decoder(ctx, m.config, m.weights, {cfg.max_positions + 1, 0}),
               std::invalid_argument);
  EXPECT_THROW(Decoder(ctx, m.config, m.weights, {8, -1}),
               std::invalid_argument);
  EXPECT_EQ(ctx->allocated_bytes(), before);

  const models::RunnerOptions opts{10, 0};
  const std::size_t want_bytes = Decoder::bytes_required(cfg, opts);
  {
    Decoder dec(ctx, m.config, m.weights, opts);
    EXPECT_EQ(dec.max_chunk(), 10);
    EXPECT_EQ(ctx->allocated_bytes(), before + want_bytes);
    EXPECT_EQ(dec.stats().state_bytes, want_bytes);
  }
  EXPECT_EQ(ctx->allocated_bytes(), before);

  Decoder clamped(ctx, m.config, m.weights, {10, 50});
  EXPECT_EQ(clamped.max_chunk(), 10);
}

TEST(MetalDecoderTest, ConcurrentDecodersShareOneContext) {
  FORGE_METAL_CONTEXT(ctx);
  const auto cfg = small_gqa_config();
  BuiltModel m = make_random_model("threads", cfg, 1501, {true, true, true},
                                   &ctx->allocator());
  const auto ids_a = make_ids(cfg, 11, 1502);
  const auto ids_b = make_ids(cfg, 13, 1503);

  std::vector<float> ref_a;
  std::vector<float> ref_b;
  {
    Decoder da(ctx, m.config, m.weights, {16, 4});
    const auto sa = da.append(ids_a);
    ref_a.assign(sa.begin(), sa.end());
    Decoder db(ctx, m.config, m.weights, {16, 3});
    const auto sb = db.append(ids_b);
    ref_b.assign(sb.begin(), sb.end());
  }

  Decoder da(ctx, m.config, m.weights, {16, 4});
  Decoder db(ctx, m.config, m.weights, {16, 3});
  std::vector<float> got_a;
  std::vector<float> got_b;
  std::thread t1([&] {
    const auto s = da.append(ids_a);
    got_a.assign(s.begin(), s.end());
  });
  std::thread t2([&] {
    const auto s = db.append(ids_b);
    got_b.assign(s.begin(), s.end());
  });
  t1.join();
  t2.join();

  expect_same_bits("thread_a", got_a, ref_a);
  expect_same_bits("thread_b", got_b, ref_b);
}

TEST(MetalDecoderTest, OneCommandBufferPerChunk) {
  FORGE_METAL_CONTEXT(ctx);
  const auto cfg = small_gqa_config();
  BuiltModel m = make_random_model("cb_count", cfg, 1601, {true, true, true},
                                   &ctx->allocator());
  const auto ids = make_ids(cfg, 10, 1602);
  Decoder dec(ctx, m.config, m.weights, {32, 3});

  dec.append(std::span<const std::int32_t>(ids.data(), 1));
  EXPECT_EQ(dec.stats().gpu_command_buffers, 1u);

  dec.append(ids);  // 10 ids / chunk 3 => 4 command buffers
  EXPECT_EQ(dec.stats().gpu_command_buffers, 5u);

  std::vector<float> all(static_cast<std::size_t>(10 * cfg.vocab));
  dec.append_all_logits(ids, all);  // 4 more command buffers
  EXPECT_EQ(dec.stats().gpu_command_buffers, 9u);
}

Tensor convert_matrix(const Tensor& src, DType dtype, Allocator* alloc) {
  const Dim in = src.sizes()[0];
  const Dim out = src.sizes()[1];
  const std::size_t count = static_cast<std::size_t>(in) * out;
  const auto* sp = static_cast<const float*>(src.data());
  Tensor dst = alloc != nullptr ? Tensor::empty({in, out}, dtype, alloc)
                                : Tensor::empty({in, out}, dtype);
  if (dtype == DType::F32) {
    std::memcpy(dst.data(), sp, count * sizeof(float));
  } else if (dtype == DType::BF16) {
    auto* dp = static_cast<std::uint16_t*>(dst.data());
    for (std::size_t i = 0; i < count; ++i) dp[i] = quant::f32_to_bf16(sp[i]);
  } else {
    std::vector<float> rows(count);
    for (Dim i = 0; i < in; ++i) {
      for (Dim o = 0; o < out; ++o) {
        rows[static_cast<std::size_t>(o) * in + i] =
            sp[static_cast<std::size_t>(i) * out + o];
      }
    }
    quant::quantize_outputs(dtype, rows, in, out, 0, out,
                            static_cast<std::byte*>(dst.data()));
  }
  return dst;
}

Tensor dequantize_matrix(const Tensor& src, Allocator* alloc) {
  const Dim in = src.sizes()[0];
  const Dim out = src.sizes()[1];
  Tensor dst = alloc != nullptr ? Tensor::empty({in, out}, DType::F32, alloc)
                                : Tensor::empty({in, out}, DType::F32);
  quant::dequantize(src.dtype(), src.data(), in, out,
                    std::span<float>(static_cast<float*>(dst.data()),
                                     static_cast<std::size_t>(in) * out));
  return dst;
}

Tensor copy_f32_vector(const Tensor& src, Allocator* alloc) {
  Tensor dst = alloc != nullptr
                   ? Tensor::empty({src.sizes()[0]}, DType::F32, alloc)
                   : Tensor::empty({src.sizes()[0]}, DType::F32);
  std::memcpy(dst.data(), src.data(), src.byte_size());
  return dst;
}

std::optional<Tensor> copy_opt_f32(const std::optional<Tensor>& src,
                                   Allocator* alloc) {
  return src ? std::optional<Tensor>(copy_f32_vector(*src, alloc))
             : std::nullopt;
}

template <typename DtypeFn>
models::DecoderWeights transform_weights(const models::DecoderWeights& src,
                                         DtypeFn&& choose_dtype,
                                         Allocator* alloc) {
  std::vector<models::DecoderLayerWeights> layers;
  layers.reserve(src.layers.size());
  for (std::size_t l = 0; l < src.layers.size(); ++l) {
    const auto& w = src.layers[l];
    models::DecoderLayerWeights out{
        convert_matrix(w.wq, choose_dtype(l, 0), alloc),
        convert_matrix(w.wk, choose_dtype(l, 1), alloc),
        convert_matrix(w.wv, choose_dtype(l, 2), alloc),
        convert_matrix(w.wo, choose_dtype(l, 3), alloc),
        convert_matrix(w.w_gate, choose_dtype(l, 4), alloc),
        convert_matrix(w.w_up, choose_dtype(l, 5), alloc),
        convert_matrix(w.w_down, choose_dtype(l, 6), alloc),
        copy_f32_vector(w.g1, alloc),
        copy_f32_vector(w.g2, alloc),
        copy_opt_f32(w.bq, alloc),
        copy_opt_f32(w.bk, alloc),
        copy_opt_f32(w.bv, alloc),
    };
    layers.push_back(std::move(out));
  }
  models::DecoderWeights out{
      convert_matrix(src.embedding, choose_dtype(0, 7), alloc),
      std::move(layers),
      copy_f32_vector(src.final_gain, alloc),
  };
  if (src.head) {
    out.head = convert_matrix(*src.head, choose_dtype(0, 8), alloc);
  }
  return out;
}

models::DecoderWeights dequantize_weights(const models::DecoderWeights& src,
                                          Allocator* alloc) {
  std::vector<models::DecoderLayerWeights> layers;
  layers.reserve(src.layers.size());
  for (const auto& w : src.layers) {
    models::DecoderLayerWeights out{
        dequantize_matrix(w.wq, alloc),     dequantize_matrix(w.wk, alloc),
        dequantize_matrix(w.wv, alloc),     dequantize_matrix(w.wo, alloc),
        dequantize_matrix(w.w_gate, alloc), dequantize_matrix(w.w_up, alloc),
        dequantize_matrix(w.w_down, alloc), copy_f32_vector(w.g1, alloc),
        copy_f32_vector(w.g2, alloc),       copy_opt_f32(w.bq, alloc),
        copy_opt_f32(w.bk, alloc),          copy_opt_f32(w.bv, alloc),
    };
    layers.push_back(std::move(out));
  }
  models::DecoderWeights out{dequantize_matrix(src.embedding, alloc),
                             std::move(layers),
                             copy_f32_vector(src.final_gain, alloc)};
  if (src.head) {
    out.head = dequantize_matrix(*src.head, alloc);
  }
  return out;
}

TEST(MetalDecoderTest, QuantizedWeightsMatchDequantizedDecoderAndStats) {
  FORGE_METAL_CONTEXT(ctx);

  struct Case {
    const char* name;
    models::DecoderConfig config;
    BiasFlags bias;
    std::uint64_t seed;
  };
  // Includes sizes that are no multiples of 32 or 64.
  const std::vector<Case> cases = {
      {"small_nonmult_tied",
       {43, 18, 2, 3, 3, 6, 27, 32, 1e-6f, 10000.0, true},
       {true, true, true},
       2001},
      {"panel_nonmult_untied",
       {131, 70, 2, 7, 1, 10, 99, 32, 1e-5f, 10000.0, false},
       {true, false, true},
       2002},
  };

  struct Policy {
    const char* name;
    DType (*pick)(std::size_t layer, int matrix);
  };
  const std::vector<Policy> policies = {
      {"all_bf16", [](std::size_t, int) { return DType::BF16; }},
      {"all_q8", [](std::size_t, int) { return DType::Q8; }},
      {"all_q4", [](std::size_t, int) { return DType::Q4; }},
      {"mixed",
       [](std::size_t layer, int matrix) {
         if (matrix == 7 || matrix == 8 || matrix == 2 || matrix == 6) {
           return DType::Q8;
         }
         return (layer + static_cast<std::size_t>(matrix)) % 3 == 0
                    ? DType::BF16
                    : DType::Q4;
       }},
  };

  double worst_rel = 0.0;
  for (const auto& tc : cases) {
    BuiltModel base = make_random_model(tc.name, tc.config, tc.seed, tc.bias);
    const auto prompt = make_ids(tc.config, 19, tc.seed + 17);
    const models::RunnerOptions opts{32, 5};

    for (const auto& pol : policies) {
      const std::string tag = std::string(tc.name) + "/" + pol.name;
      SCOPED_TRACE(tag);

      models::DecoderWeights q_shared =
          transform_weights(base.weights, pol.pick, &ctx->allocator());
      models::DecoderWeights q_copied =
          transform_weights(base.weights, pol.pick, nullptr);
      models::DecoderWeights f32_deq =
          dequantize_weights(q_copied, &ctx->allocator());

      const std::size_t w_bytes = models::weight_bytes(q_shared);
      ASSERT_EQ(w_bytes, models::weight_bytes(q_copied));

      Decoder d_shared(ctx, tc.config, q_shared, opts);
      Decoder d_copied(ctx, tc.config, q_copied, opts);
      Decoder d_f32(ctx, tc.config, f32_deq, opts);

      const models::RunnerStats ss = d_shared.stats();
      const models::RunnerStats sc = d_copied.stats();
      EXPECT_EQ(ss.weight_bytes_shared, w_bytes) << tag;
      EXPECT_EQ(ss.weight_bytes_copied, 0u) << tag;
      EXPECT_EQ(sc.weight_bytes_shared, 0u) << tag;
      EXPECT_EQ(sc.weight_bytes_copied, w_bytes) << tag;

      const std::span<const float> got_shared = d_shared.append(prompt);
      const std::span<const float> got_copied = d_copied.append(prompt);
      const std::span<const float> want_f32 = d_f32.append(prompt);
      expect_same_bits(tag.c_str(), got_shared, got_copied);
      if (HasFatalFailure()) return;

      std::vector<double> want_d(want_f32.size());
      for (std::size_t i = 0; i < want_f32.size(); ++i) {
        want_d[i] = static_cast<double>(want_f32[i]);
      }
      check_logits_row(tag + " vs_f32_deq", got_shared, want_d,
                       kMetalDecoderRow, worst_rel);

      if (std::strcmp(pol.name, "all_bf16") == 0) {
        expect_same_bits((tag + " bf16_exact_bits").c_str(), got_shared,
                         want_f32);
      }

      // Single-token decode step (m == 1 one-row path).
      const std::int32_t next_id = argmax_f32(got_shared);
      const std::span<const float> dec_shared =
          d_shared.append(std::span<const std::int32_t>(&next_id, 1));
      const std::span<const float> dec_copied =
          d_copied.append(std::span<const std::int32_t>(&next_id, 1));
      const std::span<const float> dec_f32 =
          d_f32.append(std::span<const std::int32_t>(&next_id, 1));
      expect_same_bits((tag + " decode_shared_vs_copied").c_str(), dec_shared,
                       dec_copied);
      if (HasFatalFailure()) return;

      std::vector<double> dec_want_d(dec_f32.size());
      for (std::size_t i = 0; i < dec_f32.size(); ++i) {
        dec_want_d[i] = static_cast<double>(dec_f32[i]);
      }
      check_logits_row(tag + " decode vs_f32_deq", dec_shared, dec_want_d,
                       kMetalDecoderRow, worst_rel);
      if (std::strcmp(pol.name, "all_bf16") == 0) {
        expect_same_bits((tag + " decode bf16_exact_bits").c_str(), dec_shared,
                         dec_f32);
      }
    }
  }
  std::printf("metal_decoder quant vs_f32_deq error %.3e\n", worst_rel);
}

}  // namespace
}  // namespace forge::metal
