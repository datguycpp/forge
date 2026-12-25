// Independent contract tests for KvCache and CachedDecoder, written solely
// from their public headers (kv_cache.hpp and cached_decoder.hpp).
// All logit and KV comparisons are bitwise (std::memcmp).

#include <gtest/gtest.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <forge/allocator.hpp>
#include <forge/dtype.hpp>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/decoder.hpp>
#include <forge/models/kv_cache.hpp>
#include <forge/models/loader.hpp>
#include <forge/ops.hpp>
#include <forge/shape.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// --- Global allocation counter (all replaceable forms) ----------------------

std::atomic<long> g_heap_allocs{0};

void* tracked_alloc(std::size_t n, std::size_t align) {
  g_heap_allocs.fetch_add(1, std::memory_order_relaxed);
  if (n == 0) n = 1;
  if (align <= alignof(std::max_align_t)) return std::malloc(n);
  if (align < sizeof(void*)) align = sizeof(void*);
  void* p = nullptr;
  return posix_memalign(&p, align, n) == 0 ? p : nullptr;
}

void* tracked_alloc_or_throw(std::size_t n, std::size_t align) {
  if (void* p = tracked_alloc(n, align)) return p;
  throw std::bad_alloc();
}

}  // namespace

void* operator new(std::size_t n) { return tracked_alloc_or_throw(n, 0); }
void* operator new[](std::size_t n) { return tracked_alloc_or_throw(n, 0); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  return tracked_alloc(n, 0);
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  return tracked_alloc(n, 0);
}
void* operator new(std::size_t n, std::align_val_t a) {
  return tracked_alloc_or_throw(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
  return tracked_alloc_or_throw(n, static_cast<std::size_t>(a));
}
void* operator new(std::size_t n, std::align_val_t a,
                   const std::nothrow_t&) noexcept {
  return tracked_alloc(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a,
                     const std::nothrow_t&) noexcept {
  return tracked_alloc(n, static_cast<std::size_t>(a));
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t,
                     const std::nothrow_t&) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::align_val_t,
                       const std::nothrow_t&) noexcept {
  std::free(p);
}

namespace forge::contract_testing {
namespace {

using models::CachedDecoder;
using models::CachedDecoderOptions;
using models::DecoderConfig;
using models::DecoderLayerWeights;
using models::DecoderWeights;
using models::DecoderWorkspace;
using models::KvCache;
using models::KvCacheOverflow;

// --- Helpers ----------------------------------------------------------------

// Fills allocated memory with 0xFF (NaN floats) so uninitialized or stale reads
// stand out immediately, and tracks call counts and exact byte totals.
class CountingAllocator final : public Allocator {
 public:
  std::size_t alloc_calls = 0;
  std::size_t dealloc_calls = 0;
  std::size_t live_allocs = 0;
  std::size_t total_alloc_bytes = 0;
  std::size_t live_bytes = 0;
  std::size_t last_alloc_bytes = 0;

  void* allocate(std::size_t n, std::size_t alignment) override {
    void* p = default_cpu_allocator().allocate(n, alignment);
    std::memset(p, 0xFF, n);
    ++alloc_calls;
    ++live_allocs;
    total_alloc_bytes += n;
    live_bytes += n;
    last_alloc_bytes = n;
    return p;
  }

  void deallocate(void* p, std::size_t n,
                  std::size_t alignment) noexcept override {
    ++dealloc_calls;
    --live_allocs;
    live_bytes -= n;
    default_cpu_allocator().deallocate(p, n, alignment);
  }
};

class ThreadCountGuard {
 public:
  explicit ThreadCountGuard(int n) : saved_(ops::num_threads()) {
    ops::set_num_threads(n);
  }
  ~ThreadCountGuard() { ops::set_num_threads(saved_); }
  ThreadCountGuard(const ThreadCountGuard&) = delete;
  ThreadCountGuard& operator=(const ThreadCountGuard&) = delete;

 private:
  int saved_;
};

Tensor new_f32(std::vector<Dim> sizes) {
  return Tensor::empty(std::move(sizes), DType::F32);
}

float* f32_ptr(Tensor& t) { return static_cast<float*>(t.data()); }

bool same_bits(const void* a, const void* b, std::size_t floats) {
  return std::memcmp(a, b, floats * sizeof(float)) == 0;
}

bool same_logits(std::span<const float> got, const std::vector<float>& want,
                 Dim vocab) {
  const auto n = static_cast<std::size_t>(vocab);
  return got.size() == n && want.size() == n &&
         same_bits(got.data(), want.data(), n);
}

struct TestModel {
  std::string name;
  DecoderConfig config;
  DecoderWeights weights;
};

// Same random distribution scheme as decoder_reference.hpp.
TestModel make_random_model(std::string name, const DecoderConfig& c,
                            std::uint64_t seed, bool bias) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  const auto draw = [&](std::vector<Dim> sizes, float scale, float shift) {
    Tensor t = new_f32(std::move(sizes));
    float* p = f32_ptr(t);
    for (Dim i = 0; i < t.numel(); ++i) p[i] = shift + scale * normal(rng);
    return t;
  };
  const auto matrix = [&](Dim in, Dim out) {
    return draw({in, out}, 1.0f / std::sqrt(static_cast<float>(in)), 0.0f);
  };
  const Dim d = c.d_model;
  const Dim kvd = c.kv_heads * c.d_head;
  std::vector<DecoderLayerWeights> layers;
  layers.reserve(static_cast<std::size_t>(c.layers));
  for (Dim l = 0; l < c.layers; ++l) {
    DecoderLayerWeights w{
        matrix(d, d),     matrix(d, kvd),         matrix(d, kvd),
        matrix(d, d),     matrix(d, c.ffn),       matrix(d, c.ffn),
        matrix(c.ffn, d), draw({d}, 0.25f, 1.0f), draw({d}, 0.25f, 1.0f)};
    if (bias) {
      w.bq = draw({d}, 0.5f, 0.0f);
      w.bk = draw({kvd}, 0.5f, 0.0f);
      w.bv = draw({kvd}, 0.5f, 0.0f);
    }
    layers.push_back(std::move(w));
  }
  DecoderWeights weights{draw({d, c.vocab}, 1.0f, 0.0f), std::move(layers),
                         draw({d}, 0.25f, 1.0f)};
  if (!c.tied_embeddings) weights.head = draw({d, c.vocab}, 1.0f, 0.0f);
  return TestModel{std::move(name), c, std::move(weights)};
}

std::vector<std::int32_t> make_ids(const DecoderConfig& c, Dim len,
                                   std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(len));
  const auto vocab = static_cast<std::uint64_t>(c.vocab);
  for (std::int32_t& id : ids) {
    id = static_cast<std::int32_t>(rng() % vocab);
  }
  return ids;
}

const TestModel& tiny_tied_model() {
  static const TestModel m = [] {
    const auto dir = std::filesystem::path(FORGE_TINY_MODEL_DIR) / "tied";
    models::LoadedModel lm = models::load_model(dir);
    return TestModel{"tiny_tied", lm.config, std::move(lm.weights)};
  }();
  return m;
}

const TestModel& tiny_untied_model() {
  static const TestModel m = [] {
    const auto dir = std::filesystem::path(FORGE_TINY_MODEL_DIR) / "untied";
    models::LoadedModel lm = models::load_model(dir);
    return TestModel{"tiny_untied", lm.config, std::move(lm.weights)};
  }();
  return m;
}

const TestModel& rand_gqa_model() {
  static const TestModel m = [] {
    constexpr DecoderConfig kCfg{/*vocab=*/37,
                                 /*d_model=*/24,
                                 /*layers=*/3,
                                 /*heads=*/6,
                                 /*kv_heads=*/2,
                                 /*d_head=*/4,
                                 /*ffn=*/10,
                                 /*max_positions=*/40,
                                 /*rms_eps=*/1e-6f,
                                 /*rope_base=*/1e6,
                                 /*tied_embeddings=*/true};
    return make_random_model("rand_gqa", kCfg, 101, true);
  }();
  return m;
}

const TestModel& rand_mha_model() {
  static const TestModel m = [] {
    constexpr DecoderConfig kCfg{/*vocab=*/29,
                                 /*d_model=*/18,
                                 /*layers=*/2,
                                 /*heads=*/3,
                                 /*kv_heads=*/3,
                                 /*d_head=*/6,
                                 /*ffn=*/14,
                                 /*max_positions=*/36,
                                 /*rms_eps=*/1e-2f,
                                 /*rope_base=*/10000.0,
                                 /*tied_embeddings=*/false};
    return make_random_model("rand_mha", kCfg, 202, false);
  }();
  return m;
}

std::vector<const TestModel*> all_models() {
  return {&tiny_tied_model(), &tiny_untied_model(), &rand_gqa_model(),
          &rand_mha_model()};
}

std::vector<float> decoder_last_logits(const TestModel& m,
                                       std::span<const std::int32_t> ids,
                                       DecoderWorkspace& ws) {
  Tensor out = new_f32({1, m.config.vocab});
  models::decoder_forward(m.config, m.weights, ids, ws, out);
  const auto v = static_cast<std::size_t>(m.config.vocab);
  std::vector<float> res(v);
  std::memcpy(res.data(), out.data(), v * sizeof(float));
  return res;
}

std::vector<float> decoder_all_logits(const TestModel& m,
                                      std::span<const std::int32_t> ids,
                                      DecoderWorkspace& ws) {
  const auto rows = static_cast<Dim>(ids.size());
  const auto v = static_cast<std::size_t>(m.config.vocab);
  Tensor out = new_f32({rows, m.config.vocab});
  models::decoder_forward(m.config, m.weights, ids, ws, out);
  const auto total = static_cast<std::size_t>(rows) * v;
  std::vector<float> res(total);
  std::memcpy(res.data(), out.data(), total * sizeof(float));
  return res;
}

std::vector<float> decoder_last_logits(const TestModel& m,
                                       std::span<const std::int32_t> ids) {
  DecoderWorkspace ws(m.config, static_cast<Dim>(ids.size()));
  return decoder_last_logits(m, ids, ws);
}

std::int32_t argmax(std::span<const float> logits) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > logits[best]) best = i;
  }
  return static_cast<std::int32_t>(best);
}

std::vector<Dim> test_lengths(const DecoderConfig& c) {
  std::vector<Dim> lens{1, 2, 3, 7, 8, 9, 31, 33, c.max_positions};
  lens.erase(std::remove_if(lens.begin(), lens.end(),
                            [&](Dim s) { return s > c.max_positions; }),
             lens.end());
  return lens;
}

struct CacheSnapshot {
  Dim length = 0;
  std::vector<float> keys;
  std::vector<float> values;
};

CacheSnapshot snapshot_cache(const KvCache& cache) {
  const DecoderConfig& c = cache.config();
  const Dim len = cache.length();
  const auto dh = static_cast<std::size_t>(c.d_head);
  const auto total = static_cast<std::size_t>(c.layers) *
                     static_cast<std::size_t>(c.kv_heads) *
                     static_cast<std::size_t>(len) * dh;
  CacheSnapshot snap;
  snap.length = len;
  snap.keys.resize(total);
  snap.values.resize(total);
  std::size_t off = 0;
  for (Dim l = 0; l < c.layers; ++l) {
    for (Dim h = 0; h < c.kv_heads; ++h) {
      for (Dim p = 0; p < len; ++p) {
        cache.read_key(l, h, p, std::span<float>(snap.keys.data() + off, dh));
        cache.read_value(l, h, p,
                         std::span<float>(snap.values.data() + off, dh));
        off += dh;
      }
    }
  }
  return snap;
}

void expect_snapshot_equal(const KvCache& cache, const CacheSnapshot& snap,
                           const char* label) {
  ASSERT_EQ(cache.length(), snap.length) << label;
  const CacheSnapshot now = snapshot_cache(cache);
  ASSERT_EQ(now.keys.size(), snap.keys.size()) << label;
  EXPECT_TRUE(same_bits(now.keys.data(), snap.keys.data(), snap.keys.size()))
      << label << " (keys)";
  EXPECT_TRUE(
      same_bits(now.values.data(), snap.values.data(), snap.values.size()))
      << label << " (values)";
}

void expect_unreadable(const KvCache& cache, Dim layer, Dim kv_head, Dim pos) {
  constexpr float kSentinel = -123.25f;
  const auto dh = static_cast<std::size_t>(cache.config().d_head);
  std::vector<float> buf(dh, kSentinel);
  EXPECT_THROW(cache.read_key(layer, kv_head, pos, buf), std::invalid_argument);
  for (const float v : buf) EXPECT_EQ(v, kSentinel);
  EXPECT_THROW(cache.read_value(layer, kv_head, pos, buf),
               std::invalid_argument);
  for (const float v : buf) EXPECT_EQ(v, kSentinel);
}

// --- 1. Single-call prefill matches decoder_forward -------------------------

TEST(CachedContract, PrefillSingleCallMatchesDecoder) {
  for (const TestModel* m : all_models()) {
    SCOPED_TRACE(m->name);
    const DecoderConfig& c = m->config;
    DecoderWorkspace ws(c, c.max_positions);
    CachedDecoderOptions opts;
    opts.capacity = c.max_positions;
    CachedDecoder decoder(c, m->weights, opts);
    KvCache cache(c, c.max_positions);

    for (const Dim len : test_lengths(c)) {
      SCOPED_TRACE(len);
      cache.reset();
      const auto ids = make_ids(c, len, 1000 + static_cast<std::uint64_t>(len));
      const std::span<const float> got = decoder.prefill(cache, ids);
      ASSERT_EQ(cache.length(), len);
      const std::vector<float> want = decoder_last_logits(*m, ids, ws);
      EXPECT_TRUE(same_logits(got, want, c.vocab));
    }
  }
}

// --- 2. Random splits and max_chunk values match decoder_forward ------------

TEST(CachedContract, RandomSplitsAndMaxChunksMatchDecoder) {
  for (const TestModel* m : all_models()) {
    SCOPED_TRACE(m->name);
    const DecoderConfig& c = m->config;
    DecoderWorkspace ws(c, c.max_positions);
    const std::vector<Dim> max_chunks{1, 2, 3, 7, 64, c.max_positions + 17};

    // One sequence per length, reused across max_chunk values. decoder_forward
    // with n = len gives all prefix rows bitwise identical to n = 1.
    for (const Dim len : test_lengths(c)) {
      SCOPED_TRACE(len);
      const auto ids = make_ids(c, len, 2000 + static_cast<std::uint64_t>(len));
      const std::vector<float> all_ref = decoder_all_logits(*m, ids, ws);
      const auto vocab = static_cast<std::size_t>(c.vocab);
      const auto ref_for = [&](Dim prefix_len) -> const float* {
        return all_ref.data() +
               static_cast<std::size_t>(prefix_len - 1) * vocab;
      };

      // Single-call baseline snapshot for stored K/V equality.
      CachedDecoderOptions base_opts;
      base_opts.capacity = len;
      CachedDecoder base_dec(c, m->weights, base_opts);
      KvCache base_cache(c, len);
      const std::span<const float> base_logits =
          base_dec.prefill(base_cache, ids);
      EXPECT_TRUE(same_bits(base_logits.data(), ref_for(len), vocab));
      const CacheSnapshot base_kv = snapshot_cache(base_cache);

      for (const Dim mc : max_chunks) {
        SCOPED_TRACE(mc);
        CachedDecoderOptions opts;
        opts.capacity = len;
        opts.max_chunk = mc;
        CachedDecoder decoder(c, m->weights, opts);
        EXPECT_EQ(decoder.max_chunk(), std::min(mc, len));

        KvCache cache(c, len);
        std::mt19937_64 rng(3000 + static_cast<std::uint64_t>(len) * 100 +
                            static_cast<std::uint64_t>(mc));
        Dim pos = 0;
        while (pos < len) {
          const Dim rem = len - pos;
          const bool use_decode = (rng() % 3 == 0);
          std::span<const float> got;
          Dim step = 0;
          if (use_decode) {
            step = 1;
            got = decoder.decode(cache, ids[static_cast<std::size_t>(pos)]);
          } else {
            const Dim max_step = std::min(rem, Dim{11});
            step = static_cast<Dim>(
                1 + (rng() % static_cast<std::uint64_t>(max_step)));
            got = decoder.prefill(
                cache, std::span<const std::int32_t>(
                           ids.data() + static_cast<std::size_t>(pos),
                           static_cast<std::size_t>(step)));
          }
          pos += step;
          ASSERT_EQ(cache.length(), pos);
          ASSERT_EQ(got.size(), vocab);
          EXPECT_TRUE(same_bits(got.data(), ref_for(pos), vocab));
        }
        expect_snapshot_equal(cache, base_kv, "split KV equals single prefill");
      }
    }
  }
}

// --- 3. Greedy generation up to cache limit ---------------------------------

TEST(CachedContract, GreedyGenerationUpToLimit) {
  const auto check_stepwise = [](const TestModel& m, Dim limit) {
    SCOPED_TRACE(m.name);
    SCOPED_TRACE(limit);
    const DecoderConfig& c = m.config;
    const Dim prompt_len = std::min(Dim{3}, limit);
    std::vector<std::int32_t> seq = make_ids(c, prompt_len, 4000);
    std::vector<std::int32_t> uncached_seq = seq;

    CachedDecoderOptions opts;
    opts.capacity = limit;
    opts.max_chunk = 2;
    CachedDecoder decoder(c, m.weights, opts);
    KvCache cache(c, limit);
    DecoderWorkspace ws(c, limit);

    std::span<const float> cached_logits = decoder.prefill(cache, seq);
    std::vector<float> uncached_logits =
        decoder_last_logits(m, uncached_seq, ws);
    ASSERT_TRUE(same_logits(cached_logits, uncached_logits, c.vocab));

    while (cache.length() < limit) {
      const std::int32_t next_cached = argmax(cached_logits);
      const std::int32_t next_uncached = argmax(uncached_logits);
      ASSERT_EQ(next_cached, next_uncached);
      seq.push_back(next_cached);
      uncached_seq.push_back(next_uncached);
      cached_logits = decoder.decode(cache, next_cached);
      uncached_logits = decoder_last_logits(m, uncached_seq, ws);
      ASSERT_TRUE(same_logits(cached_logits, uncached_logits, c.vocab));
      ASSERT_EQ(cache.length(), static_cast<Dim>(seq.size()));
    }

    EXPECT_EQ(cache.length(), limit);
    const CacheSnapshot full = snapshot_cache(cache);
    EXPECT_THROW(decoder.decode(cache, 0), KvCacheOverflow);
    expect_snapshot_equal(cache, full, "overflow after greedy limit");
  };

  // For full-context tiny models, compare all recorded cached steps against a
  // single full-sequence decoder_forward call: bitwise equality of every row
  // implies identical argmax choices at every step by induction.
  const auto check_batched = [](const TestModel& m, Dim limit) {
    SCOPED_TRACE(m.name);
    SCOPED_TRACE(limit);
    const DecoderConfig& c = m.config;
    const auto vocab = static_cast<std::size_t>(c.vocab);
    const Dim prompt_len = std::min(Dim{3}, limit);
    std::vector<std::int32_t> seq = make_ids(c, prompt_len, 4000);

    CachedDecoderOptions opts;
    opts.capacity = limit;
    opts.max_chunk = 2;
    CachedDecoder decoder(c, m.weights, opts);
    KvCache cache(c, limit);
    DecoderWorkspace ws(c, limit);

    std::vector<std::vector<float>> cached_steps;
    std::span<const float> logits = decoder.prefill(cache, seq);
    ASSERT_EQ(logits.size(), vocab);
    cached_steps.emplace_back(logits.begin(), logits.end());

    while (cache.length() < limit) {
      const std::int32_t next = argmax(logits);
      seq.push_back(next);
      logits = decoder.decode(cache, next);
      ASSERT_EQ(logits.size(), vocab);
      ASSERT_EQ(cache.length(), static_cast<Dim>(seq.size()));
      cached_steps.emplace_back(logits.begin(), logits.end());
    }

    const std::vector<float> all_ref = decoder_all_logits(m, seq, ws);
    for (std::size_t step = 0; step < cached_steps.size(); ++step) {
      const std::size_t pos = static_cast<std::size_t>(prompt_len) + step - 1;
      const float* ref_row = all_ref.data() + pos * vocab;
      EXPECT_TRUE(same_bits(cached_steps[step].data(), ref_row, vocab))
          << "step " << step;
      EXPECT_EQ(argmax(cached_steps[step]),
                argmax(std::span<const float>(ref_row, vocab)))
          << "step " << step;
    }

    EXPECT_EQ(cache.length(), limit);
    const CacheSnapshot full = snapshot_cache(cache);
    EXPECT_THROW(decoder.decode(cache, 0), KvCacheOverflow);
    expect_snapshot_equal(cache, full, "overflow after greedy limit");
  };

  check_stepwise(rand_gqa_model(), rand_gqa_model().config.max_positions);
  check_stepwise(rand_mha_model(), rand_mha_model().config.max_positions);
  check_stepwise(tiny_tied_model(), 24);
  check_stepwise(tiny_untied_model(), 24);
  check_batched(tiny_tied_model(), tiny_tied_model().config.max_positions);
  check_batched(tiny_untied_model(), tiny_untied_model().config.max_positions);
}

// --- 4. Capacity limits and overflows ---------------------------------------

TEST(CachedContract, CapacityLimitsAndOverflows) {
  const TestModel& m = rand_gqa_model();
  const DecoderConfig& c = m.config;

  // Invalid capacities and max_chunk values.
  for (const Dim bad_cap : {Dim{0}, Dim{-1}, Dim{-100}, c.max_positions + 1}) {
    EXPECT_THROW(KvCache(c, bad_cap), std::invalid_argument);
    EXPECT_THROW(KvCache::bytes_required(c, bad_cap), std::invalid_argument);
    CachedDecoderOptions opts;
    opts.capacity = bad_cap;
    EXPECT_THROW(CachedDecoder(c, m.weights, opts), std::invalid_argument);
    EXPECT_THROW(CachedDecoder::bytes_required(c, opts), std::invalid_argument);
  }
  for (const Dim bad_mc : {Dim{0}, Dim{-1}, Dim{-50}}) {
    CachedDecoderOptions opts;
    opts.capacity = 8;
    opts.max_chunk = bad_mc;
    EXPECT_THROW(CachedDecoder(c, m.weights, opts), std::invalid_argument);
    EXPECT_THROW(CachedDecoder::bytes_required(c, opts), std::invalid_argument);
  }

  // capacity = 1.
  {
    CachedDecoderOptions opts;
    opts.capacity = 1;
    CachedDecoder dec(c, m.weights, opts);
    KvCache cache(c, 1);
    EXPECT_EQ(cache.capacity(), 1);
    EXPECT_EQ(dec.capacity(), 1);
    EXPECT_EQ(dec.max_chunk(), 1);
    const auto one = make_ids(c, 1, 5001);
    EXPECT_TRUE(same_logits(dec.decode(cache, one[0]),
                            decoder_last_logits(m, one), c.vocab));
    EXPECT_THROW(dec.decode(cache, 0), KvCacheOverflow);
    EXPECT_THROW(dec.prefill(cache, one), KvCacheOverflow);
    EXPECT_EQ(cache.length(), 1);
  }

  // capacity = max_positions.
  {
    CachedDecoderOptions opts;
    opts.capacity = c.max_positions;
    CachedDecoder dec(c, m.weights, opts);
    KvCache cache(c, c.max_positions);
    const auto full_ids = make_ids(c, c.max_positions, 5002);
    EXPECT_TRUE(same_logits(dec.prefill(cache, full_ids),
                            decoder_last_logits(m, full_ids), c.vocab));
    EXPECT_THROW(dec.decode(cache, 0), KvCacheOverflow);
    EXPECT_THROW(
        dec.prefill(cache, std::span<const std::int32_t>(full_ids.data(), 1)),
        KvCacheOverflow);
    EXPECT_EQ(cache.length(), c.max_positions);
  }

  // decoder.capacity() < cache.capacity(), including cache already longer than
  // decoder.capacity().
  {
    CachedDecoderOptions small_opts;
    small_opts.capacity = 5;
    CachedDecoder small_dec(c, m.weights, small_opts);
    CachedDecoderOptions big_opts;
    big_opts.capacity = 12;
    CachedDecoder big_dec(c, m.weights, big_opts);
    KvCache big_cache(c, 12);

    const auto ids4 = make_ids(c, 4, 5003);
    big_cache.reset();
    small_dec.prefill(big_cache, ids4);
    EXPECT_THROW(small_dec.prefill(
                     big_cache, std::span<const std::int32_t>(ids4.data(), 2)),
                 KvCacheOverflow);
    EXPECT_EQ(big_cache.length(), 4);
    // Exact fit up to decoder capacity works.
    small_dec.decode(big_cache, ids4[0]);
    EXPECT_EQ(big_cache.length(), 5);
    // Overflow by 1 via decode.
    EXPECT_THROW(small_dec.decode(big_cache, ids4[0]), KvCacheOverflow);

    // Grow cache past small_dec.capacity(); any non-empty call overflows.
    big_dec.prefill(big_cache, std::span<const std::int32_t>(ids4.data(), 3));
    ASSERT_EQ(big_cache.length(), 8);
    const CacheSnapshot snap = snapshot_cache(big_cache);
    EXPECT_THROW(small_dec.decode(big_cache, 0), KvCacheOverflow);
    EXPECT_THROW(small_dec.prefill(
                     big_cache, std::span<const std::int32_t>(ids4.data(), 1)),
                 KvCacheOverflow);
    expect_snapshot_equal(big_cache, snap, "cache longer than decoder");
  }

  // cache.capacity() < decoder.capacity().
  {
    CachedDecoderOptions big_opts;
    big_opts.capacity = 12;
    CachedDecoder big_dec(c, m.weights, big_opts);
    KvCache small_cache(c, 5);
    const auto ids6 = make_ids(c, 6, 5004);
    EXPECT_THROW(big_dec.prefill(small_cache, ids6), KvCacheOverflow);
    EXPECT_EQ(small_cache.length(), 0);
    big_dec.prefill(small_cache, std::span<const std::int32_t>(ids6.data(), 4));
    EXPECT_THROW(big_dec.prefill(small_cache, std::span<const std::int32_t>(
                                                  ids6.data() + 4, 2)),
                 KvCacheOverflow);
    big_dec.decode(small_cache, ids6[4]);
    EXPECT_EQ(small_cache.length(), 5);
    EXPECT_THROW(big_dec.decode(small_cache, ids6[5]), KvCacheOverflow);
    EXPECT_EQ(small_cache.length(), 5);
  }
}

// --- 5. Refusal ordering and state preservation -----------------------------

TEST(CachedContract, ConstructorRefusalsDoNotAllocate) {
  const TestModel& m = rand_gqa_model();
  const DecoderConfig& c = m.config;
  CountingAllocator alloc;

  // Bad config.
  DecoderConfig bad_cfg = c;
  bad_cfg.kv_heads = bad_cfg.heads + 1;
  EXPECT_THROW(KvCache(bad_cfg, 4, &alloc), std::invalid_argument);
  EXPECT_THROW(KvCache::bytes_required(bad_cfg, 4), std::invalid_argument);
  EXPECT_EQ(alloc.alloc_calls, 0u);

  // Bad capacity.
  EXPECT_THROW(KvCache(c, 0, &alloc), std::invalid_argument);
  EXPECT_THROW(KvCache(c, c.max_positions + 1, &alloc), std::invalid_argument);
  EXPECT_EQ(alloc.alloc_calls, 0u);

  // Overflowing byte size.
  DecoderConfig huge = c;
  huge.max_positions = std::numeric_limits<Dim>::max();
  huge.ffn = std::numeric_limits<Dim>::max() / 2;
  EXPECT_THROW(KvCache::bytes_required(huge, huge.max_positions),
               std::invalid_argument);
  EXPECT_THROW(KvCache(huge, huge.max_positions, &alloc),
               std::invalid_argument);
  CachedDecoderOptions huge_opts;
  huge_opts.capacity = huge.max_positions;
  huge_opts.max_chunk = 4;
  huge_opts.allocator = &alloc;
  EXPECT_THROW(CachedDecoder::bytes_required(huge, huge_opts),
               std::invalid_argument);
  EXPECT_THROW(CachedDecoder(huge, m.weights, huge_opts),
               std::invalid_argument);
  EXPECT_EQ(alloc.alloc_calls, 0u);

  // Bad weights.
  DecoderWeights bad_w = m.weights;
  bad_w.layers.pop_back();
  CachedDecoderOptions opts;
  opts.capacity = 4;
  opts.allocator = &alloc;
  EXPECT_THROW(CachedDecoder(c, bad_w, opts), std::invalid_argument);
  EXPECT_EQ(alloc.alloc_calls, 0u);

  // Bad options on CachedDecoder.
  opts.capacity = 0;
  EXPECT_THROW(CachedDecoder(c, m.weights, opts), std::invalid_argument);
  opts.capacity = 4;
  opts.max_chunk = 0;
  EXPECT_THROW(CachedDecoder(c, m.weights, opts), std::invalid_argument);
  EXPECT_EQ(alloc.alloc_calls, 0u);
}

TEST(CachedContract, ReadKeyAndValueRefusalsWriteNothing) {
  const TestModel& m = rand_gqa_model();
  const DecoderConfig& c = m.config;
  CachedDecoderOptions opts;
  opts.capacity = 8;
  CachedDecoder dec(c, m.weights, opts);
  KvCache cache(c, 8);
  dec.prefill(cache, make_ids(c, 3, 6001));

  constexpr float kSentinel = 42.5f;
  const auto dh = static_cast<std::size_t>(c.d_head);
  const auto check_bad = [&](Dim layer, Dim kv_head, Dim pos,
                             std::size_t size) {
    std::vector<float> buf(size, kSentinel);
    EXPECT_THROW(cache.read_key(layer, kv_head, pos, buf),
                 std::invalid_argument);
    for (const float v : buf) EXPECT_EQ(v, kSentinel);
    EXPECT_THROW(cache.read_value(layer, kv_head, pos, buf),
                 std::invalid_argument);
    for (const float v : buf) EXPECT_EQ(v, kSentinel);
  };

  check_bad(-1, 0, 0, dh);
  check_bad(c.layers, 0, 0, dh);
  check_bad(0, -1, 0, dh);
  check_bad(0, c.kv_heads, 0, dh);
  check_bad(0, 0, -1, dh);
  check_bad(0, 0, 3, dh);
  check_bad(0, 0, 7, dh);
  check_bad(0, 0, 0, dh - 1);
  check_bad(0, 0, 0, dh + 1);
  check_bad(0, 0, 0, 0);
}

TEST(CachedContract, RefusalsOrderAndStatePreservation) {
  const TestModel& m = rand_gqa_model();
  const DecoderConfig& c = m.config;
  CachedDecoderOptions opts;
  opts.capacity = 6;
  opts.max_chunk = 3;
  CachedDecoder dec(c, m.weights, opts);
  KvCache cache(c, 6);

  const auto prefix = make_ids(c, 4, 6010);
  const auto cont = make_ids(c, 2, 6011);
  std::vector<std::int32_t> full_seq = prefix;
  full_seq.insert(full_seq.end(), cont.begin(), cont.end());
  const std::vector<float> expected_cont = decoder_last_logits(m, full_seq);

  dec.prefill(cache, prefix);
  const CacheSnapshot snap = snapshot_cache(cache);

  // Empty ids.
  EXPECT_THROW(dec.prefill(cache, {}), std::invalid_argument);
  expect_snapshot_equal(cache, snap, "after empty ids");

  // Out-of-range ids at start, middle, and end.
  for (const std::int32_t bad_id :
       {std::int32_t{-1}, static_cast<std::int32_t>(c.vocab),
        std::numeric_limits<std::int32_t>::min(),
        std::numeric_limits<std::int32_t>::max()}) {
    EXPECT_THROW(dec.decode(cache, bad_id), std::invalid_argument);
    expect_snapshot_equal(cache, snap, "after bad decode id");
    const std::int32_t b0[2] = {bad_id, 0};
    const std::int32_t b1[2] = {0, bad_id};
    EXPECT_THROW(dec.prefill(cache, b0), std::invalid_argument);
    expect_snapshot_equal(cache, snap, "after bad prefill id[0]");
    EXPECT_THROW(dec.prefill(cache, b1), std::invalid_argument);
    expect_snapshot_equal(cache, snap, "after bad prefill id[1]");
  }

  // Config mismatch on every single field.
  using Mut = void (*)(DecoderConfig&);
  const std::pair<const char*, Mut> changes[] = {
      {"vocab", [](DecoderConfig& x) { x.vocab += 1; }},
      {"d_model_heads",
       [](DecoderConfig& x) {
         x.heads += 2;
         x.d_model = x.heads * x.d_head;
       }},
      {"d_model_d_head",
       [](DecoderConfig& x) {
         x.d_head += 2;
         x.d_model = x.heads * x.d_head;
       }},
      {"heads_d_head",
       [](DecoderConfig& x) {
         x.heads = 4;
         x.d_head = 6;
       }},
      {"layers", [](DecoderConfig& x) { x.layers -= 1; }},
      {"kv_heads", [](DecoderConfig& x) { x.kv_heads = 3; }},
      {"ffn", [](DecoderConfig& x) { x.ffn += 1; }},
      {"max_positions", [](DecoderConfig& x) { x.max_positions -= 1; }},
      {"rms_eps", [](DecoderConfig& x) { x.rms_eps *= 2.0f; }},
      {"rope_base", [](DecoderConfig& x) { x.rope_base *= 2.0; }},
      {"tied_embeddings",
       [](DecoderConfig& x) { x.tied_embeddings = !x.tied_embeddings; }},
  };
  for (const auto& [field, change] : changes) {
    SCOPED_TRACE(field);
    DecoderConfig other = c;
    change(other);
    KvCache other_cache(other, 6);
    const std::int32_t ok_id = 0;
    EXPECT_THROW(dec.decode(other_cache, ok_id), std::invalid_argument);
    EXPECT_EQ(other_cache.length(), 0);
    // Precedence: mismatched config checked before overflow.
    std::vector<std::int32_t> too_many(10, 0);
    EXPECT_THROW(dec.prefill(other_cache, too_many), std::invalid_argument);
    EXPECT_EQ(other_cache.length(), 0);
  }

  // Precedence: empty ids checked before overflow even when cache is longer
  // than decoder.capacity().
  {
    CachedDecoderOptions tiny_opts;
    tiny_opts.capacity = 2;
    CachedDecoder tiny_dec(c, m.weights, tiny_opts);
    ASSERT_GT(cache.length(), tiny_dec.capacity());
    EXPECT_THROW(tiny_dec.prefill(cache, {}), std::invalid_argument);
    expect_snapshot_equal(cache, snap, "after empty ids on longer cache");
  }

  // Precedence: overflow checked before bad id (prefill and decode).
  {
    const std::int32_t bad_overflow[3] = {-1, -2, -3};
    EXPECT_THROW(dec.prefill(cache, bad_overflow), KvCacheOverflow);
    expect_snapshot_equal(cache, snap, "after overflow+bad prefill");

    KvCache full_cache(c, 4);
    dec.prefill(full_cache, prefix);
    const CacheSnapshot full_snap = snapshot_cache(full_cache);
    EXPECT_THROW(dec.decode(full_cache, -1), KvCacheOverflow);
    expect_snapshot_equal(full_cache, full_snap, "after overflow+bad decode");
  }

  // Precedence: moved-from decoder / cache checked before overflow.
  {
    std::vector<std::int32_t> too_many(20, 0);
    CachedDecoder moved_dec = std::move(dec);
    // NOLINTBEGIN(bugprone-use-after-move)
    EXPECT_THROW(dec.prefill(cache, too_many), std::invalid_argument);
    EXPECT_THROW(dec.decode(cache, 0), std::invalid_argument);
    // NOLINTEND(bugprone-use-after-move)
    dec = std::move(moved_dec);
    expect_snapshot_equal(cache, snap, "after moved-from decoder");

    KvCache moved_cache = std::move(cache);
    // NOLINTBEGIN(bugprone-use-after-move)
    EXPECT_THROW(dec.prefill(cache, too_many), std::invalid_argument);
    EXPECT_THROW(dec.decode(cache, 0), std::invalid_argument);
    // NOLINTEND(bugprone-use-after-move)
    cache = std::move(moved_cache);
    expect_snapshot_equal(cache, snap, "after moved-from cache");
  }

  // After all refusals, continuation still produces the exact expected bits.
  EXPECT_TRUE(same_logits(dec.prefill(cache, cont), expected_cont, c.vocab));
}

// --- 6. truncate and reset --------------------------------------------------

TEST(CachedContract, TruncateAndReset) {
  const TestModel& m = rand_gqa_model();
  const DecoderConfig& c = m.config;
  CachedDecoderOptions opts;
  opts.capacity = 24;
  opts.max_chunk = 3;
  CachedDecoder dec(c, m.weights, opts);
  KvCache cache(c, 24);
  DecoderWorkspace ws(c, 24);

  const Dim initial_len = 14;
  const auto initial_ids = make_ids(c, initial_len, 7001);
  const auto tail_ids = make_ids(c, 5, 7002);

  for (const Dim cut : {Dim{0}, Dim{1}, Dim{5}, initial_len - 1, initial_len}) {
    SCOPED_TRACE(cut);
    cache.reset();
    ASSERT_EQ(cache.length(), 0);
    expect_unreadable(cache, 0, 0, 0);

    dec.prefill(cache, initial_ids);
    const CacheSnapshot before = snapshot_cache(cache);

    // Bad truncate arguments leave everything unchanged.
    for (const Dim bad : {Dim{-1}, std::numeric_limits<Dim>::min(),
                          initial_len + 1, cache.capacity() + 1}) {
      EXPECT_THROW(cache.truncate(bad), std::invalid_argument);
      expect_snapshot_equal(cache, before, "after bad truncate");
    }

    cache.truncate(cut);
    ASSERT_EQ(cache.length(), cut);

    // Cut positions cannot be read.
    if (cut < initial_len) {
      expect_unreadable(cache, 0, 0, cut);
      expect_unreadable(cache, c.layers - 1, c.kv_heads - 1, initial_len - 1);
    }

    // Continuation via decode + prefill matches a fresh run.
    std::vector<std::int32_t> seq(
        initial_ids.begin(),
        initial_ids.begin() + static_cast<std::ptrdiff_t>(cut));
    for (std::size_t i = 0; i < tail_ids.size(); ++i) {
      seq.push_back(tail_ids[i]);
      std::span<const float> got;
      if (i < 2) {
        got = dec.decode(cache, tail_ids[i]);
      } else {
        const auto rem = tail_ids.size() - i;
        seq.insert(seq.end(),
                   tail_ids.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                   tail_ids.end());
        got = dec.prefill(
            cache, std::span<const std::int32_t>(tail_ids.data() + i, rem));
        i = tail_ids.size();
      }
      EXPECT_TRUE(same_logits(got, decoder_last_logits(m, seq, ws), c.vocab));
    }
  }

  // reset() behaves as truncate(0) and allows a fresh sequence.
  cache.reset();
  EXPECT_EQ(cache.length(), 0);
  expect_unreadable(cache, 0, 0, 0);
  EXPECT_TRUE(same_logits(dec.prefill(cache, tail_ids),
                          decoder_last_logits(m, tail_ids, ws), c.vocab));
}

// --- 7. Interleaved caches and switched decoders ----------------------------

TEST(CachedContract, InterleavedCachesAndSwitchedDecoders) {
  const TestModel& m = rand_gqa_model();
  const DecoderConfig& c = m.config;
  DecoderWorkspace ws(c, 24);

  CachedDecoderOptions opts1;
  opts1.capacity = 24;
  opts1.max_chunk = 3;
  CachedDecoder dec1(c, m.weights, opts1);

  KvCache cache_a(c, 24);
  KvCache cache_b(c, 24);
  const auto seq_a = make_ids(c, 12, 8001);
  const auto seq_b = make_ids(c, 12, 8002);

  // Interleave prefill and decode between cache_a and cache_b.
  std::size_t pa = 0;
  std::size_t pb = 0;
  const auto step_cache = [&](KvCache& cache,
                              const std::vector<std::int32_t>& seq,
                              std::size_t& pos, std::size_t count) {
    const std::span<const float> got =
        (count == 1) ? dec1.decode(cache, seq[pos])
                     : dec1.prefill(cache, std::span<const std::int32_t>(
                                               seq.data() + pos, count));
    pos += count;
    ASSERT_EQ(cache.length(), static_cast<Dim>(pos));
    EXPECT_TRUE(
        same_logits(got,
                    decoder_last_logits(
                        m, std::span<const std::int32_t>(seq.data(), pos), ws),
                    c.vocab));
  };

  step_cache(cache_a, seq_a, pa, 4);
  step_cache(cache_b, seq_b, pb, 2);
  step_cache(cache_a, seq_a, pa, 1);
  step_cache(cache_b, seq_b, pb, 5);
  step_cache(cache_a, seq_a, pa, 3);
  step_cache(cache_b, seq_b, pb, 1);
  step_cache(cache_a, seq_a, pa, 4);
  step_cache(cache_b, seq_b, pb, 4);

  // Continue a single cache with a second and third decoder with different
  // max_chunk and capacity.
  CachedDecoderOptions opts2;
  opts2.capacity = 20;
  opts2.max_chunk = 1;
  CachedDecoder dec2(c, m.weights, opts2);
  CachedDecoderOptions opts3;
  opts3.capacity = 24;
  opts3.max_chunk = 16;
  CachedDecoder dec3(c, m.weights, opts3);

  KvCache shared(c, 24);
  const auto full = make_ids(c, 18, 8003);
  EXPECT_TRUE(same_logits(
      dec1.prefill(shared, std::span<const std::int32_t>(full.data(), 5)),
      decoder_last_logits(m, std::span<const std::int32_t>(full.data(), 5), ws),
      c.vocab));
  EXPECT_TRUE(same_logits(
      dec2.prefill(shared, std::span<const std::int32_t>(full.data() + 5, 4)),
      decoder_last_logits(m, std::span<const std::int32_t>(full.data(), 9), ws),
      c.vocab));
  EXPECT_TRUE(
      same_logits(dec2.decode(shared, full[9]),
                  decoder_last_logits(
                      m, std::span<const std::int32_t>(full.data(), 10), ws),
                  c.vocab));
  EXPECT_TRUE(same_logits(
      dec3.prefill(shared, std::span<const std::int32_t>(full.data() + 10, 8)),
      decoder_last_logits(m, std::span<const std::int32_t>(full.data(), 18),
                          ws),
      c.vocab));
}

// --- 8. Cancellation and hook exceptions ------------------------------------

struct HookState {
  KvCache* cache = nullptr;
  std::atomic<bool>* cancel = nullptr;
  Dim target_chunk_start = -1;
  Dim target_layer = -1;
  bool should_throw = false;
  int calls = 0;
  bool length_mismatch = false;
  bool saw_target = false;
};

struct HookException : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

void contract_hook(void* ctx, Dim chunk_start, Dim layer) {
  auto* s = static_cast<HookState*>(ctx);
  ++s->calls;
  if (s->cache->length() != chunk_start) s->length_mismatch = true;
  if (chunk_start == s->target_chunk_start && layer == s->target_layer) {
    s->saw_target = true;
    if (s->should_throw) throw HookException("hook boom");
    if (s->cancel != nullptr) s->cancel->store(true);
  }
}

TEST(CachedContract, CancellationAndHookExceptions) {
  const TestModel& m = rand_gqa_model();
  const DecoderConfig& c = m.config;
  constexpr Dim kInit = 2;
  constexpr Dim kAdd = 8;
  constexpr Dim kMaxChunk = 3;
  // Chunks start at 2 (first), 5 (middle), 8 (last).
  const std::vector<Dim> chunk_starts{2, 5, 8};

  const auto full_ids = make_ids(c, kInit + kAdd, 9001);
  CachedDecoderOptions base_opts;
  base_opts.capacity = kInit + kAdd;
  base_opts.max_chunk = kMaxChunk;
  CachedDecoder base_dec(c, m.weights, base_opts);
  KvCache base_cache(c, kInit + kAdd);
  const std::span<const float> want_span =
      base_dec.prefill(base_cache, full_ids);
  const std::vector<float> want_logits(want_span.begin(), want_span.end());
  const CacheSnapshot want_kv = snapshot_cache(base_cache);

  // Cancel at every layer of first, middle, and last chunk.
  for (const Dim cs : chunk_starts) {
    for (Dim layer = 0; layer < c.layers; ++layer) {
      SCOPED_TRACE(cs);
      SCOPED_TRACE(layer);
      std::atomic<bool> cancel{false};
      HookState hook;
      hook.cancel = &cancel;
      hook.target_chunk_start = cs;
      hook.target_layer = layer;

      CachedDecoderOptions opts;
      opts.capacity = kInit + kAdd;
      opts.max_chunk = kMaxChunk;
      opts.after_layer = &contract_hook;
      opts.after_layer_context = &hook;
      CachedDecoder dec(c, m.weights, opts);
      KvCache cache(c, kInit + kAdd);
      hook.cache = &cache;

      dec.prefill(cache, std::span<const std::int32_t>(full_ids.data(), kInit));
      hook.calls = 0;
      const std::span<const float> aborted = dec.prefill(
          cache, std::span<const std::int32_t>(full_ids.data() + kInit, kAdd),
          &cancel);

      EXPECT_TRUE(aborted.empty());
      EXPECT_TRUE(hook.saw_target);
      EXPECT_FALSE(hook.length_mismatch);
      EXPECT_EQ(cache.length(), cs);
      expect_unreadable(cache, 0, 0, cs);

      // Resume without cancellation.
      cancel.store(false);
      hook.target_chunk_start = -1;
      const auto done = static_cast<std::size_t>(cs);
      const auto rem = full_ids.size() - done;
      const std::span<const float> resumed = dec.prefill(
          cache, std::span<const std::int32_t>(full_ids.data() + done, rem),
          &cancel);
      EXPECT_TRUE(same_logits(resumed, want_logits, c.vocab));
      expect_snapshot_equal(cache, want_kv, "resumed KV after cancel");
    }
  }

  // Flag already set at entry appends nothing (prefill and decode).
  {
    std::atomic<bool> cancel{true};
    HookState hook;
    CachedDecoderOptions opts;
    opts.capacity = kInit + kAdd;
    opts.max_chunk = kMaxChunk;
    opts.after_layer = &contract_hook;
    opts.after_layer_context = &hook;
    CachedDecoder dec(c, m.weights, opts);
    KvCache cache(c, kInit + kAdd);
    hook.cache = &cache;

    dec.prefill(cache, std::span<const std::int32_t>(full_ids.data(), kInit),
                nullptr);
    const CacheSnapshot snap = snapshot_cache(cache);
    hook.calls = 0;
    EXPECT_TRUE(dec.prefill(cache,
                            std::span<const std::int32_t>(
                                full_ids.data() + kInit, kAdd),
                            &cancel)
                    .empty());
    EXPECT_EQ(hook.calls, 0);
    expect_snapshot_equal(cache, snap, "pre-cancelled prefill");

    EXPECT_TRUE(dec.decode(cache, full_ids[kInit], &cancel).empty());
    EXPECT_EQ(hook.calls, 0);
    expect_snapshot_equal(cache, snap, "pre-cancelled decode");

    cancel.store(false);
    const std::span<const float> resumed = dec.prefill(
        cache, std::span<const std::int32_t>(full_ids.data() + kInit, kAdd),
        &cancel);
    EXPECT_TRUE(same_logits(resumed, want_logits, c.vocab));
  }

  // Exception thrown from after_layer behaves identically (prefill and decode).
  for (const Dim cs : chunk_starts) {
    for (const Dim layer : {Dim{0}, c.layers - 1}) {
      HookState hook;
      hook.target_chunk_start = cs;
      hook.target_layer = layer;
      hook.should_throw = true;

      CachedDecoderOptions opts;
      opts.capacity = kInit + kAdd;
      opts.max_chunk = kMaxChunk;
      opts.after_layer = &contract_hook;
      opts.after_layer_context = &hook;
      CachedDecoder dec(c, m.weights, opts);
      KvCache cache(c, kInit + kAdd);
      hook.cache = &cache;

      dec.prefill(cache, std::span<const std::int32_t>(full_ids.data(), kInit));
      EXPECT_THROW(dec.prefill(cache, std::span<const std::int32_t>(
                                          full_ids.data() + kInit, kAdd)),
                   HookException);
      EXPECT_TRUE(hook.saw_target);
      EXPECT_FALSE(hook.length_mismatch);
      EXPECT_EQ(cache.length(), cs);
      expect_unreadable(cache, 0, 0, cs);

      hook.target_chunk_start = -1;
      hook.should_throw = false;
      const auto done = static_cast<std::size_t>(cs);
      const auto rem = full_ids.size() - done;
      const std::span<const float> resumed = dec.prefill(
          cache, std::span<const std::int32_t>(full_ids.data() + done, rem));
      EXPECT_TRUE(same_logits(resumed, want_logits, c.vocab));
      expect_snapshot_equal(cache, want_kv, "resumed KV after exception");
    }
  }

  // Exception thrown during decode leaves cache untouched.
  {
    HookState hook;
    hook.target_chunk_start = kInit;
    hook.target_layer = c.layers - 1;
    hook.should_throw = true;

    CachedDecoderOptions opts;
    opts.capacity = kInit + kAdd;
    opts.max_chunk = kMaxChunk;
    opts.after_layer = &contract_hook;
    opts.after_layer_context = &hook;
    CachedDecoder dec(c, m.weights, opts);
    KvCache cache(c, kInit + kAdd);
    hook.cache = &cache;

    dec.prefill(cache, std::span<const std::int32_t>(full_ids.data(), kInit));
    const CacheSnapshot snap = snapshot_cache(cache);
    EXPECT_THROW(dec.decode(cache, full_ids[kInit]), HookException);
    expect_snapshot_equal(cache, snap, "after exception in decode");
  }
}

// --- 9. Thread counts give identical bits -----------------------------------

TEST(CachedContract, ThreadCountsBitIdentical) {
  constexpr DecoderConfig kWide{/*vocab=*/512,
                                /*d_model=*/64,
                                /*layers=*/2,
                                /*heads=*/4,
                                /*kv_heads=*/2,
                                /*d_head=*/16,
                                /*ffn=*/256,
                                /*max_positions=*/32,
                                /*rms_eps=*/1e-6f,
                                /*rope_base=*/1e6,
                                /*tied_embeddings=*/true};
  const TestModel wide = make_random_model("wide", kWide, 9501, true);
  const std::vector<const TestModel*> models{&tiny_tied_model(), &wide};

  for (const TestModel* m : models) {
    SCOPED_TRACE(m->name);
    const DecoderConfig& c = m->config;
    const auto ids = make_ids(c, 20, 9502);
    std::vector<float> ref_logits;
    CacheSnapshot ref_kv;

    for (const int threads : {1, 2, 5}) {
      SCOPED_TRACE(threads);
      ThreadCountGuard guard(threads);
      CachedDecoderOptions opts;
      opts.capacity = 20;
      opts.max_chunk = 6;
      CachedDecoder dec(c, m->weights, opts);
      KvCache cache(c, 20);

      const std::span<const float> p =
          dec.prefill(cache, std::span<const std::int32_t>(ids.data(), 17));
      const std::vector<float> dec_ref = decoder_last_logits(
          *m, std::span<const std::int32_t>(ids.data(), 17));
      EXPECT_TRUE(same_logits(p, dec_ref, c.vocab));

      std::span<const float> last;
      for (std::size_t i = 17; i < ids.size(); ++i) {
        last = dec.decode(cache, ids[i]);
      }
      const std::vector<float> full_ref = decoder_last_logits(*m, ids);
      EXPECT_TRUE(same_logits(last, full_ref, c.vocab));

      if (threads == 1) {
        ref_logits.assign(last.begin(), last.end());
        ref_kv = snapshot_cache(cache);
      } else {
        EXPECT_TRUE(same_logits(last, ref_logits, c.vocab));
        expect_snapshot_equal(cache, ref_kv, "KV matches 1-thread run");
      }
    }
  }
}

// --- 10. No allocation after construction -----------------------------------

TEST(CachedContract, AllocationCountersWork) {
  const long h0 = g_heap_allocs.load(std::memory_order_relaxed);
  void* p1 = ::operator new(16);
  ::operator delete(p1);
  void* p2 = ::operator new[](24);
  ::operator delete[](p2);
  void* p3 = ::operator new(64, std::align_val_t{64});
  ::operator delete(p3, std::align_val_t{64});
  const long h1 = g_heap_allocs.load(std::memory_order_relaxed);
  EXPECT_EQ(h1 - h0, 3);

  CountingAllocator alloc;
  void* a = alloc.allocate(128, kTensorAlignment);
  EXPECT_EQ(alloc.alloc_calls, 1u);
  EXPECT_EQ(alloc.live_allocs, 1u);
  EXPECT_EQ(alloc.live_bytes, 128u);
  alloc.deallocate(a, 128, kTensorAlignment);
  EXPECT_EQ(alloc.dealloc_calls, 1u);
  EXPECT_EQ(alloc.live_allocs, 0u);
  EXPECT_EQ(alloc.live_bytes, 0u);
}

TEST(CachedContract, NoAllocationAfterConstruction) {
  const TestModel& m = tiny_tied_model();
  const DecoderConfig& c = m.config;
  const auto ids = make_ids(c, 18, 10001);

  for (const int threads : {1, 2}) {
    SCOPED_TRACE(threads);
    ThreadCountGuard guard(threads);
    CountingAllocator cache_alloc;
    CountingAllocator dec_alloc;
    CachedDecoderOptions opts;
    opts.capacity = 24;
    opts.max_chunk = 5;
    opts.allocator = &dec_alloc;

    CachedDecoder dec(c, m.weights, opts);
    KvCache cache(c, 24, &cache_alloc);

    const std::size_t dec_calls_before = dec_alloc.alloc_calls;
    const std::size_t cache_calls_before = cache_alloc.alloc_calls;
    const long heap_before = g_heap_allocs.load(std::memory_order_relaxed);

    // First prefill, multi-chunk prefill, decodes, truncate, reset, and
    // cancelled prefill.
    (void)dec.prefill(cache, std::span<const std::int32_t>(ids.data(), 12));
    (void)dec.decode(cache, ids[12]);
    (void)dec.decode(cache, ids[13]);
    cache.truncate(7);
    std::atomic<bool> cancel{true};
    (void)dec.prefill(cache, std::span<const std::int32_t>(ids.data() + 7, 6),
                      &cancel);
    cancel.store(false);
    (void)dec.prefill(cache, std::span<const std::int32_t>(ids.data() + 7, 11),
                      &cancel);
    cache.reset();
    (void)dec.decode(cache, ids[0]);

    const long heap_after = g_heap_allocs.load(std::memory_order_relaxed);
    EXPECT_EQ(heap_after, heap_before);
    EXPECT_EQ(dec_alloc.alloc_calls, dec_calls_before);
    EXPECT_EQ(cache_alloc.alloc_calls, cache_calls_before);
  }
}

// --- 11. bytes_required matches CountingAllocator ---------------------------

TEST(CachedContract, BytesRequiredMatchesAllocator) {
  for (const TestModel* m : all_models()) {
    SCOPED_TRACE(m->name);
    const DecoderConfig& c = m->config;
    for (const Dim cap : {Dim{1}, Dim{7}, c.max_positions}) {
      const std::size_t expected_kv =
          std::size_t{8} * static_cast<std::size_t>(c.layers) *
          static_cast<std::size_t>(c.kv_heads) *
          static_cast<std::size_t>(c.d_head) * static_cast<std::size_t>(cap);
      EXPECT_EQ(KvCache::bytes_required(c, cap), expected_kv);

      CountingAllocator cache_alloc;
      {
        KvCache cache(c, cap, &cache_alloc);
        EXPECT_EQ(cache_alloc.alloc_calls, 1u);
        EXPECT_EQ(cache_alloc.last_alloc_bytes, expected_kv);
        EXPECT_EQ(cache_alloc.live_allocs, 1u);
        EXPECT_EQ(cache_alloc.live_bytes, expected_kv);
      }
      EXPECT_EQ(cache_alloc.live_allocs, 0u);
      EXPECT_EQ(cache_alloc.live_bytes, 0u);

      // max_chunk above capacity is clamped to capacity.
      CachedDecoderOptions cap_opts;
      cap_opts.capacity = cap;
      cap_opts.max_chunk = cap;
      CachedDecoderOptions over_opts = cap_opts;
      over_opts.max_chunk = cap + 50;
      EXPECT_EQ(CachedDecoder::bytes_required(c, over_opts),
                CachedDecoder::bytes_required(c, cap_opts));

      for (const Dim mc : {Dim{1}, Dim{4}, cap + 50}) {
        CachedDecoderOptions opts;
        opts.capacity = cap;
        opts.max_chunk = mc;
        const std::size_t want_dec = CachedDecoder::bytes_required(c, opts);
        CountingAllocator dec_alloc;
        opts.allocator = &dec_alloc;
        {
          CachedDecoder dec(c, m->weights, opts);
          EXPECT_EQ(dec_alloc.alloc_calls, 1u);
          EXPECT_EQ(dec_alloc.last_alloc_bytes, want_dec);
          EXPECT_EQ(dec_alloc.live_allocs, 1u);
          EXPECT_EQ(dec_alloc.live_bytes, want_dec);
        }
        EXPECT_EQ(dec_alloc.live_allocs, 0u);
        EXPECT_EQ(dec_alloc.live_bytes, 0u);
      }
    }
  }
}

// --- 12. Move semantics and moved-from throws -------------------------------

TEST(CachedContract, MoveSemanticsAndMovedFromThrows) {
  const TestModel& m = rand_gqa_model();
  const DecoderConfig& c = m.config;
  const auto ids = make_ids(c, 8, 12001);
  const std::vector<float> ref_prefix =
      decoder_last_logits(m, std::span<const std::int32_t>(ids.data(), 5));
  const std::vector<float> ref_full = decoder_last_logits(m, ids);

  CountingAllocator cache_alloc;
  CountingAllocator dec_alloc;
  {
    CachedDecoderOptions opts;
    opts.capacity = 12;
    opts.max_chunk = 3;
    opts.allocator = &dec_alloc;
    CachedDecoder dec1(c, m.weights, opts);
    KvCache cache1(c, 12, &cache_alloc);

    const std::span<const float> p1 =
        dec1.prefill(cache1, std::span<const std::int32_t>(ids.data(), 5));
    EXPECT_TRUE(same_logits(p1, ref_prefix, c.vocab));

    const std::size_t dec_allocs = dec_alloc.alloc_calls;
    const std::size_t cache_allocs = cache_alloc.alloc_calls;

    // Move construction.
    CachedDecoder dec2 = std::move(dec1);
    KvCache cache2 = std::move(cache1);
    EXPECT_EQ(dec_alloc.alloc_calls, dec_allocs);
    EXPECT_EQ(cache_alloc.alloc_calls, cache_allocs);

    // Every member function on moved-from KvCache throws invalid_argument.
    const auto dh = static_cast<std::size_t>(c.d_head);
    std::vector<float> kv_buf(dh, 0.0f);
    // NOLINTBEGIN(bugprone-use-after-move)
    EXPECT_THROW((void)cache1.config(), std::invalid_argument);
    EXPECT_THROW((void)cache1.capacity(), std::invalid_argument);
    EXPECT_THROW((void)cache1.length(), std::invalid_argument);
    EXPECT_THROW(cache1.truncate(0), std::invalid_argument);
    EXPECT_THROW(cache1.reset(), std::invalid_argument);
    EXPECT_THROW(cache1.read_key(0, 0, 0, kv_buf), std::invalid_argument);
    EXPECT_THROW(cache1.read_value(0, 0, 0, kv_buf), std::invalid_argument);
    EXPECT_THROW(dec2.prefill(cache1, ids), std::invalid_argument);
    EXPECT_THROW(dec2.decode(cache1, ids[0]), std::invalid_argument);

    // Every member function on moved-from CachedDecoder throws
    // invalid_argument.
    const CacheSnapshot snap2 = snapshot_cache(cache2);
    EXPECT_THROW((void)dec1.config(), std::invalid_argument);
    EXPECT_THROW((void)dec1.capacity(), std::invalid_argument);
    EXPECT_THROW((void)dec1.max_chunk(), std::invalid_argument);
    EXPECT_THROW(dec1.prefill(cache2, ids), std::invalid_argument);
    EXPECT_THROW(dec1.decode(cache2, ids[0]), std::invalid_argument);
    expect_snapshot_equal(cache2, snap2,
                          "moved-from decoder left cache intact");
    // NOLINTEND(bugprone-use-after-move)

    // Moved-to objects work normally.
    EXPECT_EQ(dec2.capacity(), 12);
    EXPECT_EQ(dec2.max_chunk(), 3);
    EXPECT_EQ(cache2.capacity(), 12);
    EXPECT_EQ(cache2.length(), 5);
    const std::span<const float> p2 =
        dec2.prefill(cache2, std::span<const std::int32_t>(ids.data() + 5, 3));
    EXPECT_TRUE(same_logits(p2, ref_full, c.vocab));

    // Move assignment over a live object frees the old buffer cleanly.
    opts.capacity = 6;
    CachedDecoder dec3(c, m.weights, opts);
    KvCache cache3(c, 6, &cache_alloc);
    EXPECT_EQ(dec_alloc.live_allocs, 2u);
    EXPECT_EQ(cache_alloc.live_allocs, 2u);

    dec3 = std::move(dec2);
    cache3 = std::move(cache2);
    EXPECT_EQ(dec_alloc.live_allocs, 1u);
    EXPECT_EQ(cache_alloc.live_allocs, 1u);
    EXPECT_EQ(dec3.capacity(), 12);
    EXPECT_EQ(cache3.capacity(), 12);
    EXPECT_EQ(cache3.length(), 8);

    // Source of move assignment also throws on every member function.
    // NOLINTBEGIN(bugprone-use-after-move)
    EXPECT_THROW((void)cache2.length(), std::invalid_argument);
    EXPECT_THROW((void)cache2.config(), std::invalid_argument);
    EXPECT_THROW((void)cache2.capacity(), std::invalid_argument);
    EXPECT_THROW(cache2.truncate(0), std::invalid_argument);
    EXPECT_THROW(cache2.reset(), std::invalid_argument);
    EXPECT_THROW(cache2.read_key(0, 0, 0, kv_buf), std::invalid_argument);
    EXPECT_THROW(cache2.read_value(0, 0, 0, kv_buf), std::invalid_argument);
    EXPECT_THROW((void)dec2.config(), std::invalid_argument);
    EXPECT_THROW((void)dec2.capacity(), std::invalid_argument);
    EXPECT_THROW((void)dec2.max_chunk(), std::invalid_argument);
    EXPECT_THROW(dec2.prefill(cache3, ids), std::invalid_argument);
    EXPECT_THROW(dec2.decode(cache3, ids[0]), std::invalid_argument);
    // NOLINTEND(bugprone-use-after-move)

    cache3.reset();
    EXPECT_TRUE(same_logits(dec3.prefill(cache3, ids), ref_full, c.vocab));
  }
  EXPECT_EQ(dec_alloc.live_allocs, 0u);
  EXPECT_EQ(cache_alloc.live_allocs, 0u);
}

}  // namespace
}  // namespace forge::contract_testing
