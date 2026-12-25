// F-22: the KV cache and the cached decoder (ADR 0016). Every comparison of
// values is bitwise: against decoder_forward, or between two ways of dividing
// the same ids into calls.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <forge/models/cached_decoder.hpp>
#include <forge/ops.hpp>
#include <random>
#include <span>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "decoder_reference.hpp"

namespace forge::testing {
namespace {

using models::CachedDecoder;
using models::CachedDecoderOptions;
using models::DecoderConfig;
using models::KvCache;
using models::KvCacheOverflow;
using Ids = std::vector<std::int32_t>;
using Floats = std::vector<float>;

// Grouped K/V, biases, tied. Sizes pairwise distinct where the code could mix
// them up.
constexpr DecoderConfig kTied{/*vocab=*/31,
                              /*d_model=*/24,
                              /*layers=*/3,
                              /*heads=*/6,
                              /*kv_heads=*/2,
                              /*d_head=*/4,
                              /*ffn=*/10,
                              /*max_positions=*/640,
                              /*rms_eps=*/1e-6f,
                              /*rope_base=*/1e6,
                              /*tied_embeddings=*/true};
constexpr DecoderConfig kUntied{23, 12, 2,     2,       2,    6,
                                14, 96, 1e-2f, 10000.0, false};
// Large enough for the logits' and the prefill's matmuls to use threads.
constexpr DecoderConfig kWide{9000, 256, 2,     4,       2,    64,
                              320,  128, 1e-6f, 10000.0, false};

bool same(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// decoder_forward over all of `ids`: one row of logits per position.
std::vector<Floats> uncached(const Model& m, const Ids& ids) {
  const Dim s = static_cast<Dim>(ids.size());
  models::DecoderWorkspace ws(m.config, s);
  Tensor logits = new_f32({s, m.config.vocab});
  models::decoder_forward(m.config, m.weights, ids, ws, logits);
  std::vector<Floats> rows;
  for (Dim i = 0; i < s; ++i) {
    const float* row = f32(std::as_const(logits)) + i * m.config.vocab;
    rows.emplace_back(row, row + m.config.vocab);
  }
  return rows;
}

// Every stored key and value.
Floats contents(const KvCache& cache) {
  const DecoderConfig& c = cache.config();
  Floats all, one(static_cast<std::size_t>(c.d_head));
  for (Dim l = 0; l < c.layers; ++l) {
    for (Dim h = 0; h < c.kv_heads; ++h) {
      for (Dim p = 0; p < cache.length(); ++p) {
        cache.read_key(l, h, p, one);
        all.insert(all.end(), one.begin(), one.end());
        cache.read_value(l, h, p, one);
        all.insert(all.end(), one.begin(), one.end());
      }
    }
  }
  return all;
}

CachedDecoder decoder(const Model& m, Dim capacity, Dim max_chunk) {
  CachedDecoderOptions o;
  o.capacity = capacity;
  o.max_chunk = max_chunk;
  return CachedDecoder(m.config, m.weights, o);
}

// Feeds ids in pieces of the sizes `next` gives and checks the logits after
// every piece against `want`. A size of 1 goes through decode().
template <class Next>
void feed(CachedDecoder& d, KvCache& cache, const Ids& ids,
          const std::vector<Floats>& want, Next next) {
  std::size_t at = static_cast<std::size_t>(cache.length());
  while (at < ids.size()) {
    const std::size_t n = std::min<std::size_t>(
        static_cast<std::size_t>(next()), ids.size() - at);
    const auto logits = n == 1
                            ? d.decode(cache, ids[at])
                            : d.prefill(cache, std::span(ids).subspan(at, n));
    at += n;
    ASSERT_EQ(static_cast<std::size_t>(cache.length()), at);
    ASSERT_TRUE(same(logits, want[at - 1]))
        << "logits at position " << at - 1 << " after a piece of " << n;
  }
}

// Every split of ids[0 .. s) for s in `lengths`, at several chunk sizes.
void expect_every_split(const Model& m, const std::vector<Dim>& lengths,
                        Dim capacity, const std::vector<Dim>& chunks) {
  const Ids all = make_ids(m.config, capacity, 7);
  const std::vector<Floats> want = uncached(m, all);
  std::mt19937_64 rng(3);
  for (const Dim max_chunk : chunks) {
    SCOPED_TRACE("max_chunk " + std::to_string(max_chunk));
    CachedDecoder d = decoder(m, capacity, max_chunk);
    KvCache cache(m.config, capacity);
    // The contents to match: one id at a time.
    feed(d, cache, all, want, [] { return 1; });
    const Floats reference = contents(cache);
    const std::size_t per_position =
        reference.size() / static_cast<std::size_t>(capacity);
    ASSERT_GT(per_position, 0u);
    for (const Dim s : lengths) {
      SCOPED_TRACE("S " + std::to_string(s));
      const Ids ids(all.begin(), all.begin() + s);
      std::vector<std::vector<Dim>> patterns = {
          {s}, {1}, {max_chunk - 1}, {max_chunk}, {max_chunk + 1}, {0}};
      for (const std::vector<Dim>& pattern : patterns) {
        const Dim size = pattern[0];
        SCOPED_TRACE("piece " + std::to_string(size));
        cache.reset();
        feed(d, cache, ids, want, [&]() -> Dim {
          if (size > 0) return size;
          // 0: random pieces.
          return 1 + static_cast<Dim>(
                         rng() % static_cast<std::uint64_t>(2 * max_chunk + 3));
        });
        if (::testing::Test::HasFatalFailure()) return;
        // Position by position, the keys and values of the one-by-one run.
        const Floats got = contents(cache);
        std::size_t at = 0;
        for (Dim l = 0; l < m.config.layers; ++l) {
          for (Dim h = 0; h < m.config.kv_heads; ++h) {
            const std::size_t block =
                2 * static_cast<std::size_t>(m.config.d_head);
            const std::size_t n = block * static_cast<std::size_t>(s);
            const std::size_t from =
                (static_cast<std::size_t>(l * m.config.kv_heads + h)) * block *
                static_cast<std::size_t>(capacity);
            ASSERT_TRUE(same(std::span(got).subspan(at, n),
                             std::span(reference).subspan(from, n)))
                << "cache of layer " << l << " head " << h;
            at += n;
          }
        }
      }
    }
  }
}

std::vector<Dim> up_to(Dim n) {
  std::vector<Dim> v;
  for (Dim s = 1; s <= n; ++s) v.push_back(s);
  return v;
}

TEST(CachedDecoder, EverySplitMatchesTheUncachedDecoderGrouped) {
  const Model m = make_model(kTied, 21, true);
  std::vector<Dim> lengths = up_to(70);
  expect_every_split(m, lengths, 70, {1, 7, 16, 64});
}

TEST(CachedDecoder, EverySplitMatchesTheUncachedDecoderUngrouped) {
  const Model m = make_model(kUntied, 22, false);
  expect_every_split(m, {1, 2, 15, 16, 17, 33, 63, 64, 65, 96}, 96, {5, 32});
}

// Past the cache's internal blocks of positions, up to the capacity.
TEST(CachedDecoder, LongSequenceUpToCapacity) {
  const Model m = make_model(kTied, 23, true);
  expect_every_split(m, {255, 256, 257, 512, 513, 599}, 599, {64, 300});
}

TEST(CachedDecoder, MatchesDecoderForwardOnEachPrefix) {
  const Model m = make_model(kTied, 24, true);
  const Ids ids = make_ids(kTied, 40, 25);
  CachedDecoder d = decoder(m, 40, 8);
  KvCache cache(kTied, 40);
  for (std::size_t s = 1; s <= ids.size(); ++s) {
    const Ids prefix(ids.begin(), ids.begin() + static_cast<long>(s));
    ASSERT_TRUE(same(d.decode(cache, ids[s - 1]), uncached(m, prefix).back()))
        << "S " << s;
  }
}

TEST(CachedDecoder, ThreadCountDoesNotChangeBits) {
  const Model m = make_model(kWide, 26, false);
  const Ids ids = make_ids(kWide, 100, 27);
  ops::set_num_threads(1);
  const std::vector<Floats> want = uncached(m, ids);
  Floats cache_want;
  for (const int threads : {1, 2, 8}) {
    SCOPED_TRACE(threads);
    ops::set_num_threads(threads);
    CachedDecoder d = decoder(m, 128, 48);
    KvCache cache(kWide, 128);
    int step = 0;
    feed(d, cache, ids, want, [&] { return step++ == 0 ? 90 : 1; });
    const Floats got = contents(cache);
    if (cache_want.empty()) cache_want = got;
    EXPECT_TRUE(same(got, cache_want));
  }
  ops::set_num_threads(0);
}

TEST(CachedDecoder, DecodersOnDifferentThreadsGiveTheSameBits) {
  const Model m = make_model(kWide, 28, false);
  const Ids ids = make_ids(kWide, 80, 29);
  const std::vector<Floats> want = uncached(m, ids);
  ops::set_num_threads(4);
  std::vector<std::thread> threads;
  for (int t = 0; t < 3; ++t) {
    threads.emplace_back([&, t] {
      CachedDecoder d = decoder(m, 80, 16 + t);
      KvCache cache(kWide, 80);
      feed(d, cache, ids, want,
           [&, n = 0]() mutable { return n++ == 0 ? 60 : 3; });
    });
  }
  for (std::thread& t : threads) t.join();
  ops::set_num_threads(0);
}

TEST(CachedDecoder, OverflowThrowsAndChangesNothing) {
  const Model m = make_model(kTied, 31, true);
  const Ids ids = make_ids(kTied, 30, 32);
  const std::vector<Floats> want = uncached(m, ids);
  // The smaller of the two capacities counts.
  for (const auto& [dec_cap, cache_cap] :
       {std::pair<Dim, Dim>{20, 20}, {20, 50}, {50, 20}}) {
    SCOPED_TRACE(std::to_string(dec_cap) + " " + std::to_string(cache_cap));
    CachedDecoder d = decoder(m, dec_cap, 8);
    KvCache cache(kTied, cache_cap);
    EXPECT_THROW(d.prefill(cache, std::span(ids).first(21)), KvCacheOverflow);
    EXPECT_EQ(cache.length(), 0);
    ASSERT_TRUE(same(d.prefill(cache, std::span(ids).first(19)), want[18]));
    const Floats before = contents(cache);
    EXPECT_THROW(d.prefill(cache, std::span(ids).subspan(19, 2)),
                 KvCacheOverflow);
    EXPECT_EQ(cache.length(), 19);
    EXPECT_TRUE(same(contents(cache), before));
    ASSERT_TRUE(same(d.decode(cache, ids[19]), want[19]));  // exactly full
    EXPECT_THROW(d.decode(cache, ids[20]), std::length_error);
    EXPECT_EQ(cache.length(), 20);
  }
  // A cache already longer than the decoder can run.
  CachedDecoder large = decoder(m, 30, 8);
  CachedDecoder small = decoder(m, 10, 8);
  KvCache cache(kTied, 30);
  large.prefill(cache, std::span(ids).first(15));
  EXPECT_THROW(small.decode(cache, 1), KvCacheOverflow);
}

TEST(CachedDecoder, BadArgumentsChangeNothing) {
  const Model m = make_model(kTied, 33, true);
  const Ids ids = make_ids(kTied, 12, 34);
  CachedDecoder d = decoder(m, 64, 4);
  KvCache cache(kTied, 64);
  d.prefill(cache, std::span(ids).first(5));
  const Floats before = contents(cache);

  EXPECT_THROW(d.prefill(cache, {}), std::invalid_argument);
  for (const std::int32_t bad : {-1, static_cast<int>(kTied.vocab)}) {
    Ids wrong = ids;
    wrong.back() = bad;  // in the last chunk: nothing before it may run
    EXPECT_THROW(d.prefill(cache, wrong), std::invalid_argument);
    EXPECT_THROW(d.decode(cache, bad), std::invalid_argument);
  }
  DecoderConfig other = kTied;
  other.rope_base = 1e4;
  KvCache stranger(other, 64);
  EXPECT_THROW(d.decode(stranger, 1), std::invalid_argument);
  EXPECT_EQ(stranger.length(), 0);
  EXPECT_EQ(cache.length(), 5);
  EXPECT_TRUE(same(contents(cache), before));

  Floats one(static_cast<std::size_t>(kTied.d_head));
  EXPECT_THROW(cache.read_key(0, 0, 5, one), std::invalid_argument);
  EXPECT_THROW(cache.read_value(kTied.layers, 0, 0, one),
               std::invalid_argument);
  EXPECT_THROW(cache.read_key(0, kTied.kv_heads, 0, one),
               std::invalid_argument);
  EXPECT_THROW(cache.read_value(0, 0, 0, std::span(one).first(3)),
               std::invalid_argument);
  Floats sentinel(static_cast<std::size_t>(kTied.d_head), 123.5f);
  for (const auto& [l, h, p] :
       {std::tuple<Dim, Dim, Dim>{-1, 0, 0}, {0, -1, 0}, {0, 0, -1}}) {
    EXPECT_THROW(cache.read_key(l, h, p, sentinel), std::invalid_argument);
    EXPECT_THROW(cache.read_value(l, h, p, sentinel), std::invalid_argument);
  }
  for (const float v : sentinel) EXPECT_EQ(v, 123.5f);

  CachedDecoderOptions o;
  EXPECT_THROW(CachedDecoder(kTied, m.weights, o), std::invalid_argument);
  o.capacity = kTied.max_positions + 1;
  EXPECT_THROW(CachedDecoder(kTied, m.weights, o), std::invalid_argument);
  o.capacity = 8;
  o.max_chunk = 0;
  EXPECT_THROW(CachedDecoder(kTied, m.weights, o), std::invalid_argument);
  o.max_chunk = 100;
  EXPECT_EQ(CachedDecoder(kTied, m.weights, o).max_chunk(), 8);
  EXPECT_THROW(KvCache(kTied, 0), std::invalid_argument);
  EXPECT_THROW(KvCache(kTied, kTied.max_positions + 1), std::invalid_argument);
}

TEST(CachedDecoder, ResetTruncateAndInterleavedCaches) {
  const Model m = make_model(kTied, 35, true);
  const Ids a = make_ids(kTied, 50, 36);
  Ids b = a;  // the same first 20 ids, then other ones
  const Ids other = make_ids(kTied, 30, 37);
  std::copy(other.begin(), other.end(), b.begin() + 20);
  const std::vector<Floats> want_a = uncached(m, a);
  const std::vector<Floats> want_b = uncached(m, b);

  CachedDecoder d = decoder(m, 64, 16);
  KvCache ca(kTied, 64), cb(kTied, 64);
  // Turn about on one decoder.
  for (std::size_t at = 0; at < 50; at += 5) {
    ASSERT_TRUE(
        same(d.prefill(ca, std::span(a).subspan(at, 5)), want_a[at + 4]));
    ASSERT_TRUE(
        same(d.prefill(cb, std::span(b).subspan(at, 5)), want_b[at + 4]));
  }
  EXPECT_THROW(ca.truncate(51), std::invalid_argument);
  EXPECT_THROW(ca.truncate(-1), std::invalid_argument);
  EXPECT_EQ(ca.length(), 50);
  // Keep the shared start and continue the other way.
  ca.truncate(20);
  ASSERT_TRUE(same(d.prefill(ca, std::span(b).subspan(20)), want_b[49]));
  EXPECT_TRUE(same(contents(ca), contents(cb)));
  ca.reset();
  EXPECT_EQ(ca.length(), 0);
  ASSERT_TRUE(same(d.prefill(ca, a), want_a[49]));
}

struct Hook {
  std::atomic<bool> cancel{false};
  Dim at_chunk = -1, at_layer = -1;
  bool raise = false;
  int calls = 0;
  static void call(void* context, Dim chunk_start, Dim layer) {
    Hook& h = *static_cast<Hook*>(context);
    ++h.calls;
    if (chunk_start == h.at_chunk && layer == h.at_layer) {
      if (h.raise) throw std::runtime_error("hook");
      h.cancel = true;
    }
  }
};

TEST(CachedDecoder, CancelOrExceptionAtEveryLayerKeepsFinishedChunks) {
  const Model m = make_model(kTied, 41, true);
  const Ids ids = make_ids(kTied, 40, 42);
  const std::vector<Floats> want = uncached(m, ids);
  Hook hook;
  CachedDecoderOptions o;
  o.capacity = 40;
  o.max_chunk = 8;
  o.after_layer = &Hook::call;
  o.after_layer_context = &hook;
  CachedDecoder d(kTied, m.weights, o);
  KvCache clean(kTied, 40);
  d.prefill(clean, ids);

  for (const bool raise : {false, true}) {
    // 3 cached, then chunks starting at 3, 11, 19, 27, 35.
    for (const Dim chunk : {3, 11, 35}) {
      for (Dim layer = 0; layer < kTied.layers; ++layer) {
        SCOPED_TRACE(std::to_string(chunk) + " " + std::to_string(layer) +
                     (raise ? " throw" : " cancel"));
        KvCache cache(kTied, 40);
        hook.at_chunk = -1;
        d.prefill(cache, std::span(ids).first(3));
        hook.at_chunk = chunk;
        hook.at_layer = layer;
        hook.raise = raise;
        hook.cancel = false;
        const auto rest = std::span(ids).subspan(3);
        if (raise) {
          EXPECT_THROW(d.prefill(cache, rest), std::runtime_error);
        } else {
          EXPECT_TRUE(d.prefill(cache, rest, &hook.cancel).empty());
        }
        ASSERT_EQ(cache.length(), chunk);
        hook.at_chunk = -1;
        const auto logits = d.prefill(
            cache, std::span(ids).subspan(static_cast<std::size_t>(chunk)));
        ASSERT_TRUE(same(logits, want.back()));
        EXPECT_TRUE(same(contents(cache), contents(clean)));
      }
    }
  }

  // Set before the call: nothing runs.
  KvCache cache(kTied, 40);
  hook.calls = 0;
  const std::atomic<bool> set{true};
  EXPECT_TRUE(d.prefill(cache, ids, &set).empty());
  EXPECT_TRUE(d.decode(cache, ids[0], &set).empty());
  EXPECT_EQ(cache.length(), 0);
  EXPECT_EQ(hook.calls, 0);
  const std::atomic<bool> unset{false};
  EXPECT_TRUE(same(d.prefill(cache, ids, &unset), want.back()));
}

TEST(CachedDecoder, DifferentCapacitiesAcrossBlockBoundary) {
  const Model m = make_model(kTied, 45, true);
  const Ids ids = make_ids(kTied, 300, 46);
  const std::vector<Floats> want = uncached(m, ids);
  for (const auto& [cache_cap, dec_cap] :
       {std::pair<Dim, Dim>{300, 550}, {550, 300}}) {
    for (const Dim max_chunk : {Dim{64}, Dim{300}}) {
      SCOPED_TRACE("cache " + std::to_string(cache_cap) + " dec " +
                   std::to_string(dec_cap) + " chunk " +
                   std::to_string(max_chunk));
      CachedDecoder d = decoder(m, dec_cap, max_chunk);
      KvCache cache(kTied, cache_cap);
      const std::size_t pieces[] = {200, 70, 29, 1};
      std::size_t i = 0;
      feed(d, cache, ids, want, [&] { return pieces[i++]; });
      EXPECT_EQ(cache.length(), 300);
      EXPECT_THROW(d.decode(cache, ids[0]), KvCacheOverflow);
    }
  }
}

TEST(CachedDecoder, MovedFromObjectsThrow) {
  const Model m = make_model(kTied, 43, true);
  const Ids ids = make_ids(kTied, 6, 44);
  const std::vector<Floats> want = uncached(m, ids);
  CachedDecoder a = decoder(m, 16, 4);
  KvCache ca(kTied, 16);
  a.prefill(ca, std::span(ids).first(3));

  CachedDecoder b = std::move(a);
  KvCache cb = std::move(ca);
  EXPECT_THROW(a.config(), std::invalid_argument);
  EXPECT_THROW(a.capacity(), std::invalid_argument);
  EXPECT_THROW(a.max_chunk(), std::invalid_argument);
  EXPECT_THROW(a.decode(cb, 1), std::invalid_argument);
  EXPECT_THROW(b.decode(ca, 1), std::invalid_argument);
  EXPECT_THROW(ca.length(), std::invalid_argument);
  EXPECT_THROW(ca.capacity(), std::invalid_argument);
  EXPECT_THROW(ca.config(), std::invalid_argument);
  EXPECT_THROW(ca.reset(), std::invalid_argument);
  EXPECT_THROW(ca.truncate(0), std::invalid_argument);
  Floats one(static_cast<std::size_t>(kTied.d_head));
  EXPECT_THROW(ca.read_key(0, 0, 0, one), std::invalid_argument);
  ASSERT_TRUE(same(b.prefill(cb, std::span(ids).subspan(3)), want.back()));

  a = std::move(b);  // assignable again
  ca = std::move(cb);
  EXPECT_EQ(ca.length(), 6);
  ca.reset();
  EXPECT_TRUE(same(a.prefill(ca, ids), want.back()));
}

}  // namespace
}  // namespace forge::testing
