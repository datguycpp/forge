#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <forge/models/cached_decoder.hpp>
#include <forge/ops.hpp>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kv_cache_impl.hpp"
#include "norm_gain.hpp"
#include "raw_ops.hpp"
#include "rope_tables.hpp"
#include "same_config.hpp"

// The arithmetic of decoder.cpp / block.cpp / attention.cpp on raw pointers,
// for the chunk [past, past + m) of a sequence whose earlier keys and values
// are in the cache (ADR 0016). No function below allocates.

namespace forge::models {
namespace {

[[noreturn]] void fail(const std::string& why) {
  throw std::invalid_argument("cached decoder: " + why);
}

// --- scratch ----------------------------------------------------------------

enum Buffer : std::size_t {
  kX,       // [m, d_model] the activation, residuals added in place
  kNorm,    // [m, d_model]
  kQ,       // [m, heads * d_head]
  kKv,      // [m, kv_heads * d_head] K, then V
  kAttn,    // [m, d_model] merged heads
  kProj,    // [m, d_model] o_proj, then mlp_down
  kGate,    // [m, ffn]
  kUp,      // [m, ffn]
  kAct,     // [m, ffn]
  kScores,  // [m + 1, capacity]: see attend()
  kCos,     // [capacity, d_head / 2]
  kSin,     // [capacity, d_head / 2]
  kRope,    // [5, d_head / 2]
  kKey,     // [d_head]
  kLogits,  // [vocab]
  kBufferCount
};

struct Layout {
  std::array<Dim, kBufferCount> offset{};  // in floats
  Dim floats = 0;
};

// Each buffer starts on a 64-byte boundary; checked arithmetic.
Layout plan(const DecoderConfig& c, Dim capacity, Dim m) {
  constexpr Dim kAlign = static_cast<Dim>(kTensorAlignment / sizeof(float));
  constexpr Dim kMax =
      std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
  if (m >= kMax) fail("scratch size does not fit");
  const Dim half = c.d_head / 2;
  const std::pair<Dim, Dim> shapes[kBufferCount] = {
      {m, c.d_model},   {m, c.d_model},
      {m, c.d_model},   {m, c.kv_heads * c.d_head},
      {m, c.d_model},   {m, c.d_model},
      {m, c.ffn},       {m, c.ffn},
      {m, c.ffn},       {m + 1, capacity},
      {capacity, half}, {capacity, half},
      {5, half},        {1, c.d_head},
      {1, c.vocab}};
  Layout layout;
  for (std::size_t b = 0; b < kBufferCount; ++b) {
    const auto [rows, cols] = shapes[b];
    if (rows > (kMax - (kAlign - 1)) / cols) fail("scratch size does not fit");
    const Dim n = (rows * cols + kAlign - 1) / kAlign * kAlign;
    if (layout.floats > kMax - n) fail("scratch size does not fit");
    layout.offset[b] = layout.floats;
    layout.floats += n;
  }
  return layout;
}

// The options' chunk size, after checking them and the config.
Dim chunk_of(const DecoderConfig& config, const CachedDecoderOptions& o) {
  validate_decoder_config(config);
  if (o.capacity <= 0 || o.capacity > config.max_positions) {
    fail("capacity must be in 1 .. max_positions");
  }
  if (o.max_chunk < 1) fail("max_chunk must be at least 1");
  return std::min(o.max_chunk, o.capacity);
}

struct Layer {
  const float *wq, *wk, *wv, *wo, *w_gate, *w_up, *w_down, *g1, *g2;
  const float *bq, *bk, *bv;  // nullptr: no bias
};

const float* floats(const Tensor& t) {
  return static_cast<const float*>(t.data());
}

const float* floats(const std::optional<Tensor>& t) {
  return t ? floats(*t) : nullptr;
}

}  // namespace

struct CachedDecoder::Impl {
  DecoderConfig config;
  CachedDecoderOptions options;  // max_chunk already limited
  Layout layout;
  Allocator* allocator = nullptr;
  float* arena = nullptr;
  std::vector<Layer> layers;
  const float* embedding = nullptr;  // [d_model, vocab]
  const float* final_gain = nullptr;
  const float* head = nullptr;  // [d_model, vocab]

  Impl() = default;
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  ~Impl() {
    if (arena != nullptr) {
      allocator->deallocate(arena, bytes(), kTensorAlignment);
    }
  }

  std::size_t bytes() const {
    return static_cast<std::size_t>(layout.floats) * sizeof(float);
  }
  float* at(Buffer b) const { return arena + layout.offset[b]; }

  // out[m, n] = a[m, d_model] @ w[d_model, n], then the bias.
  void project(const float* a, const float* w, const float* bias, float* out,
               Dim m, Dim n) const {
    const Dim d = config.d_model;
    raw::matmul(a, d, w, n, out, n, m, d, n);
    if (bias != nullptr) detail::add_bias_rows(out, m, n, bias);
  }

  // rmsnorm of each row of x into out, times the gain.
  void norm(const float* x, float* out, Dim m, const float* gain) const {
    const Dim d = config.d_model;
    for (Dim i = 0; i < m; ++i) {
      raw::rmsnorm_row(x + i * d, out + i * d, d, config.rms_eps);
    }
    detail::mul_gain_rows(out, m, d, gain);
  }

  void rope(const float* x, Dim position, float* out) const {
    const Dim half = config.d_head / 2;
    float* s = at(kRope);
    raw::rope_row(x, at(kCos) + position * half, at(kSin) + position * half,
                  out, half, s, s + half, s + 2 * half, s + 3 * half,
                  s + 4 * half);
  }

  // q, k and v of the chunk; k and v go to positions past .. past + m - 1 of
  // the cache, which its length does not include yet.
  void queries_keys_values(const Layer& w, const KvCache::Impl& cache,
                           Dim layer, Dim past, Dim m) const {
    const Dim h = config.heads;
    const Dim kv = config.kv_heads;
    const Dim dh = config.d_head;
    const float* x = at(kNorm);

    float* q = at(kQ);
    project(x, w.wq, w.bq, q, m, h * dh);
    const float alpha = 1.0f / std::sqrt(static_cast<float>(dh));
    for (Dim i = 0; i < m; ++i) {
      for (Dim head = 0; head < h; ++head) {
        float* row = q + (i * h + head) * dh;
        rope(row, past + i, row);
        raw::scale(row, alpha, row, dh);
      }
    }

    float* proj = at(kKv);
    float* key = at(kKey);
    project(x, w.wk, w.bk, proj, m, kv * dh);
    for (Dim i = 0; i < m; ++i) {
      for (Dim g = 0; g < kv; ++g) {
        rope(proj + (i * kv + g) * dh, past + i, key);
        Dim stride = 0;
        float* to = cache.key_at(layer, g, past + i, stride);
        for (Dim j = 0; j < dh; ++j) to[j * stride] = key[j];
      }
    }

    project(x, w.wv, w.bv, proj, m, kv * dh);
    for (Dim i = 0; i < m; ++i) {
      for (Dim g = 0; g < kv; ++g) {
        std::memcpy(cache.values(layer, g) + (past + i) * dh,
                    proj + (i * kv + g) * dh,
                    static_cast<std::size_t>(dh) * sizeof(float));
      }
    }
  }

  // softmax(q K^T + causal mask) V for every head, into kAttn.
  //
  // Scores are [m, past + m] with a row stride of `capacity`. They are written
  // one row below the top of kScores, and row i's softmax is written to row i:
  // its source is the row below, which is read before anything overwrites it.
  // Row i takes the softmax of its first past + i + 1 scores only, and zeros
  // after them; the masked softmax of the uncached path gives the same bits.
  void attend(const KvCache::Impl& cache, Dim layer, Dim past, Dim m) const {
    const Dim h = config.heads;
    const Dim dh = config.d_head;
    const Dim group = h / config.kv_heads;
    const Dim total = past + m;
    const Dim stride = options.capacity;
    float* p = at(kScores);
    float* scores = p + stride;
    for (Dim head = 0; head < h; ++head) {
      const Dim g = head / group;
      const float* q = at(kQ) + head * dh;
      const float* keys = cache.keys(layer, g);
      for (Dim first = 0; first < total; first += KvCache::Impl::kBlock) {
        const Dim width = cache.block_width(first);
        raw::matmul(q, h * dh, keys + first * dh, width, scores + first, stride,
                    m, dh, std::min(width, total - first));
      }
      for (Dim i = 0; i < m; ++i) {
        const Dim seen = past + i + 1;
        raw::softmax_row(scores + i * stride, p + i * stride, seen);
        std::fill_n(p + i * stride + seen, total - seen, 0.0f);
      }
      raw::matmul(p, stride, cache.values(layer, g), dh, at(kAttn) + head * dh,
                  config.d_model, m, total, dh);
    }
  }

  void block(const Layer& w, const KvCache::Impl& cache, Dim layer, Dim past,
             Dim m) const {
    const Dim d = config.d_model;
    const Dim ffn = config.ffn;
    float* x = at(kX);
    float* n = at(kNorm);
    float* proj = at(kProj);

    norm(x, n, m, w.g1);
    queries_keys_values(w, cache, layer, past, m);
    attend(cache, layer, past, m);
    project(at(kAttn), w.wo, nullptr, proj, m, d);
    raw::add(x, proj, x, m * d);

    norm(x, n, m, w.g2);
    project(n, w.w_gate, nullptr, at(kGate), m, ffn);
    project(n, w.w_up, nullptr, at(kUp), m, ffn);
    raw::swiglu(at(kGate), at(kUp), at(kAct), m * ffn);
    raw::matmul(at(kAct), ffn, w.w_down, d, proj, d, m, ffn, d);
    raw::add(x, proj, x, m * d);
  }

  // Runs ids as the positions from cache.length, and commits them. False, with
  // the length unchanged, when cancelled. `last` also computes the logits.
  bool chunk(KvCache::Impl& cache, std::span<const std::int32_t> ids,
             const std::atomic<bool>* cancel, bool last) const {
    const auto cancelled = [cancel] {
      return cancel != nullptr && cancel->load();
    };
    const Dim d = config.d_model;
    const Dim vocab = config.vocab;
    const Dim m = static_cast<Dim>(ids.size());
    const Dim past = cache.length;
    float* x = at(kX);
    for (Dim i = 0; i < m; ++i) {
      const Dim id = ids[static_cast<std::size_t>(i)];
      for (Dim j = 0; j < d; ++j) x[i * d + j] = embedding[j * vocab + id];
    }
    for (Dim layer = 0; layer < config.layers; ++layer) {
      if (cancelled()) return false;
      block(layers[static_cast<std::size_t>(layer)], cache, layer, past, m);
      if (options.after_layer != nullptr) {
        options.after_layer(options.after_layer_context, past, layer);
      }
    }
    if (cancelled()) return false;
    if (last) {
      // Only the last row: every row's norm is its own.
      float* n = at(kNorm);
      norm(x + (m - 1) * d, n, 1, final_gain);
      raw::matmul(n, d, head, vocab, at(kLogits), vocab, 1, d, vocab);
    }
    cache.length = past + m;
    return true;
  }
};

std::size_t CachedDecoder::bytes_required(const DecoderConfig& config,
                                          const CachedDecoderOptions& options) {
  const Dim m = chunk_of(config, options);
  return static_cast<std::size_t>(plan(config, options.capacity, m).floats) *
         sizeof(float);
}

CachedDecoder::CachedDecoder(const DecoderConfig& config,
                             const DecoderWeights& weights,
                             const CachedDecoderOptions& options) {
  const Dim m = chunk_of(config, options);
  const Layout layout = plan(config, options.capacity, m);
  validate_decoder_weights(config, weights);
  impl_ = std::make_unique<Impl>();
  Impl& s = *impl_;
  s.config = config;
  s.options = options;
  s.options.max_chunk = m;
  s.layout = layout;
  s.layers.reserve(weights.layers.size());
  for (const DecoderLayerWeights& w : weights.layers) {
    s.layers.push_back(Layer{floats(w.wq), floats(w.wk), floats(w.wv),
                             floats(w.wo), floats(w.w_gate), floats(w.w_up),
                             floats(w.w_down), floats(w.g1), floats(w.g2),
                             floats(w.bq), floats(w.bk), floats(w.bv)});
  }
  s.embedding = floats(weights.embedding);
  s.final_gain = floats(weights.final_gain);
  s.head = weights.head ? floats(*weights.head) : s.embedding;
  s.allocator = options.allocator != nullptr ? options.allocator
                                             : &default_cpu_allocator();
  s.arena =
      static_cast<float*>(s.allocator->allocate(s.bytes(), kTensorAlignment));
  detail::fill_rope_tables(config, options.capacity, s.at(kCos), s.at(kSin));
  // Everything a first call would otherwise set up: the kernel lists, the
  // default thread count and the pool's workers.
  raw::reserve_threads();
  static_cast<void>(ops::matmul_rounding());
  static_cast<void>(cpu::vec_kernel());
}

CachedDecoder::CachedDecoder(CachedDecoder&&) noexcept = default;
CachedDecoder& CachedDecoder::operator=(CachedDecoder&&) noexcept = default;
CachedDecoder::~CachedDecoder() = default;

CachedDecoder::Impl& CachedDecoder::impl() const {
  if (impl_ == nullptr) fail("decoder is moved-from");
  return *impl_;
}

const DecoderConfig& CachedDecoder::config() const { return impl().config; }
Dim CachedDecoder::capacity() const { return impl().options.capacity; }
Dim CachedDecoder::max_chunk() const { return impl().options.max_chunk; }

std::span<const float> CachedDecoder::prefill(KvCache& cache,
                                              std::span<const std::int32_t> ids,
                                              const std::atomic<bool>* cancel) {
  const Impl& s = impl();
  KvCache::Impl& c = cache.impl();
  if (!detail::same_config(s.config, c.config)) {
    fail("the cache was made for another config");
  }
  if (ids.empty()) fail("no ids");
  const Dim room = std::min(c.capacity, s.options.capacity) - c.length;
  if (room < 0 || ids.size() > static_cast<std::size_t>(room)) {
    throw KvCacheOverflow(
        "cached decoder: " + std::to_string(c.length) +
        " cached positions and " + std::to_string(ids.size()) +
        " ids exceed the capacity of " +
        std::to_string(std::min(c.capacity, s.options.capacity)));
  }
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || ids[i] >= s.config.vocab) {
      fail("ids[" + std::to_string(i) + "] = " + std::to_string(ids[i]) +
           " is outside [0, vocab)");
    }
  }
  const auto step = static_cast<std::size_t>(s.options.max_chunk);
  for (std::size_t first = 0; first < ids.size(); first += step) {
    const std::size_t n = std::min(step, ids.size() - first);
    if (!s.chunk(c, ids.subspan(first, n), cancel, first + n == ids.size())) {
      return {};
    }
  }
  return {s.at(kLogits), static_cast<std::size_t>(s.config.vocab)};
}

std::span<const float> CachedDecoder::decode(KvCache& cache, std::int32_t id,
                                             const std::atomic<bool>* cancel) {
  return prefill(cache, std::span<const std::int32_t>(&id, 1), cancel);
}

}  // namespace forge::models
