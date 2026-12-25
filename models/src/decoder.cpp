#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <forge/models/decoder.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "block_weights.hpp"
#include "norm_gain.hpp"
#include "rope_tables.hpp"
#include "same_config.hpp"

namespace forge::models {
namespace {

[[noreturn]] void fail(const std::string& why) {
  throw std::invalid_argument("decoder: " + why);
}

// --- workspace layout -------------------------------------------------------

// Every buffer of the arena, in arena order. The first five are the decoder's
// own; the rest are the BlockScratch members.
enum Buffer : std::size_t {
  kAct0,
  kAct1,
  kMask,
  kCos,
  kSin,
  kQs,
  kKt,
  kScores,
  kMasked,
  kX1c,
  kX2c,
  kT1,
  kT2,
  kT3,
  kNorm1,
  kNorm2,
  kProj,
  kQ,
  kK,
  kV,
  kQRope,
  kKRope,
  kAttnOut,
  kAttnMerge,
  kOProj,
  kXResid,
  kMlpGate,
  kMlpUp,
  kMlpAct,
  kMlpDown,
  kBufferCount
};

// The shape of buffer `b` for `s` positions.
std::vector<Dim> shape_of(const DecoderConfig& c, Buffer b, Dim s) {
  const Dim half = c.d_head / 2;
  switch (b) {
    case kAct0:
    case kAct1:
    case kNorm1:
    case kNorm2:
    case kProj:
    case kAttnMerge:
    case kOProj:
    case kXResid:
    case kMlpDown:
      return {s, c.d_model};
    case kMask:
    case kScores:
    case kMasked:
      return {s, s};
    case kCos:
    case kSin:
    case kX1c:
    case kX2c:
    case kT1:
    case kT2:
    case kT3:
      return {s, half};
    case kQs:
      return {s, c.d_head};
    case kKt:
      return {c.d_head, s};
    case kQ:
    case kQRope:
    case kAttnOut:
      return {c.heads, s, c.d_head};
    case kK:
    case kV:
    case kKRope:
      return {c.kv_heads, s, c.d_head};
    case kMlpGate:
    case kMlpUp:
    case kMlpAct:
      return {s, c.ffn};
    case kBufferCount:
      break;
  }
  fail("internal: unknown buffer");
}

struct Layout {
  std::array<Dim, kBufferCount> offset{};  // in floats
  Dim floats = 0;
};

// Each buffer starts on a 64-byte boundary. All arithmetic is checked: the
// total must be expressible both in Dim elements and in size_t bytes.
Layout plan(const DecoderConfig& config, Dim capacity) {
  constexpr Dim kAlignFloats =
      static_cast<Dim>(kTensorAlignment / sizeof(float));
  constexpr Dim kMaxFloats =
      std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
  Layout layout;
  for (std::size_t b = 0; b < kBufferCount; ++b) {
    Dim n = 1;
    for (const Dim d : shape_of(config, static_cast<Buffer>(b), capacity)) {
      if (n > kMaxFloats / d) fail("workspace size does not fit");
      n *= d;
    }
    if (n > kMaxFloats - (kAlignFloats - 1)) {
      fail("workspace size does not fit");
    }
    n = (n + kAlignFloats - 1) / kAlignFloats * kAlignFloats;
    if (layout.floats > kMaxFloats - n) fail("workspace size does not fit");
    layout.offset[b] = layout.floats;
    layout.floats += n;
  }
  return layout;
}

void require_capacity(const DecoderConfig& config, Dim capacity) {
  if (capacity <= 0 || capacity > config.max_positions) {
    fail("capacity must be in 1 .. max_positions");
  }
}

// --- weights ----------------------------------------------------------------

void check_shape(const Tensor& t, const std::vector<Dim>& want,
                 const char* name) {
  const std::string what = std::string("weights.") + name;
  if (want.size() == 1 && t.dtype() != DType::F32) {
    fail(what + ": dtype is not F32");
  }
  if (!t.is_contiguous()) fail(what + ": tensor is not contiguous");
  const auto sizes = t.sizes();
  if (!std::equal(sizes.begin(), sizes.end(), want.begin(), want.end())) {
    fail(what + ": shape mismatch");
  }
}

BlockWeights block_weights(const DecoderLayerWeights& w) {
  return BlockWeights{w.wq,
                      w.wk,
                      w.wv,
                      w.wo,
                      w.w_gate,
                      w.w_up,
                      w.w_down,
                      w.bq ? &*w.bq : nullptr,
                      w.bk ? &*w.bk : nullptr,
                      w.bv ? &*w.bv : nullptr,
                      &w.g1,
                      &w.g2};
}

const Tensor& head_of(const DecoderWeights& weights) {
  return weights.head ? *weights.head : weights.embedding;
}

bool overlaps(const void* a, std::size_t a_bytes, const void* b,
              std::size_t b_bytes) {
  const auto a0 = reinterpret_cast<std::uintptr_t>(a);
  const auto b0 = reinterpret_cast<std::uintptr_t>(b);
  return a_bytes != 0 && b_bytes != 0 && a0 < b0 + b_bytes && b0 < a0 + a_bytes;
}

std::size_t byte_size(const Tensor& t) {
  return static_cast<std::size_t>(t.numel()) * sizeof(float);
}

// No weight may share bytes with what a forward writes: logits or the arena.
void require_weight_disjoint(const Tensor& w, const Tensor& logits,
                             const Tensor& arena, const std::string& name) {
  if (overlaps(logits.data(), byte_size(logits), w.data(), byte_size(w))) {
    fail("logits overlaps " + name);
  }
  if (overlaps(arena.data(), byte_size(arena), w.data(), byte_size(w))) {
    fail("the workspace overlaps " + name);
  }
}

void require_weights_disjoint(const DecoderWeights& weights,
                              const Tensor& logits, const Tensor& arena) {
  require_weight_disjoint(weights.embedding, logits, arena,
                          "weights.embedding");
  require_weight_disjoint(weights.final_gain, logits, arena,
                          "weights.final_gain");
  if (weights.head) {
    require_weight_disjoint(*weights.head, logits, arena, "weights.head");
  }
  for (std::size_t l = 0; l < weights.layers.size(); ++l) {
    const DecoderLayerWeights& w = weights.layers[l];
    const std::string p = "weights.layers[" + std::to_string(l) + "].";
    const std::pair<const Tensor*, const char*> all[] = {
        {&w.wq, "wq"},
        {&w.wk, "wk"},
        {&w.wv, "wv"},
        {&w.wo, "wo"},
        {&w.w_gate, "w_gate"},
        {&w.w_up, "w_up"},
        {&w.w_down, "w_down"},
        {&w.g1, "g1"},
        {&w.g2, "g2"},
        {w.bq ? &*w.bq : nullptr, "bq"},
        {w.bk ? &*w.bk : nullptr, "bk"},
        {w.bv ? &*w.bv : nullptr, "bv"}};
    for (const auto& [t, name] : all) {
      if (t != nullptr) require_weight_disjoint(*t, logits, arena, p + name);
    }
  }
}

void require_f32(const Tensor& t, const std::string& name) {
  if (t.dtype() != DType::F32) {
    fail(name + ": decoder_forward takes F32 weights only");
  }
}

}  // namespace

std::size_t weight_bytes(const DecoderWeights& w) {
  std::size_t total = w.embedding.byte_size() + w.final_gain.byte_size();
  if (w.head) total += w.head->byte_size();
  for (const DecoderLayerWeights& l : w.layers) {
    for (const Tensor* t : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up,
                            &l.w_down, &l.g1, &l.g2}) {
      total += t->byte_size();
    }
    for (const auto* t : {&l.bq, &l.bk, &l.bv}) {
      if (*t) total += (*t)->byte_size();
    }
  }
  return total;
}

void validate_decoder_config(const DecoderConfig& c) {
  if (c.vocab <= 0 || c.d_model <= 0 || c.layers <= 0 || c.heads <= 0 ||
      c.kv_heads <= 0 || c.d_head <= 0 || c.ffn <= 0 || c.max_positions <= 0) {
    fail("config: sizes must be positive");
  }
  if (c.vocab > std::numeric_limits<std::int32_t>::max()) {
    fail("config: vocab does not fit the int32 token ids");
  }
  if (c.d_head % 2 != 0) fail("config: d_head must be even");
  if (c.heads % c.kv_heads != 0) {
    fail("config: heads must be a multiple of kv_heads");
  }
  if (c.d_model % c.d_head != 0 || c.d_model / c.d_head != c.heads) {
    fail("config: d_model must equal heads * d_head");
  }
  if (c.vocab > std::numeric_limits<Dim>::max() / c.d_model) {
    fail("config: d_model * vocab overflows");
  }
  if (!(c.rms_eps > 0.0f) || !std::isfinite(c.rms_eps)) {
    fail("config: rms_eps must be finite and positive");
  }
  if (!(c.rope_base > 0.0) || !std::isfinite(c.rope_base)) {
    fail("config: rope_base must be finite and positive");
  }
}

void validate_decoder_weights(const DecoderConfig& config,
                              const DecoderWeights& weights) {
  validate_decoder_config(config);
  const Dim d = config.d_model;
  if (weights.layers.size() != static_cast<std::size_t>(config.layers)) {
    fail("weights.layers: expected " + std::to_string(config.layers) +
         " layers, got " + std::to_string(weights.layers.size()));
  }
  check_shape(weights.embedding, {d, config.vocab}, "embedding");
  check_shape(weights.final_gain, {d}, "final_gain");
  if (config.tied_embeddings && weights.head) {
    fail("weights.head: present although the embeddings are tied");
  }
  if (!config.tied_embeddings) {
    if (!weights.head) fail("weights.head: missing (embeddings are not tied)");
    check_shape(*weights.head, {d, config.vocab}, "head");
  }
  for (std::size_t l = 0; l < weights.layers.size(); ++l) {
    try {
      detail::check_block_weights(block_weights(weights.layers[l]), d,
                                  config.kv_heads * config.d_head, config.ffn,
                                  /*any_matrix_dtype=*/true);
    } catch (const std::invalid_argument& e) {
      fail("layers[" + std::to_string(l) + "]: " + e.what());
    }
  }
}

// --- workspace --------------------------------------------------------------

struct DecoderWorkspace::Impl {
  DecoderConfig config;
  Dim capacity;
  Layout layout;
  Tensor arena;  // owns every buffer
  Tensor cos;    // read-only [capacity, d_head/2]
  Tensor sin;
  // Exact-shape views for `positions` positions, rebuilt when S changes.
  Dim positions = 0;
  std::vector<Tensor> views;  // indexed by Buffer
  std::optional<BlockScratch> scratch;

  float* at(Buffer b) {
    return static_cast<float*>(arena.data()) + layout.offset[b];
  }

  Tensor view(Buffer b, Dim s) {
    return Tensor::view(static_cast<void*>(at(b)), shape_of(config, b, s),
                        DType::F32);
  }

  void prepare(Dim s) {
    if (s == positions) return;
    positions = 0;
    scratch.reset();
    views.clear();
    views.reserve(kBufferCount);
    for (std::size_t b = 0; b < kBufferCount; ++b) {
      views.push_back(view(static_cast<Buffer>(b), s));
    }
    scratch.emplace(BlockScratch{
        AttentionScratch{views[kQs], views[kKt], views[kScores],
                         views[kMasked]},
        ops::RopeScratch{views[kX1c], views[kX2c], views[kT1], views[kT2],
                         views[kT3]},
        views[kNorm1], views[kNorm2], views[kProj], views[kQ], views[kK],
        views[kV], views[kQRope], views[kKRope], views[kAttnOut],
        views[kAttnMerge], views[kOProj], views[kXResid], views[kMlpGate],
        views[kMlpUp], views[kMlpAct], views[kMlpDown]});
    // Additive causal mask (ADR 0006 §1.3): position i sees j <= i.
    float* mask = at(kMask);
    constexpr float kBlocked = -std::numeric_limits<float>::infinity();
    for (Dim i = 0; i < s; ++i) {
      for (Dim j = 0; j < s; ++j) {
        mask[i * s + j] = j <= i ? 0.0f : kBlocked;
      }
    }
    positions = s;
  }
};

DecoderWorkspace::DecoderWorkspace(const DecoderConfig& config, Dim capacity,
                                   Allocator* allocator) {
  validate_decoder_config(config);
  require_capacity(config, capacity);
  const Layout layout = plan(config, capacity);
  Tensor arena = Tensor::empty({layout.floats}, DType::F32, allocator);
  const std::vector<Dim> table = {capacity, config.d_head / 2};
  const float* base = static_cast<const float*>(arena.data());
  Tensor cos = Tensor::view(
      static_cast<const void*>(base + layout.offset[kCos]), table, DType::F32);
  Tensor sin = Tensor::view(
      static_cast<const void*>(base + layout.offset[kSin]), table, DType::F32);
  impl_ = std::make_unique<Impl>(Impl{config,
                                      capacity,
                                      layout,
                                      std::move(arena),
                                      std::move(cos),
                                      std::move(sin),
                                      0,
                                      {},
                                      std::nullopt});
  detail::fill_rope_tables(config, capacity, impl_->at(kCos), impl_->at(kSin));
}

DecoderWorkspace::DecoderWorkspace(DecoderWorkspace&&) noexcept = default;
DecoderWorkspace& DecoderWorkspace::operator=(DecoderWorkspace&&) noexcept =
    default;
DecoderWorkspace::~DecoderWorkspace() = default;

DecoderWorkspace::Impl& DecoderWorkspace::impl() const {
  if (impl_ == nullptr) fail("workspace is moved-from");
  return *impl_;
}

std::size_t DecoderWorkspace::bytes_required(const DecoderConfig& config,
                                             Dim capacity) {
  validate_decoder_config(config);
  require_capacity(config, capacity);
  return static_cast<std::size_t>(plan(config, capacity).floats) *
         sizeof(float);
}

const DecoderConfig& DecoderWorkspace::config() const { return impl().config; }
Dim DecoderWorkspace::capacity() const { return impl().capacity; }
const Tensor& DecoderWorkspace::rope_cos() const { return impl().cos; }
const Tensor& DecoderWorkspace::rope_sin() const { return impl().sin; }

// --- forward ----------------------------------------------------------------

void decoder_forward(const DecoderConfig& config, const DecoderWeights& weights,
                     std::span<const std::int32_t> ids,
                     DecoderWorkspace& workspace, Tensor& logits,
                     const DecoderObserver& observer) {
  // --- checks, all before the first write -----------------------------------
  DecoderWorkspace::Impl& ws = workspace.impl();
  validate_decoder_weights(config, weights);
  require_f32(weights.embedding, "weights.embedding");
  if (weights.head) require_f32(*weights.head, "weights.head");
  for (std::size_t l = 0; l < weights.layers.size(); ++l) {
    const DecoderLayerWeights& w = weights.layers[l];
    for (const Tensor* t :
         {&w.wq, &w.wk, &w.wv, &w.wo, &w.w_gate, &w.w_up, &w.w_down}) {
      require_f32(*t, "layers[" + std::to_string(l) + "]");
    }
  }
  if (!detail::same_config(config, ws.config)) {
    fail("config differs from the workspace's config");
  }
  if (ids.empty() || ids.size() > static_cast<std::size_t>(ws.capacity)) {
    fail("the number of ids must be in 1 .. workspace capacity");
  }
  const Dim s = static_cast<Dim>(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || ids[i] >= config.vocab) {
      fail("ids[" + std::to_string(i) + "] = " + std::to_string(ids[i]) +
           " is outside [0, vocab)");
    }
  }
  if (logits.dtype() != DType::F32) fail("logits: dtype is not F32");
  if (!logits.is_contiguous()) fail("logits: tensor is not contiguous");
  if (logits.is_read_only()) fail("logits: tensor is read-only");
  if (logits.sizes().size() != 2 || logits.sizes()[1] != config.vocab ||
      logits.sizes()[0] < 1 || logits.sizes()[0] > s) {
    fail("logits: shape must be [n, vocab] with 1 <= n <= S");
  }
  if (overlaps(logits.data(), byte_size(logits), ids.data(),
               ids.size_bytes())) {
    fail("logits overlaps ids");
  }
  if (overlaps(logits.data(), byte_size(logits),
               static_cast<const Tensor&>(ws.arena).data(),
               byte_size(ws.arena))) {
    fail("logits overlaps the workspace");
  }
  require_weights_disjoint(weights, logits, ws.arena);

  // --- forward --------------------------------------------------------------
  ws.prepare(s);
  const Dim d = config.d_model;
  const Dim vocab = config.vocab;

  const auto show = [&](DecoderStage stage, Dim layer, Buffer b) {
    if (!observer) return;
    const Tensor seen =
        Tensor::view(static_cast<const void*>(ws.at(b)), {s, d}, DType::F32);
    observer(stage, layer, seen);
  };

  // Embedding: column ids[i] of the [d_model, vocab] matrix, exact copies.
  const float* table = static_cast<const float*>(weights.embedding.data());
  float* x = ws.at(kAct0);
  for (Dim i = 0; i < s; ++i) {
    const Dim id = ids[static_cast<std::size_t>(i)];
    for (Dim j = 0; j < d; ++j) {
      x[i * d + j] = table[j * vocab + id];
    }
  }
  show(DecoderStage::Embedding, -1, kAct0);

  // The two activation buffers alternate: a block may not write over its input.
  Buffer in = kAct0;
  Buffer out = kAct1;
  for (Dim layer = 0; layer < config.layers; ++layer) {
    block(ws.views[in],
          block_weights(weights.layers[static_cast<std::size_t>(layer)]),
          ws.views[kCos], ws.views[kSin], ws.views[kMask], config.heads,
          config.kv_heads, config.d_head, config.ffn, config.rms_eps,
          *ws.scratch, ws.views[out]);
    show(DecoderStage::Layer, layer, out);
    std::swap(in, out);
  }

  ops::rmsnorm(ws.views[in], ws.views[out], config.rms_eps);
  detail::mul_gain_rows(ws.at(out), s, d,
                        static_cast<const float*>(weights.final_gain.data()));
  show(DecoderStage::FinalNorm, -1, out);

  const Dim n = logits.sizes()[0];
  const Tensor last = Tensor::view(
      static_cast<const void*>(ws.at(out) + (s - n) * d), {n, d}, DType::F32);
  ops::matmul(last, head_of(weights), logits);
}

}  // namespace forge::models
