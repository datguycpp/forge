#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <forge/accelerators/metal_decoder.hpp>
#include <forge/models/kv_cache.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "commands.hpp"
#include "rope_tables.hpp"

namespace forge::metal {
namespace {

[[noreturn]] void fail(const std::string& why) {
  throw std::invalid_argument("metal decoder: " + why);
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    fail("size overflows");
  }
  return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b) {
    fail("size overflows");
  }
  return a + b;
}

void check_u32(Dim value, const char* name) {
  if (value < 1 ||
      value > static_cast<Dim>(std::numeric_limits<std::uint32_t>::max())) {
    fail(std::string(name) + " must be in [1, UINT32_MAX]");
  }
}

void check_u32_mul(Dim a, Dim b, const char* what) {
  const auto limit =
      static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
  if (a < 1 || b < 1 ||
      static_cast<std::size_t>(a) > limit / static_cast<std::size_t>(b)) {
    fail(std::string(what) + " exceeds UINT32_MAX");
  }
}

struct StatePlan {
  std::size_t rope_bytes = 0;
  std::size_t ids_bytes = 0;
  std::size_t d_chunk_bytes = 0;
  std::size_t ffn_chunk_bytes = 0;
  std::size_t kv_layer_bytes = 0;
  std::size_t logits_bytes = 0;
  std::size_t total = 0;
};

StatePlan plan_state(const models::DecoderConfig& config,
                     const models::RunnerOptions& options, Dim& out_chunk) {
  models::validate_decoder_config(config);
  if (config.d_head > 256) {
    fail("d_head must be <= 256");
  }
  if (options.capacity <= 0 || options.capacity > config.max_positions) {
    fail("capacity must be in 1 .. max_positions");
  }
  if (options.max_chunk < 0) {
    fail("max_chunk must be >= 0");
  }
  const Dim raw_chunk =
      options.max_chunk == 0 ? Decoder::kDefaultChunk : options.max_chunk;
  out_chunk = std::min(raw_chunk, options.capacity);

  check_u32(options.capacity, "capacity");
  check_u32(config.d_model, "d_model");
  check_u32(config.ffn, "ffn");
  check_u32(config.vocab, "vocab");
  check_u32(config.heads, "heads");
  check_u32(config.kv_heads, "kv_heads");
  check_u32(config.d_head, "d_head");
  // Commands::add and Commands::swiglu take flat element counts as uint32_t.
  check_u32_mul(out_chunk, config.d_model, "max_chunk * d_model");
  check_u32_mul(out_chunk, config.ffn, "max_chunk * ffn");

  const auto cap = static_cast<std::size_t>(options.capacity);
  const auto m = static_cast<std::size_t>(out_chunk);
  const auto d = static_cast<std::size_t>(config.d_model);
  const auto kv_dim = checked_mul(static_cast<std::size_t>(config.kv_heads),
                                  static_cast<std::size_t>(config.d_head));
  const auto half = static_cast<std::size_t>(config.d_head / 2);
  const auto ffn = static_cast<std::size_t>(config.ffn);
  const auto vocab = static_cast<std::size_t>(config.vocab);
  const auto layers = static_cast<std::size_t>(config.layers);

  // Guard past * kv_dim and (m - 1) * d conversions to Dim in Ref::floats().
  const auto max_dim =
      static_cast<std::size_t>(std::numeric_limits<Dim>::max());
  if (checked_mul(cap, kv_dim) > max_dim || checked_mul(m, d) > max_dim) {
    fail("size overflows Dim");
  }

  StatePlan p;
  p.rope_bytes = checked_mul(checked_mul(cap, half), sizeof(float));
  p.ids_bytes = checked_mul(m, sizeof(std::int32_t));
  p.d_chunk_bytes = checked_mul(checked_mul(m, d), sizeof(float));
  p.ffn_chunk_bytes = checked_mul(checked_mul(m, ffn), sizeof(float));
  p.kv_layer_bytes = checked_mul(checked_mul(cap, kv_dim), sizeof(float));
  p.logits_bytes = checked_mul(vocab, sizeof(float));

  std::size_t total = 0;
  total = checked_add(total, checked_mul(2, p.rope_bytes));
  total = checked_add(total, p.ids_bytes);
  total = checked_add(total, checked_mul(5, p.d_chunk_bytes));
  total = checked_add(total, checked_mul(3, p.ffn_chunk_bytes));
  total =
      checked_add(total, checked_mul(checked_mul(2, layers), p.kv_layer_bytes));
  total = checked_add(total, p.logits_bytes);
  p.total = total;
  return p;
}

struct OwnedBuffer {
  Context* context = nullptr;
  void* ptr = nullptr;
  std::size_t bytes = 0;
  Ref ref{};

  OwnedBuffer() = default;
  OwnedBuffer(Context& ctx, std::size_t n) : context(&ctx), bytes(n) {
    ptr = ctx.allocator().allocate(n, kTensorAlignment);
    const std::optional<Ref> found = find(ctx, ptr, n);
    if (!found) {
      ctx.allocator().deallocate(ptr, n, kTensorAlignment);
      ptr = nullptr;
      throw std::runtime_error(
          "metal decoder: allocated buffer not found in context");
    }
    ref = *found;
  }
  ~OwnedBuffer() { reset(); }
  OwnedBuffer(const OwnedBuffer&) = delete;
  OwnedBuffer& operator=(const OwnedBuffer&) = delete;
  OwnedBuffer(OwnedBuffer&& other) noexcept
      : context(other.context),
        ptr(other.ptr),
        bytes(other.bytes),
        ref(other.ref) {
    other.context = nullptr;
    other.ptr = nullptr;
    other.bytes = 0;
    other.ref = {};
  }
  OwnedBuffer& operator=(OwnedBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      context = other.context;
      ptr = other.ptr;
      bytes = other.bytes;
      ref = other.ref;
      other.context = nullptr;
      other.ptr = nullptr;
      other.bytes = 0;
      other.ref = {};
    }
    return *this;
  }

  void reset() noexcept {
    if (ptr != nullptr) {
      context->allocator().deallocate(ptr, bytes, kTensorAlignment);
      context = nullptr;
      ptr = nullptr;
      bytes = 0;
      ref = {};
    }
  }
};

struct LayerRefs {
  Weight wq, wk, wv, wo, w_gate, w_up, w_down;
  Ref g1, g2;
  Ref bq, bk, bv;
};

}  // namespace

struct Decoder::Impl {
  // Declared first so Context outlives every OwnedBuffer destroyed after it.
  std::shared_ptr<Context> context;
  models::DecoderConfig config{};
  Dim capacity = 0;
  Dim max_chunk = 0;
  Dim length = 0;
  std::size_t state_bytes = 0;
  std::size_t weight_bytes_shared = 0;
  std::size_t weight_bytes_copied = 0;
  GpuCounters counters{};

  OwnedBuffer rope_cos;
  OwnedBuffer rope_sin;
  OwnedBuffer ids;
  OwnedBuffer x;
  OwnedBuffer norm;
  OwnedBuffer q;
  OwnedBuffer attn;
  OwnedBuffer proj;
  OwnedBuffer gate;
  OwnedBuffer up;
  OwnedBuffer act;
  std::vector<OwnedBuffer> keys;
  std::vector<OwnedBuffer> values;
  OwnedBuffer logits;

  std::vector<OwnedBuffer> copied_weights;
  std::vector<LayerRefs> layers;
  Ref final_gain{};
  Weight embedding{};
  Weight head{};

  Ref bind_ref(const Tensor& t) {
    const std::size_t bytes = t.byte_size();
    if (const std::optional<Ref> found = find(*context, t.data(), bytes)) {
      weight_bytes_shared += bytes;
      return *found;
    }
    OwnedBuffer buf(*context, bytes);
    std::memcpy(buf.ptr, t.data(), bytes);
    const Ref r = buf.ref;
    copied_weights.push_back(std::move(buf));
    weight_bytes_copied += bytes;
    return r;
  }

  Weight bind_weight(const Tensor& t) { return Weight{bind_ref(t), t.dtype()}; }

  Ref bind_optional_ref(const std::optional<Tensor>& t) {
    return t ? bind_ref(*t) : Ref{};
  }

  void validate_ids(std::span<const std::int32_t> token_ids) const {
    if (token_ids.empty()) {
      fail("no ids");
    }
    const Dim room = capacity - length;
    if (room < 0 || token_ids.size() > static_cast<std::size_t>(room)) {
      throw models::KvCacheOverflow(
          "metal decoder: " + std::to_string(length) +
          " cached positions and " + std::to_string(token_ids.size()) +
          " ids exceed the capacity of " + std::to_string(capacity));
    }
    for (std::size_t i = 0; i < token_ids.size(); ++i) {
      if (token_ids[i] < 0 || token_ids[i] >= config.vocab) {
        fail("ids[" + std::to_string(i) +
             "] = " + std::to_string(token_ids[i]) + " is outside [0, vocab)");
      }
    }
  }

  void encode_chunk(Commands& cmd, Dim past, Dim m, Ref logits_out,
                    bool all_rows, bool compute_logits) const {
    const Dim d = config.d_model;
    const Dim kv_dim = config.kv_heads * config.d_head;
    const Dim kv_off = past * kv_dim;
    const Dim half = config.d_head / 2;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(config.d_head));

    cmd.gather(embedding, ids.ref, x.ref, m, d, config.vocab);
    for (std::size_t l = 0; l < layers.size(); ++l) {
      const LayerRefs& w = layers[l];
      const Ref k_dst = keys[l].ref.floats(kv_off);
      const Ref v_dst = values[l].ref.floats(kv_off);

      cmd.norm(x.ref, w.g1, norm.ref, m, d, config.rms_eps);
      cmd.matmul(norm.ref, w.wq, q.ref, m, d, d, w.bq);
      cmd.overlap();
      cmd.matmul(norm.ref, w.wk, k_dst, m, d, kv_dim, w.bk);
      cmd.overlap();
      cmd.matmul(norm.ref, w.wv, v_dst, m, d, kv_dim, w.bv);
      cmd.rope(q.ref, rope_cos.ref, rope_sin.ref, m, config.heads, half, past,
               q_scale);
      cmd.overlap();
      cmd.rope(k_dst, rope_cos.ref, rope_sin.ref, m, config.kv_heads, half,
               past, 1.0f);
      cmd.attention(q.ref, keys[l].ref, values[l].ref, attn.ref, m, past,
                    config.heads, config.kv_heads, config.d_head);
      cmd.matmul(attn.ref, w.wo, proj.ref, m, d, d);
      cmd.add(x.ref, proj.ref, m * d);

      cmd.norm(x.ref, w.g2, norm.ref, m, d, config.rms_eps);
      cmd.matmul(norm.ref, w.w_gate, gate.ref, m, d, config.ffn);
      cmd.overlap();
      cmd.matmul(norm.ref, w.w_up, up.ref, m, d, config.ffn);
      cmd.swiglu(gate.ref, up.ref, act.ref, m * config.ffn);
      cmd.matmul(act.ref, w.w_down, proj.ref, m, config.ffn, d);
      cmd.add(x.ref, proj.ref, m * d);
    }

    if (compute_logits) {
      if (all_rows) {
        cmd.norm(x.ref, final_gain, norm.ref, m, d, config.rms_eps);
        cmd.matmul(norm.ref, head, logits_out, m, d, config.vocab);
      } else {
        cmd.norm(x.ref.floats((m - 1) * d), final_gain, norm.ref, 1, d,
                 config.rms_eps);
        cmd.matmul(norm.ref, head, logits_out, 1, d, config.vocab);
      }
    }
  }
};

std::size_t Decoder::bytes_required(const models::DecoderConfig& config,
                                    const models::RunnerOptions& options) {
  Dim unused_chunk = 0;
  return plan_state(config, options, unused_chunk).total;
}

Decoder::Decoder(std::shared_ptr<Context> context,
                 const models::DecoderConfig& config,
                 const models::DecoderWeights& weights,
                 const models::RunnerOptions& options) {
  if (context == nullptr) {
    fail("context is null");
  }
  Dim resolved_chunk = 0;
  const StatePlan sp = plan_state(config, options, resolved_chunk);
  models::validate_decoder_weights(config, weights);

  impl_ = std::make_unique<Impl>();
  Impl& s = *impl_;
  s.context = std::move(context);
  s.config = config;
  s.capacity = options.capacity;
  s.max_chunk = resolved_chunk;
  s.state_bytes = sp.total;

  // Allocate state buffers first; any failure unwinds via RAII.
  s.rope_cos = OwnedBuffer(*s.context, sp.rope_bytes);
  s.rope_sin = OwnedBuffer(*s.context, sp.rope_bytes);
  models::detail::fill_rope_tables(config, s.capacity,
                                   static_cast<float*>(s.rope_cos.ptr),
                                   static_cast<float*>(s.rope_sin.ptr));
  s.ids = OwnedBuffer(*s.context, sp.ids_bytes);
  s.x = OwnedBuffer(*s.context, sp.d_chunk_bytes);
  s.norm = OwnedBuffer(*s.context, sp.d_chunk_bytes);
  s.q = OwnedBuffer(*s.context, sp.d_chunk_bytes);
  s.attn = OwnedBuffer(*s.context, sp.d_chunk_bytes);
  s.proj = OwnedBuffer(*s.context, sp.d_chunk_bytes);
  s.gate = OwnedBuffer(*s.context, sp.ffn_chunk_bytes);
  s.up = OwnedBuffer(*s.context, sp.ffn_chunk_bytes);
  s.act = OwnedBuffer(*s.context, sp.ffn_chunk_bytes);

  s.keys.reserve(static_cast<std::size_t>(config.layers));
  s.values.reserve(static_cast<std::size_t>(config.layers));
  for (Dim l = 0; l < config.layers; ++l) {
    s.keys.emplace_back(*s.context, sp.kv_layer_bytes);
    s.values.emplace_back(*s.context, sp.kv_layer_bytes);
  }
  s.logits = OwnedBuffer(*s.context, sp.logits_bytes);

  // Bind layers, final_gain, embedding, then untied head. Tied embeddings are
  // looked up and counted once.
  s.layers.reserve(weights.layers.size());
  for (const models::DecoderLayerWeights& w : weights.layers) {
    LayerRefs r;
    r.wq = s.bind_weight(w.wq);
    r.wk = s.bind_weight(w.wk);
    r.wv = s.bind_weight(w.wv);
    r.wo = s.bind_weight(w.wo);
    r.w_gate = s.bind_weight(w.w_gate);
    r.w_up = s.bind_weight(w.w_up);
    r.w_down = s.bind_weight(w.w_down);
    r.g1 = s.bind_ref(w.g1);
    r.g2 = s.bind_ref(w.g2);
    r.bq = s.bind_optional_ref(w.bq);
    r.bk = s.bind_optional_ref(w.bk);
    r.bv = s.bind_optional_ref(w.bv);
    s.layers.push_back(r);
  }
  s.final_gain = s.bind_ref(weights.final_gain);
  s.embedding = s.bind_weight(weights.embedding);
  s.head = config.tied_embeddings ? s.embedding : s.bind_weight(*weights.head);
}

Decoder::~Decoder() = default;

const models::DecoderConfig& Decoder::config() const { return impl_->config; }

Dim Decoder::capacity() const { return impl_->capacity; }

Dim Decoder::max_chunk() const { return impl_->max_chunk; }

Dim Decoder::length() const { return impl_->length; }

void Decoder::truncate(Dim length) {
  if (length < 0 || length > impl_->length) {
    fail("truncate length " + std::to_string(length) + " is outside [0, " +
         std::to_string(impl_->length) + "]");
  }
  impl_->length = length;
}

std::span<const float> Decoder::append(std::span<const std::int32_t> ids,
                                       const std::atomic<bool>* cancel) {
  Impl& s = *impl_;
  s.validate_ids(ids);
  const auto cancelled = [cancel] {
    return cancel != nullptr && cancel->load();
  };

  const auto step = static_cast<std::size_t>(s.max_chunk);
  for (std::size_t first = 0; first < ids.size(); first += step) {
    if (cancelled()) return {};
    const std::size_t n = std::min(step, ids.size() - first);
    const Dim m = static_cast<Dim>(n);
    const bool is_last = (first + n == ids.size());

    std::memcpy(s.ids.ptr, ids.data() + first, n * sizeof(std::int32_t));
    Commands cmd(*s.context);
    s.encode_chunk(cmd, s.length, m, s.logits.ref, /*all_rows=*/false,
                   /*compute_logits=*/is_last);
    cmd.run(s.counters);
    if (is_last && cancelled()) return {};
    s.length += m;
  }
  return {static_cast<const float*>(s.logits.ptr),
          static_cast<std::size_t>(s.config.vocab)};
}

void Decoder::append_all_logits(std::span<const std::int32_t> ids,
                                std::span<float> logits) {
  Impl& s = *impl_;
  s.validate_ids(ids);
  const auto vocab = static_cast<std::size_t>(s.config.vocab);
  if (ids.size() > std::numeric_limits<std::size_t>::max() / vocab ||
      logits.size() != ids.size() * vocab) {
    fail("logits size does not match ids.size() * vocab");
  }

  const std::size_t chunk_logits_bytes = checked_mul(
      checked_mul(static_cast<std::size_t>(s.max_chunk), vocab), sizeof(float));
  OwnedBuffer chunk_logits(*s.context, chunk_logits_bytes);

  const auto step = static_cast<std::size_t>(s.max_chunk);
  for (std::size_t first = 0; first < ids.size(); first += step) {
    const std::size_t n = std::min(step, ids.size() - first);
    const Dim m = static_cast<Dim>(n);

    std::memcpy(s.ids.ptr, ids.data() + first, n * sizeof(std::int32_t));
    Commands cmd(*s.context);
    s.encode_chunk(cmd, s.length, m, chunk_logits.ref, /*all_rows=*/true,
                   /*compute_logits=*/true);
    cmd.run(s.counters);
    std::memcpy(logits.data() + first * vocab, chunk_logits.ptr,
                n * vocab * sizeof(float));
    s.length += m;
  }
}

models::RunnerStats Decoder::stats() const {
  const Impl& s = *impl_;
  return models::RunnerStats{s.state_bytes,         s.weight_bytes_shared,
                             s.weight_bytes_copied, s.counters.command_buffers,
                             s.counters.dispatches, s.counters.gpu_seconds};
}

}  // namespace forge::metal
