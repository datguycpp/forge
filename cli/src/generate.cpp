#include "forge/cli/generate.hpp"

#include <algorithm>
#include <chrono>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/decoder.hpp>
#include <forge/tensor.hpp>
#include <string>

namespace forge::cli {
namespace {

// Thrown by the decoder's observer to leave a forward pass between layers.
struct Interrupted {};

bool is_set(const std::atomic<bool>* flag) {
  return flag != nullptr && flag->load();
}

}  // namespace

struct DecoderSource::Impl {
  const models::LoadedModel& model;
  std::optional<models::KvCache> cache;
  std::optional<models::CachedDecoder> decoder;
  std::vector<std::int32_t> cached;  // the ids the cache holds, or a prefix
  std::int64_t reused = 0;
};

DecoderSource::DecoderSource(const models::LoadedModel& model)
    : impl_(new Impl{model, {}, {}, {}, 0}) {}

DecoderSource::~DecoderSource() = default;

std::int32_t DecoderSource::vocab_size() const {
  return static_cast<std::int32_t>(impl_->model.config.vocab);
}

std::int64_t DecoderSource::max_positions() const {
  return impl_->model.config.max_positions;
}

std::size_t DecoderSource::bytes_required(std::int64_t positions) const {
  models::CachedDecoderOptions options;
  options.capacity = positions;
  return models::KvCache::bytes_required(impl_->model.config, positions) +
         models::CachedDecoder::bytes_required(impl_->model.config, options);
}

void DecoderSource::reserve(std::int64_t capacity, std::size_t memory_limit) {
  if (impl_->cache && impl_->cache->capacity() >= capacity) return;
  if (bytes_required(max_positions()) <= memory_limit) {
    capacity = max_positions();
  }
  impl_->decoder.reset();  // never two of either at once
  impl_->cache.reset();
  impl_->cached.clear();
  impl_->cached.reserve(static_cast<std::size_t>(capacity));
  models::CachedDecoderOptions options;
  options.capacity = capacity;
  impl_->cache.emplace(impl_->model.config, capacity);
  impl_->decoder.emplace(impl_->model.config, impl_->model.weights, options);
}

std::span<const float> DecoderSource::next(std::span<const std::int32_t> ids,
                                           const std::atomic<bool>* cancel) {
  Impl& s = *impl_;
  if (!s.decoder) {
    throw std::invalid_argument("DecoderSource: reserve() was not called");
  }
  if (ids.empty() ||
      ids.size() > static_cast<std::size_t>(s.cache->capacity())) {
    throw std::invalid_argument(
        "DecoderSource: the number of ids must be in 1 .. capacity");
  }
  // A stored position depends only on the ids up to it, so the common prefix
  // is what a fresh run would have computed. The last id always runs: its
  // logits are not stored.
  std::size_t keep = 0;
  const std::size_t most = std::min(s.cached.size(), ids.size() - 1);
  while (keep < most && s.cached[keep] == ids[keep]) ++keep;
  s.cache->truncate(static_cast<Dim>(keep));
  s.cached.resize(keep);
  s.reused = static_cast<std::int64_t>(keep);
  const std::span<const float> logits =
      s.decoder->prefill(*s.cache, ids.subspan(keep), cancel);
  // A cancelled call leaves its finished chunks in the cache.
  const auto length = static_cast<std::ptrdiff_t>(s.cache->length());
  s.cached.insert(s.cached.end(),
                  ids.begin() + static_cast<std::ptrdiff_t>(keep),
                  ids.begin() + length);
  return logits;
}

std::int64_t DecoderSource::reused_positions() const { return impl_->reused; }

struct UncachedDecoderSource::Impl {
  const models::LoadedModel& model;
  Tensor logits;
  std::optional<models::DecoderWorkspace> workspace;
};

UncachedDecoderSource::UncachedDecoderSource(const models::LoadedModel& model)
    : impl_(new Impl{
          model, Tensor::empty({1, model.config.vocab}, DType::F32), {}}) {}

UncachedDecoderSource::~UncachedDecoderSource() = default;

std::int32_t UncachedDecoderSource::vocab_size() const {
  return static_cast<std::int32_t>(impl_->model.config.vocab);
}

std::int64_t UncachedDecoderSource::max_positions() const {
  return impl_->model.config.max_positions;
}

std::size_t UncachedDecoderSource::bytes_required(
    std::int64_t positions) const {
  return models::DecoderWorkspace::bytes_required(impl_->model.config,
                                                  positions);
}

void UncachedDecoderSource::reserve(std::int64_t capacity, std::size_t) {
  if (impl_->workspace && impl_->workspace->capacity() >= capacity) return;
  impl_->workspace.reset();  // never two workspaces at once
  impl_->workspace.emplace(impl_->model.config, capacity);
}

std::span<const float> UncachedDecoderSource::next(
    std::span<const std::int32_t> ids, const std::atomic<bool>* cancel) {
  if (!impl_->workspace) {
    throw std::invalid_argument(
        "UncachedDecoderSource: reserve() was not called");
  }
  models::DecoderObserver observer;
  if (cancel != nullptr) {
    observer = [cancel](models::DecoderStage, Dim, const Tensor&) {
      if (cancel->load()) throw Interrupted{};
    };
  }
  try {
    models::decoder_forward(impl_->model.config, impl_->model.weights, ids,
                            *impl_->workspace, impl_->logits, observer);
  } catch (const Interrupted&) {
    return {};
  }
  return {static_cast<const float*>(impl_->logits.data()),
          static_cast<std::size_t>(impl_->model.config.vocab)};
}

std::vector<std::int64_t> stop_ids(const models::LoadedModel& model) {
  std::vector<std::int64_t> out = model.model_config.eos_token_ids;
  if (model.generation) {
    const auto& more = model.generation->eos_token_ids;
    out.insert(out.end(), more.begin(), more.end());
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

Budget plan(const LogitsSource& source, std::int64_t prompt_tokens,
            std::int64_t max_new_tokens, std::size_t memory_limit) {
  const std::int64_t positions = source.max_positions();
  if (prompt_tokens < 1) throw PromptTooLong("the prompt has no tokens");
  if (max_new_tokens < 1) {
    throw std::invalid_argument("plan: max_new_tokens must be positive");
  }
  if (prompt_tokens >= positions) {
    throw PromptTooLong("the prompt has " + std::to_string(prompt_tokens) +
                        " tokens and the model has " +
                        std::to_string(positions) +
                        " positions: no room for an answer");
  }
  if (source.bytes_required(prompt_tokens) > memory_limit) {
    throw PromptTooLong(
        "the prompt has " + std::to_string(prompt_tokens) +
        " tokens, which need " +
        std::to_string(source.bytes_required(prompt_tokens) >> 20) +
        " MiB of decoder memory, more than the limit of " +
        std::to_string(memory_limit >> 20) + " MiB");
  }

  Budget b{max_new_tokens, StopReason::MaxTokens, 0};
  if (b.new_tokens > positions - prompt_tokens) {
    b.new_tokens = positions - prompt_tokens;
    b.reason = StopReason::ContextLimit;
  }
  // The last new token is never fed back.
  b.capacity = prompt_tokens + b.new_tokens - 1;
  if (source.bytes_required(b.capacity) > memory_limit) {
    std::int64_t fits = prompt_tokens, too_big = b.capacity;
    while (too_big - fits > 1) {
      const std::int64_t mid = fits + (too_big - fits) / 2;
      (source.bytes_required(mid) > memory_limit ? too_big : fits) = mid;
    }
    b.capacity = fits;
    b.new_tokens = fits - prompt_tokens + 1;
    b.reason = StopReason::MemoryLimit;
  }
  return b;
}

Generation generate(LogitsSource& source, const text::Tokenizer& tokenizer,
                    std::span<const std::int32_t> prompt,
                    sampling::Sampler& sampler, const GenerateOptions& options,
                    const TextSink& sink) {
  using Clock = std::chrono::steady_clock;
  const auto start = Clock::now();
  const auto seconds = [start] {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };

  const Budget budget = plan(source, static_cast<std::int64_t>(prompt.size()),
                             options.max_new_tokens, options.memory_limit);
  for (const std::int32_t id : prompt) {
    if (id < 0 || id >= source.vocab_size()) {
      throw std::invalid_argument("generate: prompt id " + std::to_string(id) +
                                  " is outside the model's vocabulary");
    }
  }
  source.reserve(budget.capacity, options.memory_limit);

  Generation out;
  out.reason = budget.reason;
  std::vector<std::int32_t> history(prompt.begin(), prompt.end());
  history.reserve(static_cast<std::size_t>(budget.capacity) + 1);
  text::StreamDecoder stream(tokenizer);
  bool open = true;
  const auto emit = [&](const std::string& piece) {
    if (open && !piece.empty()) open = sink(piece);
  };

  for (std::int64_t i = 0; i < budget.new_tokens; ++i) {
    std::span<const float> logits;
    if (!is_set(options.cancel)) {
      logits = source.next(history, options.cancel);
      if (i == 0) out.reused_tokens = source.reused_positions();
    }
    if (logits.empty() || is_set(options.cancel)) {
      out.reason = StopReason::Cancelled;
      break;
    }
    const std::int32_t id = sampler.sample(logits, history);
    if (i == 0) out.first_token_seconds = seconds();
    out.ids.push_back(id);
    history.push_back(id);
    if (std::find(options.eos.begin(), options.eos.end(), id) !=
        options.eos.end()) {
      out.reason = StopReason::Eos;
      break;
    }
    emit(stream.push(id));
    if (!open) {
      out.reason = StopReason::OutputClosed;
      break;
    }
  }
  emit(stream.finish());
  if (!open) out.reason = StopReason::OutputClosed;
  out.total_seconds = seconds();
  return out;
}

}  // namespace forge::cli
