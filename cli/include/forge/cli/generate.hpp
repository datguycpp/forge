// The generation loop (F-21, ADR 0015): prompt ids, one forward pass per new
// token, the sampler, the stop checks and streaming text.
//
// The forward pass sits behind LogitsSource. DecoderSource runs the decoder
// with a KV cache (ADR 0016); UncachedDecoderSource runs it over the whole
// sequence at every step, for comparison (--no-cache). On the CPU both give the
// same bits.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <forge/accelerators/backend.hpp>
#include <forge/models/loader.hpp>
#include <forge/models/sequence_runner.hpp>
#include <forge/sampling.hpp>
#include <forge/text/tokenizer.hpp>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace forge::cli {

struct SourceStats {
  models::RunnerStats stats;
  // Changes whenever the underlying runner is replaced, so callers can diff
  // counters per answer without comparing across different runners.
  std::uint64_t runner_id = 0;
};

class LogitsSource {
 public:
  virtual ~LogitsSource() = default;

  virtual std::int32_t vocab_size() const = 0;
  // Longest sequence the model has positions for.
  virtual std::int64_t max_positions() const = 0;
  // Memory needed to run sequences of up to `positions` tokens.
  virtual std::size_t bytes_required(std::int64_t positions) const = 0;
  // Called once before a generation whose sequences stay within `capacity`,
  // with bytes_required(capacity) <= memory_limit. A source may take more than
  // `capacity` needs, within the limit.
  virtual void reserve(std::int64_t capacity, std::size_t memory_limit) = 0;
  // The vocab_size() logits of the last position of `ids`, valid until the
  // next call. Empty when `cancel` was set before the pass finished.
  virtual std::span<const float> next(std::span<const std::int32_t> ids,
                                      const std::atomic<bool>* cancel) = 0;
  // How many leading positions of the last next() came from a cache.
  virtual std::int64_t reused_positions() const { return 0; }
  // Current runner statistics, when a runner has been reserved.
  virtual std::optional<SourceStats> runner_stats() const {
    return std::nullopt;
  }
};

// Cached decoder. next() keeps the longest prefix of `ids` that the cache
// already holds (but runs at least the last id) and appends the rest, so a
// chat turn pays only for what is new in it. `model` is borrowed and must
// outlive the source; `engine` is kept alive by the source.
class DecoderSource final : public LogitsSource {
 public:
  DecoderSource(const models::LoadedModel& model,
                std::shared_ptr<accelerators::Engine> engine);
  ~DecoderSource() override;

  std::int32_t vocab_size() const override;
  std::int64_t max_positions() const override;
  // The KV cache and the decoder's scratch.
  std::size_t bytes_required(std::int64_t positions) const override;
  // Takes more than `capacity` when that fits the limit, so that later, longer
  // sequences keep the cache: the whole context on the CPU, a power of two, at
  // least 4,096 positions, on the GPU. Growing drops the cache.
  void reserve(std::int64_t capacity, std::size_t memory_limit) override;
  std::span<const float> next(std::span<const std::int32_t> ids,
                              const std::atomic<bool>* cancel) override;
  std::int64_t reused_positions() const override;
  std::optional<SourceStats> runner_stats() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Uncached decoder. `model` is borrowed and must outlive the source.
class UncachedDecoderSource final : public LogitsSource {
 public:
  explicit UncachedDecoderSource(const models::LoadedModel& model);
  ~UncachedDecoderSource() override;

  std::int32_t vocab_size() const override;
  std::int64_t max_positions() const override;
  std::size_t bytes_required(std::int64_t positions) const override;
  void reserve(std::int64_t capacity, std::size_t memory_limit) override;
  std::span<const float> next(std::span<const std::int32_t> ids,
                              const std::atomic<bool>* cancel) override;
  std::optional<SourceStats> runner_stats() const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The ids that end a generation: every one of generation_config.json and of
// config.json.
std::vector<std::int64_t> stop_ids(const models::LoadedModel& model);

enum class StopReason {
  Eos,
  MaxTokens,
  ContextLimit,  // max_position_embeddings
  MemoryLimit,   // the cap on the decoder's memory
  Cancelled,
  OutputClosed,  // the text callback returned false
};

// The prompt is empty or cannot get even one new token. what() says which
// limit.
class PromptTooLong : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Budget {
  std::int64_t new_tokens = 0;                // at most this many
  StopReason reason = StopReason::MaxTokens;  // why it is not more
  std::int64_t capacity = 0;  // longest sequence that will be run
};

// Pure arithmetic: no work is done for a prompt that does not fit.
Budget plan(const LogitsSource& source, std::int64_t prompt_tokens,
            std::int64_t max_new_tokens, std::size_t memory_limit);

struct Generation {
  std::vector<std::int32_t> ids;  // new tokens, the stopping EOS included
  StopReason reason = StopReason::MaxTokens;
  double first_token_seconds = 0;  // from the start to the first token
  double total_seconds = 0;
  std::int64_t reused_tokens = 0;  // prompt tokens already in the cache
};

// Receives each non-empty piece of text. Returning false stops.
using TextSink = std::function<bool(std::string_view)>;

struct GenerateOptions {
  std::int64_t max_new_tokens = 512;
  std::size_t memory_limit = static_cast<std::size_t>(-1);
  std::vector<std::int64_t> eos;
  const std::atomic<bool>* cancel = nullptr;
};

// The sampler sees the prompt and the generated ids as history, and must have
// been built for source.vocab_size(). The EOS token's text is not emitted;
// neither is that of any other special token. The pieces passed to `sink` are
// whole UTF-8 characters and join to tokenizer.decode() of the ids without
// the stopping EOS id (unless `sink` stopped early).
// Throws PromptTooLong before doing anything, std::invalid_argument on a prompt
// id outside the vocabulary.
Generation generate(LogitsSource& source, const text::Tokenizer& tokenizer,
                    std::span<const std::int32_t> prompt,
                    sampling::Sampler& sampler, const GenerateOptions& options,
                    const TextSink& sink);

}  // namespace forge::cli
