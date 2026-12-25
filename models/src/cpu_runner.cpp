#include <atomic>
#include <cstddef>
#include <cstdint>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/kv_cache.hpp>
#include <forge/models/sequence_runner.hpp>
#include <memory>
#include <span>
#include <stdexcept>

namespace forge::models {
namespace {

CachedDecoderOptions decoder_options(const RunnerOptions& options) {
  CachedDecoderOptions out;
  out.capacity = options.capacity;
  if (options.max_chunk != 0) out.max_chunk = options.max_chunk;
  return out;
}

class CpuRunner final : public SequenceRunner {
 public:
  CpuRunner(const DecoderConfig& config, const DecoderWeights& weights,
            const RunnerOptions& options)
      : state_bytes_(cpu_runner_bytes(config, options)),
        cache_(config, options.capacity),
        decoder_(config, weights, decoder_options(options)) {
    stats_.state_bytes = state_bytes_;
    stats_.weight_bytes_shared = weight_bytes(weights);
  }

  const DecoderConfig& config() const override { return decoder_.config(); }
  Dim capacity() const override { return cache_.capacity(); }
  Dim max_chunk() const override { return decoder_.max_chunk(); }
  Dim length() const override { return cache_.length(); }

  void truncate(Dim length) override { cache_.truncate(length); }

  std::span<const float> append(
      std::span<const std::int32_t> ids,
      const std::atomic<bool>* cancel = nullptr) override {
    return decoder_.prefill(cache_, ids, cancel);
  }

  void append_all_logits(std::span<const std::int32_t> ids,
                         std::span<float> logits) override {
    decoder_.prefill_all_logits(cache_, ids, logits);
  }

  RunnerStats stats() const override { return stats_; }

 private:
  std::size_t state_bytes_ = 0;
  KvCache cache_;
  CachedDecoder decoder_;
  RunnerStats stats_;
};

}  // namespace

void SequenceRunner::append_all_logits(std::span<const std::int32_t>,
                                       std::span<float>) {
  throw std::logic_error("this runner has no append_all_logits");
}

std::unique_ptr<SequenceRunner> make_cpu_runner(const DecoderConfig& config,
                                                const DecoderWeights& weights,
                                                const RunnerOptions& options) {
  return std::make_unique<CpuRunner>(config, weights, options);
}

std::size_t cpu_runner_bytes(const DecoderConfig& config,
                             const RunnerOptions& options) {
  return KvCache::bytes_required(config, options.capacity) +
         CachedDecoder::bytes_required(config, decoder_options(options));
}

}  // namespace forge::models
