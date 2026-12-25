#include <atomic>
#include <cstddef>
#include <cstdint>
#include <forge/dtype.hpp>
#include <forge/models/cached_decoder.hpp>
#include <forge/models/kv_cache.hpp>
#include <forge/models/sequence_runner.hpp>
#include <memory>
#include <span>

namespace forge::models {
namespace {

CachedDecoderOptions decoder_options(const RunnerOptions& options) {
  CachedDecoderOptions out;
  out.capacity = options.capacity;
  if (options.max_chunk != 0) out.max_chunk = options.max_chunk;
  return out;
}

std::size_t tensor_bytes(const Tensor& t) {
  return static_cast<std::size_t>(t.numel()) * dtype_size(t.dtype());
}

std::size_t weight_bytes(const DecoderWeights& w) {
  std::size_t total = tensor_bytes(w.embedding) + tensor_bytes(w.final_gain);
  if (w.head) total += tensor_bytes(*w.head);
  for (const DecoderLayerWeights& l : w.layers) {
    for (const Tensor* t : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up,
                            &l.w_down, &l.g1, &l.g2}) {
      total += tensor_bytes(*t);
    }
    for (const auto* t : {&l.bq, &l.bk, &l.bv}) {
      if (*t) total += tensor_bytes(**t);
    }
  }
  return total;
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

  RunnerStats stats() const override { return stats_; }

 private:
  std::size_t state_bytes_ = 0;
  KvCache cache_;
  CachedDecoder decoder_;
  RunnerStats stats_;
};

}  // namespace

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
