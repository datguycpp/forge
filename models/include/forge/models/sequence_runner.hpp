#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <forge/models/decoder.hpp>
#include <forge/shape.hpp>
#include <memory>
#include <span>

// One sequence of a model on some backend (ADR 0004): the unit of backend
// dispatch. The CPU implementation is here; accelerators/ has the Metal one.

namespace forge::models {

struct RunnerOptions {
  // Longest sequence: 1 .. config.max_positions.
  Dim capacity = 0;
  // Ids are processed in chunks of at most this many positions; 0 is the
  // backend's default.
  Dim max_chunk = 0;
};

struct RunnerStats {
  // Memory for the KV cache and scratch.
  std::size_t state_bytes = 0;
  // Weights the runner reads where the model holds them, and weights it had to
  // copy.
  std::size_t weight_bytes_shared = 0;
  std::size_t weight_bytes_copied = 0;
  // From command buffers the GPU completed; zero on the CPU.
  std::uint64_t gpu_command_buffers = 0;
  std::uint64_t gpu_dispatches = 0;
  double gpu_seconds = 0;
};

// The contract every backend keeps. Not thread-safe: one call at a time.
class SequenceRunner {
 public:
  virtual ~SequenceRunner() = default;
  SequenceRunner(const SequenceRunner&) = delete;
  SequenceRunner& operator=(const SequenceRunner&) = delete;

  virtual const DecoderConfig& config() const = 0;
  virtual Dim capacity() const = 0;
  virtual Dim max_chunk() const = 0;
  virtual Dim length() const = 0;  // ids the sequence holds

  // Keeps the first `length` ids. std::invalid_argument, changing nothing, when
  // it is negative or more than length().
  virtual void truncate(Dim length) = 0;

  // Appends `ids` and returns the config().vocab logits of the last one, valid
  // until the next append() or the runner's end.
  //
  // Refusals change nothing: std::invalid_argument for no ids or an id outside
  // [0, vocab), KvCacheOverflow when length() + ids.size() > capacity().
  //
  // `cancel` is looked at before each chunk at least. Found set, the result is
  // empty, finished chunks stay and length() tells how many ids were taken.
  // After any exception from the backend itself (metal::DeviceError) the same
  // holds: length() counts finished chunks only, and the runner is usable.
  virtual std::span<const float> append(
      std::span<const std::int32_t> ids,
      const std::atomic<bool>* cancel = nullptr) = 0;

  // append() that writes the logits of every id: `logits` is
  // [ids.size(), config().vocab]. For validation: may allocate, cannot be
  // cancelled. Refuses as append() does, and with std::invalid_argument when
  // the size of `logits` is wrong. A runner that does not have it throws
  // std::logic_error, as this default does.
  virtual void append_all_logits(std::span<const std::int32_t> ids,
                                 std::span<float> logits);

  virtual RunnerStats stats() const = 0;

 protected:
  SequenceRunner() = default;
};

// CachedDecoder with a KvCache of its own. The weights are borrowed.
std::unique_ptr<SequenceRunner> make_cpu_runner(const DecoderConfig& config,
                                                const DecoderWeights& weights,
                                                const RunnerOptions& options);
// The bytes it takes. Throws as the constructors do for bad options.
std::size_t cpu_runner_bytes(const DecoderConfig& config,
                             const RunnerOptions& options);

}  // namespace forge::models
