#pragma once

#include <cstddef>
#include <cstdint>
#include <forge/accelerators/metal.hpp>
#include <forge/models/sequence_runner.hpp>
#include <memory>
#include <span>

// The decoder on the GPU (ADR 0004): embedding, every layer, the KV cache, the
// final norm and the logits. One command buffer per chunk; the CPU reads the
// logits of the last position and nothing else.
//
// Numerics: held to F64 references by the metal_* tolerance rows, not
// bit-identical to the CPU. The same calls give the same bits; another division
// of the ids into calls or chunks may not.

namespace forge::metal {

class Decoder final : public models::SequenceRunner {
 public:
  // The default for RunnerOptions::max_chunk.
  static constexpr Dim kDefaultChunk = 256;

  // Weights that context->allocator() made are used in place; others are
  // copied into it. They are borrowed either way. Allocates everything the
  // runner will need. Throws std::invalid_argument for a config or weights the
  // decoder cannot run (d_head above 256 included) or bad options, and
  // std::bad_alloc.
  Decoder(std::shared_ptr<Context> context, const models::DecoderConfig& config,
          const models::DecoderWeights& weights,
          const models::RunnerOptions& options);
  ~Decoder() override;

  static std::size_t bytes_required(const models::DecoderConfig& config,
                                    const models::RunnerOptions& options);

  const models::DecoderConfig& config() const override;
  Dim capacity() const override;
  Dim max_chunk() const override;
  Dim length() const override;
  void truncate(Dim length) override;
  std::span<const float> append(
      std::span<const std::int32_t> ids,
      const std::atomic<bool>* cancel = nullptr) override;
  models::RunnerStats stats() const override;

  // append() that also gives the logits of every id: `logits` is
  // [ids.size(), vocab]. For validation; takes a buffer of
  // max_chunk() * vocab floats while it runs.
  void append_all_logits(std::span<const std::int32_t> ids,
                         std::span<float> logits);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace forge::metal
