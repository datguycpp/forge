#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <forge/allocator.hpp>
#include <forge/models/decoder.hpp>
#include <forge/models/kv_cache.hpp>
#include <forge/shape.hpp>
#include <memory>
#include <span>

// The decoder with a KV cache (F-22, ADR 0016).
//
// Weight matrices may have any DType. With F32 or BF16 ones holding the same
// values the bits are the same; Q8 and Q4 give other results (ADR 0018).
//
// Bit identity. Let `seq` be the ids already in the cache followed by the ids
// of the call. The returned logits are bit for bit those decoder_forward()
// (for Q8 and Q4, which it does not take: one call with every id) gives for the
// last position of `seq`, however `seq` was divided into calls and whatever
// ops::num_threads() is. The stored keys and values do not depend on the
// division either. This assumes that the same machine, floating-point rounding
// mode (round-to-nearest) and weights are used throughout, and that no
// intermediate value of decoder_forward() is non-finite or underflows; ADR
// 0016 states these exceptions.

namespace forge::models {

struct CachedDecoderOptions {
  // Longest sequence (cached positions plus new ids) this decoder can run:
  // 1 .. config.max_positions.
  Dim capacity = 0;
  // Ids are processed in chunks of at most this many positions; at least 1. A
  // value above `capacity` is taken as `capacity`. It changes speed and scratch
  // memory, never a bit.
  Dim max_chunk = 128;
  // Source of the scratch memory: nullptr is the default CPU allocator.
  // Borrowed; must outlive the decoder.
  Allocator* allocator = nullptr;
  // For tests and tools. When set, called on the calling thread after each
  // layer of each chunk, with the number of positions cached before that chunk
  // and the layer (0-based). It may set the cancel flag of the running call,
  // or throw: the exception leaves prefill()/decode() and the current chunk is
  // discarded. It must not use the decoder or the cache of the running call,
  // except that cache.length() may be read.
  void (*after_layer)(void* context, Dim chunk_start, Dim layer) = nullptr;
  void* after_layer_context = nullptr;
};

// Binds a config and weights and owns all scratch memory. The weights are
// borrowed: the DecoderWeights object's tensors must outlive the decoder, and
// its tensors and `layers` vector must not be replaced while it lives.
//
// Construction validates everything, allocates the scratch (one allocation of
// bytes_required() bytes from the allocator, plus small bookkeeping from the
// heap), computes the RoPE tables for positions 0 .. capacity-1 and starts the
// worker threads that ops::num_threads() asks for at that moment. After that,
// prefill() and decode() do not allocate on the heap or through the allocator,
// the first call included; only throwing may. Raising ops::set_num_threads()
// after construction lets a later call start the additional threads, which
// allocates.
//
// One decoder may serve several caches in turn. One call at a time per
// decoder; different decoders, with different caches, may run on different
// threads at once (also when they share the weights).
//
// Move-only. A moved-from decoder can only be destroyed or assigned to: every
// member function throws std::invalid_argument.
class CachedDecoder {
 public:
  // Throws std::invalid_argument on a bad config, bad weights (as
  // validate_decoder_weights), capacity outside 1 .. max_positions, max_chunk
  // < 1 or a size that does not fit.
  CachedDecoder(const DecoderConfig& config, const DecoderWeights& weights,
                const CachedDecoderOptions& options);
  CachedDecoder(CachedDecoder&&) noexcept;
  CachedDecoder& operator=(CachedDecoder&&) noexcept;
  CachedDecoder(const CachedDecoder&) = delete;
  CachedDecoder& operator=(const CachedDecoder&) = delete;
  ~CachedDecoder();

  // The bytes the constructor takes from `options.allocator` (the cache is
  // separate). Grows with max_chunk * capacity, not capacity squared. Throws
  // as the constructor does for a bad config or options.
  static std::size_t bytes_required(const DecoderConfig& config,
                                    const CachedDecoderOptions& options);

  const DecoderConfig& config() const;
  Dim capacity() const;
  Dim max_chunk() const;  // after the limit by capacity

  // Appends `ids` to the sequence in `cache` and returns the config().vocab
  // logits of the last position. The span points into the decoder and is valid
  // until the next call on this decoder, its destruction or assignment.
  //
  // Refusals, checked in this order before anything is written, leave the
  // cache untouched:
  //   std::invalid_argument  moved-from decoder or cache; a cache whose config
  //                          differs from this decoder's in any field; empty
  //                          ids;
  //   KvCacheOverflow        cache.length() + ids.size() exceeds
  //                          min(cache.capacity(), capacity());
  //   std::invalid_argument  an id outside [0, vocab).
  // A cache longer than capacity() overflows for any ids.
  //
  // Cancellation. `cancel`, when not nullptr, is read before each layer of
  // each chunk and after the last layer of a chunk. When it is found set, the
  // result is an empty span, the current chunk is discarded and the chunks
  // finished before it stay: cache.length() tells how many ids were taken
  // (a multiple of max_chunk() past the length before the call). The cache is
  // usable as it is, and continuing with the remaining ids gives the same bits
  // as an uninterrupted call. A flag that is set at entry appends nothing.
  // A non-empty result means all ids were appended.
  //
  // An exception from inside a chunk (only after_layer can raise one) leaves
  // the cache the same way. cache.length() advances only when a chunk is
  // finished.
  std::span<const float> prefill(KvCache& cache,
                                 std::span<const std::int32_t> ids,
                                 const std::atomic<bool>* cancel = nullptr);
  // prefill() that writes the logits of every id: `logits` is [ids.size(),
  // vocab], else std::invalid_argument. The last row has prefill()'s bits.
  void prefill_all_logits(KvCache& cache, std::span<const std::int32_t> ids,
                          std::span<float> logits);
  // prefill() with the one id.
  std::span<const float> decode(KvCache& cache, std::int32_t id,
                                const std::atomic<bool>* cancel = nullptr);

 private:
  struct Impl;
  Impl& impl() const;  // throws when moved-from
  std::unique_ptr<Impl> impl_;
};

}  // namespace forge::models
