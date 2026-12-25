#pragma once

#include <cstddef>
#include <forge/allocator.hpp>
#include <forge/models/decoder.hpp>
#include <forge/shape.hpp>
#include <memory>
#include <span>
#include <stdexcept>

// The KV cache (F-22, ADR 0016): one sequence's keys and values for all
// layers. CachedDecoder (cached_decoder.hpp) fills and reads it. The memory
// layout is private.

namespace forge::models {

// Thrown by CachedDecoder when the ids do not fit: length() + ids is more than
// the capacity of the cache or of the decoder.
class KvCacheOverflow : public std::length_error {
 public:
  using std::length_error::length_error;
};

// Positions 0 .. length()-1 are stored. A stored key is the key after its bias
// and after RoPE; a stored value is the value after its bias. A new cache has
// length 0. Only CachedDecoder adds positions.
//
// The cache is not tied to the weights that filled it. Continuing it with a
// decoder of the same config and other weights is not detected and gives
// meaningless logits; reset() first.
//
// Storage is one allocation of bytes_required() bytes, taken from `allocator`
// at construction (nullptr: the default CPU allocator; borrowed, it must
// outlive the cache) and returned by the destructor, plus small bookkeeping
// from the heap. The buffer is not cleared, so pages of positions never
// written need not become resident (that is up to the allocator and the OS).
// No member function allocates, except to throw.
//
// Move-only. A moved-from cache can only be destroyed or assigned to: every
// member function, and a CachedDecoder given it, throws std::invalid_argument.
// Not thread-safe while a decoder writes to it or truncate() runs.
class KvCache {
 public:
  // Throws std::invalid_argument on a config validate_decoder_config refuses,
  // on capacity outside 1 .. config.max_positions and on a size that does not
  // fit, before allocating. Allocation failure throws what the allocator does
  // (std::bad_alloc).
  KvCache(const DecoderConfig& config, Dim capacity,
          Allocator* allocator = nullptr);
  KvCache(KvCache&&) noexcept;
  KvCache& operator=(KvCache&&) noexcept;
  KvCache(const KvCache&) = delete;
  KvCache& operator=(const KvCache&) = delete;
  ~KvCache();

  // 8 * layers * kv_heads * d_head * capacity (F32 keys and values). Throws as
  // the constructor does for bad arguments.
  static std::size_t bytes_required(const DecoderConfig& config, Dim capacity);

  const DecoderConfig& config() const;
  Dim capacity() const;
  Dim length() const;

  // Keeps the first `length` positions. Throws std::invalid_argument, changing
  // nothing, when `length` is negative or more than length().
  void truncate(Dim length);
  void reset();  // truncate(0)

  // Copies one stored key or value vector into `out`, for tests and tools.
  // Throws std::invalid_argument, writing nothing, unless 0 <= layer < layers,
  // 0 <= kv_head < kv_heads, 0 <= position < length() and out.size() == d_head.
  void read_key(Dim layer, Dim kv_head, Dim position,
                std::span<float> out) const;
  void read_value(Dim layer, Dim kv_head, Dim position,
                  std::span<float> out) const;

 private:
  struct Impl;
  Impl& impl() const;  // throws when moved-from
  friend class CachedDecoder;
  std::unique_ptr<Impl> impl_;
};

}  // namespace forge::models
