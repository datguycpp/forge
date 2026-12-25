#pragma once

#include <forge/allocator.hpp>
#include <forge/models/kv_cache.hpp>

// The cache's layout, shared by kv_cache.cpp and cached_decoder.cpp.
//
// One buffer; per layer, per KV head: the keys, then the values.
//
//   keys    the matrix K^T [d_head, capacity] cut into blocks of kBlock
//           positions (the last one shorter), each block [d_head, width]
//           row-major. Block b starts b * kBlock * d_head floats in. A block
//           is what Q @ K^T reads as its second operand, and positions never
//           written stay in blocks that are never touched.
//   values  [capacity, d_head] row-major: P @ V needs V as one matrix, since
//           a matmul cannot continue the sum of another.

namespace forge::models {

struct KvCache::Impl {
  static constexpr Dim kBlock = 256;

  DecoderConfig config;
  Dim capacity = 0;
  Dim length = 0;
  Allocator* allocator = nullptr;
  float* data = nullptr;
  std::size_t bytes = 0;

  Impl() = default;
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  ~Impl() {
    if (data != nullptr) {
      allocator->deallocate(data, bytes, kTensorAlignment);
    }
  }

  float* keys(Dim layer, Dim head) const {
    return data +
           (layer * config.kv_heads + head) * 2 * capacity * config.d_head;
  }
  float* values(Dim layer, Dim head) const {
    return keys(layer, head) + capacity * config.d_head;
  }
  // Positions in the block that starts at `first` (a multiple of kBlock).
  Dim block_width(Dim first) const {
    return capacity - first < kBlock ? capacity - first : kBlock;
  }
  // Element j of the key at `position` is key_at(...)[j * stride].
  float* key_at(Dim layer, Dim head, Dim position, Dim& stride) const {
    const Dim first = position / kBlock * kBlock;
    stride = block_width(first);
    return keys(layer, head) + first * config.d_head + (position - first);
  }
};

}  // namespace forge::models
