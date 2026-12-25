#include <forge/models/kv_cache.hpp>
#include <limits>
#include <stdexcept>
#include <string>

#include "kv_cache_impl.hpp"

namespace forge::models {
namespace {

[[noreturn]] void fail(const std::string& why) {
  throw std::invalid_argument("kv cache: " + why);
}

}  // namespace

std::size_t KvCache::bytes_required(const DecoderConfig& config, Dim capacity) {
  validate_decoder_config(config);
  if (capacity <= 0 || capacity > config.max_positions) {
    fail("capacity must be in 1 .. max_positions");
  }
  constexpr Dim kMaxBytes = std::numeric_limits<std::ptrdiff_t>::max();
  Dim n = 2 * static_cast<Dim>(sizeof(float));
  for (const Dim d :
       {config.layers, config.kv_heads, config.d_head, capacity}) {
    if (n > kMaxBytes / d) fail("size does not fit");
    n *= d;
  }
  return static_cast<std::size_t>(n);
}

KvCache::KvCache(const DecoderConfig& config, Dim capacity,
                 Allocator* allocator) {
  const std::size_t bytes = bytes_required(config, capacity);
  impl_ = std::make_unique<Impl>();
  impl_->config = config;
  impl_->capacity = capacity;
  impl_->allocator =
      allocator != nullptr ? allocator : &default_cpu_allocator();
  impl_->bytes = bytes;
  impl_->data =
      static_cast<float*>(impl_->allocator->allocate(bytes, kTensorAlignment));
}

KvCache::KvCache(KvCache&&) noexcept = default;
KvCache& KvCache::operator=(KvCache&&) noexcept = default;
KvCache::~KvCache() = default;

KvCache::Impl& KvCache::impl() const {
  if (impl_ == nullptr) fail("cache is moved-from");
  return *impl_;
}

const DecoderConfig& KvCache::config() const { return impl().config; }
Dim KvCache::capacity() const { return impl().capacity; }
Dim KvCache::length() const { return impl().length; }

void KvCache::truncate(Dim length) {
  Impl& c = impl();
  if (length < 0 || length > c.length) {
    fail("truncate: length must be in 0 .. " + std::to_string(c.length));
  }
  c.length = length;
}

void KvCache::reset() { impl().length = 0; }

void KvCache::read_key(Dim layer, Dim kv_head, Dim position,
                       std::span<float> out) const {
  const Impl& c = impl();
  if (layer < 0 || layer >= c.config.layers || kv_head < 0 ||
      kv_head >= c.config.kv_heads || position < 0 || position >= c.length ||
      out.size() != static_cast<std::size_t>(c.config.d_head)) {
    fail("read_key: argument out of range");
  }
  Dim stride = 0;
  const float* key = c.key_at(layer, kv_head, position, stride);
  for (Dim j = 0; j < c.config.d_head; ++j) {
    out[static_cast<std::size_t>(j)] = key[j * stride];
  }
}

void KvCache::read_value(Dim layer, Dim kv_head, Dim position,
                         std::span<float> out) const {
  const Impl& c = impl();
  if (layer < 0 || layer >= c.config.layers || kv_head < 0 ||
      kv_head >= c.config.kv_heads || position < 0 || position >= c.length ||
      out.size() != static_cast<std::size_t>(c.config.d_head)) {
    fail("read_value: argument out of range");
  }
  const float* value = c.values(layer, kv_head) + position * c.config.d_head;
  for (Dim j = 0; j < c.config.d_head; ++j) {
    out[static_cast<std::size_t>(j)] = value[j];
  }
}

}  // namespace forge::models
