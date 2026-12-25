// F-22: prefill() and decode() do not allocate, the first call included, and
// the two allocator users take exactly bytes_required(). The complete set of
// global allocation functions is replaced, as in
// tests/core/sampling_alloc_test.cpp, so that ASan sees matched pairs.

#include <gtest/gtest.h>
#include <stdlib.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <forge/models/cached_decoder.hpp>
#include <forge/ops.hpp>
#include <new>
#include <span>
#include <vector>

#include "decoder_reference.hpp"

namespace {

std::atomic<long> g_alloc_calls{0};

void* allocate(std::size_t n, std::size_t align) {
  g_alloc_calls.fetch_add(1);
  if (n == 0) n = 1;
  if (align <= alignof(std::max_align_t)) return std::malloc(n);
  void* p = nullptr;
  return posix_memalign(&p, align, n) == 0 ? p : nullptr;
}

void* allocate_or_throw(std::size_t n, std::size_t align) {
  if (void* p = allocate(n, align)) return p;
  throw std::bad_alloc();
}

}  // namespace

void* operator new(std::size_t n) { return allocate_or_throw(n, 0); }
void* operator new[](std::size_t n) { return allocate_or_throw(n, 0); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
  return allocate(n, 0);
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
  return allocate(n, 0);
}
void* operator new(std::size_t n, std::align_val_t a) {
  return allocate_or_throw(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
  return allocate_or_throw(n, static_cast<std::size_t>(a));
}
void* operator new(std::size_t n, std::align_val_t a,
                   const std::nothrow_t&) noexcept {
  return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a,
                     const std::nothrow_t&) noexcept {
  return allocate(n, static_cast<std::size_t>(a));
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept {
  std::free(p);
}
void operator delete(void* p, std::align_val_t,
                     const std::nothrow_t&) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::align_val_t,
                       const std::nothrow_t&) noexcept {
  std::free(p);
}

namespace forge::testing {
namespace {

using models::CachedDecoder;
using models::CachedDecoderOptions;
using models::KvCache;

// Wide enough that the matmuls of a prefill and of the logits are split over
// the worker threads.
constexpr models::DecoderConfig kConfig{9000, 256, 2,     4,       2,    64,
                                        320,  128, 1e-6f, 10000.0, false};

class Counting final : public Allocator {
 public:
  int calls = 0;
  int live = 0;
  std::size_t bytes = 0;
  void* allocate(std::size_t n, std::size_t alignment) override {
    ++calls;
    ++live;
    bytes += n;
    return default_cpu_allocator().allocate(n, alignment);
  }
  void deallocate(void* p, std::size_t n,
                  std::size_t alignment) noexcept override {
    --live;
    bytes -= n;
    default_cpu_allocator().deallocate(p, n, alignment);
  }
};

// The first test of the binary that uses the pool: nothing has warmed it up.
TEST(CachedDecoderAlloc, NoAllocationAfterConstruction) {
  const Model m = make_model(kConfig, 1, true);
  const auto ids = make_ids(kConfig, 100, 2);
  ops::set_num_threads(8);
  Counting scratch, stored;
  {
    CachedDecoderOptions o;
    o.capacity = 128;
    o.max_chunk = 32;
    o.allocator = &scratch;
    CachedDecoder d(kConfig, m.weights, o);
    KvCache cache(kConfig, 128, &stored);
    EXPECT_EQ(scratch.calls, 1);
    EXPECT_EQ(scratch.bytes, CachedDecoder::bytes_required(kConfig, o));
    EXPECT_EQ(stored.calls, 1);
    EXPECT_EQ(stored.bytes, KvCache::bytes_required(kConfig, 128));
    EXPECT_EQ(stored.bytes, 8u * 2 * 2 * 64 * 128);

    const std::atomic<bool> cancel{false};
    const long before = g_alloc_calls.load();
    d.prefill(cache, std::span(ids).first(90), &cancel);
    for (std::size_t i = 90; i < ids.size(); ++i) d.decode(cache, ids[i]);
    cache.truncate(10);
    d.prefill(cache, std::span(ids).first(50));
    cache.reset();
    d.decode(cache, ids[0]);
    EXPECT_EQ(g_alloc_calls.load(), before);
    EXPECT_EQ(scratch.calls, 1);
    EXPECT_EQ(stored.calls, 1);
  }
  EXPECT_EQ(scratch.live, 0);
  EXPECT_EQ(stored.live, 0);
  EXPECT_EQ(scratch.bytes, 0u);
  ops::set_num_threads(0);
}

// The counter does count.
TEST(CachedDecoderAlloc, CounterSeesAllocations) {
  const long before = g_alloc_calls.load();
  void* p = ::operator new(8);
  ::operator delete(p);
  EXPECT_EQ(g_alloc_calls.load(), before + 1);
}

}  // namespace
}  // namespace forge::testing
