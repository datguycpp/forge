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
#include <forge/models/sequence_runner.hpp>
#include <forge/ops.hpp>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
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
using models::DecoderConfig;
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

class ThrowingAllocator final : public Allocator {
 public:
  int alloc_calls = 0;
  int dealloc_calls = 0;
  void* allocate(std::size_t, std::size_t) override {
    ++alloc_calls;
    throw std::bad_alloc();
  }
  void deallocate(void*, std::size_t, std::size_t) noexcept override {
    ++dealloc_calls;
  }
};

// Size-overflow checks run before any allocation; max_chunk above capacity is
// limited to capacity and accepted.
TEST(CachedDecoderAlloc, SizeOverflowRefusesWithoutAllocating) {
  const Model m = make_model(kConfig, 3, true);
  Counting alloc;

  DecoderConfig huge_cap = kConfig;
  huge_cap.max_positions = std::numeric_limits<Dim>::max();
  EXPECT_THROW(KvCache::bytes_required(huge_cap, huge_cap.max_positions),
               std::invalid_argument);
  EXPECT_THROW(KvCache(huge_cap, huge_cap.max_positions, &alloc),
               std::invalid_argument);

  CachedDecoderOptions o;
  o.capacity = huge_cap.max_positions;
  o.max_chunk = huge_cap.max_positions;
  o.allocator = &alloc;
  EXPECT_THROW(CachedDecoder::bytes_required(huge_cap, o),
               std::invalid_argument);
  EXPECT_THROW(CachedDecoder(huge_cap, m.weights, o), std::invalid_argument);

  o.max_chunk = 1;
  EXPECT_THROW(CachedDecoder::bytes_required(huge_cap, o),
               std::invalid_argument);
  EXPECT_THROW(CachedDecoder(huge_cap, m.weights, o), std::invalid_argument);
  EXPECT_EQ(alloc.calls, 0);

  CachedDecoderOptions ok;
  ok.capacity = 8;
  ok.max_chunk = std::numeric_limits<Dim>::max();
  ok.allocator = &alloc;
  CachedDecoderOptions capped = ok;
  capped.max_chunk = 8;
  EXPECT_EQ(CachedDecoder::bytes_required(kConfig, ok),
            CachedDecoder::bytes_required(kConfig, capped));
  {
    CachedDecoder d(kConfig, m.weights, ok);
    EXPECT_EQ(d.max_chunk(), 8);
    EXPECT_EQ(alloc.calls, 1);
    EXPECT_EQ(alloc.bytes, CachedDecoder::bytes_required(kConfig, ok));
  }
  EXPECT_EQ(alloc.live, 0);

  DecoderConfig huge_kv = kConfig;
  huge_kv.layers = std::numeric_limits<Dim>::max() / 2;
  EXPECT_THROW(KvCache::bytes_required(huge_kv, 4), std::invalid_argument);
  EXPECT_THROW(KvCache(huge_kv, 4, &alloc), std::invalid_argument);

  DecoderConfig huge_ffn = kConfig;
  huge_ffn.ffn = std::numeric_limits<Dim>::max() / 2;
  CachedDecoderOptions o_ffn;
  o_ffn.capacity = 4;
  o_ffn.max_chunk = 4;
  o_ffn.allocator = &alloc;
  EXPECT_THROW(CachedDecoder::bytes_required(huge_ffn, o_ffn),
               std::invalid_argument);
  EXPECT_THROW(CachedDecoder(huge_ffn, m.weights, o_ffn),
               std::invalid_argument);
  EXPECT_EQ(alloc.calls, 1);
}

TEST(CachedDecoderAlloc, ThrowingAllocatorDoesNotDeallocateOrLeak) {
  const Model m = make_model(kConfig, 4, true);
  ThrowingAllocator throwing;
  EXPECT_THROW(KvCache(kConfig, 8, &throwing), std::bad_alloc);
  EXPECT_EQ(throwing.alloc_calls, 1);
  EXPECT_EQ(throwing.dealloc_calls, 0);

  CachedDecoderOptions o;
  o.capacity = 8;
  o.max_chunk = 4;
  o.allocator = &throwing;
  EXPECT_THROW(CachedDecoder(kConfig, m.weights, o), std::bad_alloc);
  EXPECT_EQ(throwing.alloc_calls, 2);
  EXPECT_EQ(throwing.dealloc_calls, 0);
}

// The counter does count.
TEST(CachedDecoderAlloc, CounterSeesAllocations) {
  const long before = g_alloc_calls.load();
  void* p = ::operator new(8);
  ::operator delete(p);
  EXPECT_EQ(g_alloc_calls.load(), before + 1);
}

TEST(CpuRunnerAlloc, NoAllocationInAppend) {
  const Model m = make_model(kConfig, 5, true);
  const auto ids = make_ids(kConfig, 100, 6);
  ops::set_num_threads(4);
  {
    auto runner = models::make_cpu_runner(kConfig, m.weights, {128, 32});
    const std::atomic<bool> cancel{false};
    const long before = g_alloc_calls.load();
    runner->append(std::span(ids).first(90), &cancel);
    for (std::size_t i = 90; i < ids.size(); ++i) {
      runner->append(std::span(ids).subspan(i, 1));
    }
    runner->truncate(10);
    runner->append(std::span(ids).first(50));
    static_cast<void>(runner->stats());
    EXPECT_EQ(g_alloc_calls.load(), before);
  }
  ops::set_num_threads(0);
}

}  // namespace
}  // namespace forge::testing
