// sample() does not allocate. The complete set of global allocation functions
// is replaced, as in tests/ffi/ffi_test.cpp, so that ASan sees matched pairs.
#include <gtest/gtest.h>
#include <stdlib.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <forge/sampling.hpp>
#include <new>
#include <vector>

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

namespace {

TEST(SamplingAlloc, SampleDoesNotAllocate) {
  using forge::sampling::SamplingParams;
  constexpr std::int32_t kVocab = 151936;  // Qwen2.5-0.5B
  // Flat logits, so that top-p keeps most of the vocabulary.
  std::vector<float> logits(kVocab);
  for (std::size_t i = 0; i < logits.size(); ++i)
    logits[i] = static_cast<float>(i % 97) / 97.0f;
  const std::vector<std::int32_t> history{1, 2, 2, 151935};

  for (const SamplingParams& p :
       {SamplingParams{}, SamplingParams{0.7f, 20, 0.8f, 1.1f, false},
        SamplingParams{1.0f, 0, 0.9f, 1.0f, false},
        SamplingParams{1.0f, 100000, 1.0f, 1.0f, false},
        SamplingParams{1.0f, 0, 1.0f, 1.1f, true}}) {
    forge::sampling::Sampler s(kVocab, p, 1);
    const long before = g_alloc_calls.load();
    for (int i = 0; i < 3; ++i) s.sample(logits, history);
    EXPECT_EQ(g_alloc_calls.load(), before)
        << "top_k " << p.top_k << " top_p " << p.top_p;
  }
}

// The counter does count: a vector allocates once.
TEST(SamplingAlloc, CounterSeesAllocations) {
  const long before = g_alloc_calls.load();
  void* p = ::operator new(8);
  ::operator delete(p);
  EXPECT_EQ(g_alloc_calls.load(), before + 1);
}

}  // namespace
