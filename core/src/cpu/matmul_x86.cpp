// x86-64 matmul kernels: SSE2 (the baseline, multiply then add) and AVX2+FMA
// (fused), the latter only when both the CPU and the OS support it.

#include "matmul_kernels.hpp"
#include "vecmath_kernels.hpp"

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>

#include <cmath>

namespace forge::cpu {
namespace {
namespace sse2 {

#define FORGE_TARGET
using Vec = __m128;
inline constexpr Dim kW = 4;
inline constexpr int kMR = 4;
inline constexpr int kNV = 2;
inline constexpr Dim kKC = 256;
inline constexpr Dim kRowsPath = 1;
inline constexpr Dim kPackRows = 4;

inline Vec vzero() noexcept { return _mm_setzero_ps(); }
inline Vec vload(const float* p) noexcept { return _mm_loadu_ps(p); }
inline void vstore(float* p, Vec v) noexcept { _mm_storeu_ps(p, v); }
inline Vec vdup(float x) noexcept { return _mm_set1_ps(x); }
// Two roundings. This file is built with -ffp-contract=off, so the compiler
// cannot fuse them.
inline Vec vmadd(Vec acc, Vec b, Vec x) noexcept {
  return _mm_add_ps(acc, _mm_mul_ps(b, x));
}
inline float smadd(float acc, float b, float x) noexcept { return acc + b * x; }

#include "matmul_tile.hpp"
#undef FORGE_TARGET

}  // namespace sse2

namespace avx2 {

#define FORGE_TARGET __attribute__((target("avx2,fma")))
using Vec = __m256;
inline constexpr Dim kW = 8;
inline constexpr int kMR = 6;
inline constexpr int kNV = 2;
inline constexpr Dim kKC = 256;
inline constexpr Dim kRowsPath = 1;
inline constexpr Dim kPackRows = 6;

FORGE_TARGET inline Vec vzero() noexcept { return _mm256_setzero_ps(); }
FORGE_TARGET inline Vec vload(const float* p) noexcept {
  return _mm256_loadu_ps(p);
}
FORGE_TARGET inline void vstore(float* p, Vec v) noexcept {
  _mm256_storeu_ps(p, v);
}
FORGE_TARGET inline Vec vdup(float x) noexcept { return _mm256_set1_ps(x); }
FORGE_TARGET inline Vec vmadd(Vec acc, Vec b, Vec x) noexcept {
  return _mm256_fmadd_ps(b, x, acc);
}
FORGE_TARGET inline float smadd(float acc, float b, float x) noexcept {
  return __builtin_fmaf(b, x, acc);
}

#include "matmul_tile.hpp"
#undef FORGE_TARGET

}  // namespace avx2

}  // namespace

// AVX2 and FMA need the instructions (CPUID) and an OS that saves the YMM
// registers (OSXSAVE, then XCR0 bits 1 and 2).
bool cpu_has_avx2_fma() noexcept {
  unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) return false;
  constexpr unsigned kFma = 1u << 12;
  constexpr unsigned kOsxsave = 1u << 27;
  constexpr unsigned kAvx = 1u << 28;
  if ((ecx & (kFma | kOsxsave | kAvx)) != (kFma | kOsxsave | kAvx)) {
    return false;
  }
  unsigned lo = 0, hi = 0;
  __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  if ((lo & 6u) != 6u) return false;
  if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) return false;
  return (ebx & (1u << 5)) != 0;  // AVX2
}

void add_x86_kernels(KernelList& list) noexcept {
  list.add({"sse2", ops::MatmulRounding::MulThenAdd, true, &sse2::kernel,
            sse2::kKC, sse2::kMR, sse2::kNR, sse2::kRowsPath, sse2::kPackRows});
  if (cpu_has_avx2_fma()) {
    list.add({"avx2", ops::MatmulRounding::Fused, true, &avx2::kernel,
              avx2::kKC, avx2::kMR, avx2::kNR, avx2::kRowsPath,
              avx2::kPackRows});
  }
}

}  // namespace forge::cpu

#else

namespace forge::cpu {
void add_x86_kernels(KernelList&) noexcept {}
}  // namespace forge::cpu

#endif
