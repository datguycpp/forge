// x86-64 matmul kernels: SSE2 (the baseline, multiply then add) and AVX2+FMA
// (fused), the latter only when both the CPU and the OS support it.

#include "matmul_kernels.hpp"
#include "vecmath_kernels.hpp"

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <forge/quant.hpp>
#include <type_traits>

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
inline Vec vload(const std::uint16_t* p) noexcept {
  // Load only 4 uint16 values (8 bytes) so we never read past the row end.
  const __m128i x = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
  return _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), x));
}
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
FORGE_TARGET inline Vec vload(const std::uint16_t* p) noexcept {
  const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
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
  list.add({"sse2", ops::MatmulRounding::MulThenAdd, true, &sse2::kernel<float>,
            sse2::kKC, sse2::kMR, sse2::kNR, sse2::kRowsPath, sse2::kPackRows,
            false, 0, &sse2::kernel<std::uint16_t>});
  if (cpu_has_avx2_fma()) {
    list.add({"avx2", ops::MatmulRounding::Fused, true, &avx2::kernel<float>,
              avx2::kKC, avx2::kMR, avx2::kNR, avx2::kRowsPath, avx2::kPackRows,
              false, 0, &avx2::kernel<std::uint16_t>});
  }
}

}  // namespace forge::cpu

#else

namespace forge::cpu {
void add_x86_kernels(KernelList&) noexcept {}
}  // namespace forge::cpu

#endif
