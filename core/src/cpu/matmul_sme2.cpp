// SME2 matmul (arm64), fused. Compiled only when the compiler can build SME2
// code (FORGE_HAVE_SME2, set by CMake from a compile-and-link check) and
// selected only when the running CPU reports FEAT_SME2. Nothing here assumes a
// vector length: V = the streaming vector length in floats, read at run time.
//
// ZA is switched on and off here, by hand, and the kernels below are declared
// as sharing ZA with their caller. The compiler's __arm_new("za") would do the
// same but calls __arm_tpidr2_save from compiler-rt, which a -nodefaultlibs
// link (rustc, over our static archive) does not have. The one case that
// routine handles, a caller with a lazy ZA save pending, runs NEON instead.
//
// Three shapes of kernel, all keeping one ascending-k accumulator per element
// in ZA:
//   - panel: a 2V x 2V block of c in the four tiles ZA0..ZA3. Each k adds the
//     outer product a[rows, k] x b[k, cols] (FMOPA). a has to be transposed
//     first; b is read in place.
//   - wide: V x 4V, the same with the tiles side by side, for up to V rows
//     (which would leave half of a square block's tiles idle).
//   - rows: one row of c spread over ZA array vector groups. Each k adds
//     a[k] * b[k, cols] (multi-vector FMLA). Nothing is transposed.

#include "matmul_kernels.hpp"

#if defined(__aarch64__) && defined(FORGE_HAVE_SME2)
#include <arm_neon.h>
#include <arm_sme.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace forge::cpu {
namespace {

// The only workspace: the transposed panel of a, on the stack of the calling
// thread. 64 KiB whatever the vector length; the k block shrinks as V grows.
constexpr Dim kPanelFloats = 16384;
// The FMLA row path takes one row of any width, and up to this many rows while
// a row is one pass over k (n <= col_tile^2); otherwise the FMOPA panel is
// faster (measured on Apple M4).
constexpr Dim kRowsPath = 2;
// Splitting across threads pays only once b (k x n floats) does not sit in
// cache, so that the product is bound by memory: each core cluster has one SME
// unit, and threads sharing it only get in each other's way. 8 MiB of b,
// measured on Apple M4.
constexpr Dim kSplitMinB = Dim{1} << 21;

bool has_sme2() noexcept {
#if defined(__APPLE__)
  int value = 0;
  std::size_t size = sizeof value;
  return sysctlbyname("hw.optional.arm.FEAT_SME2", &value, &size, nullptr, 0) ==
             0 &&
         value != 0;
#elif defined(__linux__)
  return (getauxval(AT_HWCAP2) & (1UL << 37)) != 0;  // HWCAP2_SME2
#else
  return false;
#endif
}

// Executes RDSVL, so only call once has_sme2() is true.
__attribute__((target("sme2"))) Dim streaming_vl_floats() noexcept {
  return static_cast<Dim>(svcntsw());
}

// ap[p * width + r] = a[r * lda + p] for r < rows, p < kc. Rows >= rows are
// left untouched: the kernel's predicates never read them into ZA.
void transpose_panel(const float* a, Dim lda, Dim rows, Dim kc, Dim width,
                     float* ap) noexcept {
  Dim r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float* a0 = a + r * lda;
    const float* a1 = a0 + lda;
    const float* a2 = a1 + lda;
    const float* a3 = a2 + lda;
    Dim p = 0;
    for (; p + 4 <= kc; p += 4) {
      const float32x4x2_t t01 = vtrnq_f32(vld1q_f32(a0 + p), vld1q_f32(a1 + p));
      const float32x4x2_t t23 = vtrnq_f32(vld1q_f32(a2 + p), vld1q_f32(a3 + p));
      float* o = ap + p * width + r;
      vst1q_f32(
          o, vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])));
      vst1q_f32(o + width, vcombine_f32(vget_low_f32(t01.val[1]),
                                        vget_low_f32(t23.val[1])));
      vst1q_f32(o + 2 * width, vcombine_f32(vget_high_f32(t01.val[0]),
                                            vget_high_f32(t23.val[0])));
      vst1q_f32(o + 3 * width, vcombine_f32(vget_high_f32(t01.val[1]),
                                            vget_high_f32(t23.val[1])));
    }
    for (; p < kc; ++p) {
      float* o = ap + p * width + r;
      o[0] = a0[p];
      o[1] = a1[p];
      o[2] = a2[p];
      o[3] = a3[p];
    }
  }
  for (; r < rows; ++r) {
    for (Dim p = 0; p < kc; ++p) ap[p * width + r] = a[r * lda + p];
  }
}

// The k loop for one block of columns. TwoRows/TwoCols drop the tiles that
// would be empty, since an all-false FMOPA still costs a slot.
template <bool TwoRows, bool TwoCols, typename B>
__attribute__((target("sme2"))) inline void accumulate(
    Dim v, Dim m, Dim cols, Dim kc, const float* ap, const B* b,
    Dim ldb) __arm_streaming __arm_inout("za") {
  const svbool_t p0 = svwhilelt_b32(std::int64_t{0}, m);
  const svbool_t p1 = svwhilelt_b32(v, m);
  const svbool_t q0 = svwhilelt_b32(std::int64_t{0}, cols);
  const svbool_t q1 = svwhilelt_b32(v, cols);
  const svcount_t all = svptrue_c32();
  const Dim width = 2 * v;
  if constexpr (std::is_same_v<B, float>) {
    const svcount_t cn = svwhilelt_c32(std::int64_t{0}, cols, 2);
    for (Dim p = 0; p < kc; ++p) {
      const svfloat32x2_t x = svld1_f32_x2(all, ap + p * width);
      const svfloat32x2_t y = svld1_f32_x2(cn, b + p * ldb);
      svmopa_za32_f32_m(0, p0, q0, svget2(x, 0), svget2(y, 0));
      if constexpr (TwoCols) {
        svmopa_za32_f32_m(1, p0, q1, svget2(x, 0), svget2(y, 1));
      }
      if constexpr (TwoRows) {
        svmopa_za32_f32_m(2, p1, q0, svget2(x, 1), svget2(y, 0));
      }
      if constexpr (TwoRows && TwoCols) {
        svmopa_za32_f32_m(3, p1, q1, svget2(x, 1), svget2(y, 1));
      }
    }
  } else {
    const svbool_t ph = svwhilelt_b16(std::int64_t{0}, cols);
    const svuint16_t zero = svdup_n_u16(0);
    for (Dim p = 0; p < kc; ++p) {
      const svfloat32x2_t x = svld1_f32_x2(all, ap + p * width);
      const svuint16_t h = svld1_u16(ph, b + p * ldb);
      const svuint16x2_t z = svzip_u16_x2(svcreate2(zero, h));
      const svfloat32_t y0 = svreinterpret_f32(svget2(z, 0));
      svmopa_za32_f32_m(0, p0, q0, svget2(x, 0), y0);
      if constexpr (TwoCols) {
        const svfloat32_t y1 = svreinterpret_f32(svget2(z, 1));
        svmopa_za32_f32_m(1, p0, q1, svget2(x, 0), y1);
      }
      if constexpr (TwoRows) {
        svmopa_za32_f32_m(2, p1, q0, svget2(x, 1), y0);
      }
      if constexpr (TwoRows && TwoCols) {
        const svfloat32_t y1 = svreinterpret_f32(svget2(z, 1));
        svmopa_za32_f32_m(3, p1, q1, svget2(x, 1), y1);
      }
    }
  }
}

// m <= 2V rows of c, all n columns, kc steps.
template <typename B>
__arm_locally_streaming __attribute__((target("sme2"))) void panel(
    const float* ap, const B* b, Dim ldb, float* c, Dim ldc, Dim m, Dim kc,
    Dim n, bool first) noexcept __arm_inout("za") {
  const Dim v = static_cast<Dim>(svcntw());
  const Dim width = 2 * v;
  for (Dim j = 0; j < n; j += width) {
    const Dim cols = n - j < width ? n - j : width;
    const svbool_t q0 = svwhilelt_b32(std::int64_t{0}, cols);
    const svbool_t q1 = svwhilelt_b32(v, cols);
    svzero_za();
    if (!first) {
      for (Dim r = 0; r < m; ++r) {
        const std::uint64_t tile = r < v ? 0 : 2;
        const std::uint32_t slice = static_cast<std::uint32_t>(r % v);
        const float* src = c + r * ldc + j;
        if (tile == 0) {
          svld1_hor_za32(0, slice, q0, src);
          if (cols > v) svld1_hor_za32(1, slice, q1, src + v);
        } else {
          svld1_hor_za32(2, slice, q0, src);
          if (cols > v) svld1_hor_za32(3, slice, q1, src + v);
        }
      }
    }
    const B* bj = b + j;
    if (m > v) {
      if (cols > v) {
        accumulate<true, true>(v, m, cols, kc, ap, bj, ldb);
      } else {
        accumulate<true, false>(v, m, cols, kc, ap, bj, ldb);
      }
    } else if (cols > v) {
      accumulate<false, true>(v, m, cols, kc, ap, bj, ldb);
    } else {
      accumulate<false, false>(v, m, cols, kc, ap, bj, ldb);
    }
    for (Dim r = 0; r < m; ++r) {
      const std::uint32_t slice = static_cast<std::uint32_t>(r % v);
      float* dst = c + r * ldc + j;
      if (r < v) {
        svst1_hor_za32(0, slice, q0, dst);
        if (cols > v) svst1_hor_za32(1, slice, q1, dst + v);
      } else {
        svst1_hor_za32(2, slice, q0, dst);
        if (cols > v) svst1_hor_za32(3, slice, q1, dst + v);
      }
    }
  }
}

// m <= V rows: the four tiles side by side as V x 4V, so that few rows still
// feed all four. ap holds V rows per step.
template <typename B>
__arm_locally_streaming __attribute__((target("sme2"))) void wide(
    const float* ap, const B* b, Dim ldb, float* c, Dim ldc, Dim m, Dim kc,
    Dim n, bool first) noexcept __arm_inout("za") {
  const Dim v = static_cast<Dim>(svcntw());
  const Dim width = 4 * v;
  const svbool_t p0 = svwhilelt_b32(std::int64_t{0}, m);
  for (Dim j = 0; j < n; j += width) {
    const Dim cols = n - j < width ? n - j : width;
    const svbool_t q0 = svwhilelt_b32(std::int64_t{0}, cols);
    const svbool_t q1 = svwhilelt_b32(v, cols);
    const svbool_t q2 = svwhilelt_b32(2 * v, cols);
    const svbool_t q3 = svwhilelt_b32(3 * v, cols);
    svzero_za();
    if (!first) {
      for (Dim r = 0; r < m; ++r) {
        const std::uint32_t slice = static_cast<std::uint32_t>(r);
        const float* src = c + r * ldc + j;
        svld1_hor_za32(0, slice, q0, src);
        if (cols > v) svld1_hor_za32(1, slice, q1, src + v);
        if (cols > 2 * v) svld1_hor_za32(2, slice, q2, src + 2 * v);
        if (cols > 3 * v) svld1_hor_za32(3, slice, q3, src + 3 * v);
      }
    }
    if constexpr (std::is_same_v<B, float>) {
      const svcount_t cn = svwhilelt_c32(std::int64_t{0}, cols, 4);
      for (Dim p = 0; p < kc; ++p) {
        const svfloat32_t x = svld1_f32(p0, ap + p * v);
        const svfloat32x4_t y = svld1_f32_x4(cn, b + p * ldb + j);
        svmopa_za32_f32_m(0, p0, q0, x, svget4(y, 0));
        svmopa_za32_f32_m(1, p0, q1, x, svget4(y, 1));
        svmopa_za32_f32_m(2, p0, q2, x, svget4(y, 2));
        svmopa_za32_f32_m(3, p0, q3, x, svget4(y, 3));
      }
    } else {
      const svcount_t ph = svwhilelt_c16(std::int64_t{0}, cols, 2);
      const svuint16_t zero = svdup_n_u16(0);
      for (Dim p = 0; p < kc; ++p) {
        const svfloat32_t x = svld1_f32(p0, ap + p * v);
        const svuint16x2_t h = svld1_u16_x2(ph, b + p * ldb + j);
        const svuint16x2_t lo = svzip_u16_x2(svcreate2(zero, svget2(h, 0)));
        const svuint16x2_t hi = svzip_u16_x2(svcreate2(zero, svget2(h, 1)));
        const svfloat32x4_t y = svcreate4(
            svreinterpret_f32(svget2(lo, 0)), svreinterpret_f32(svget2(lo, 1)),
            svreinterpret_f32(svget2(hi, 0)), svreinterpret_f32(svget2(hi, 1)));
        svmopa_za32_f32_m(0, p0, q0, x, svget4(y, 0));
        svmopa_za32_f32_m(1, p0, q1, x, svget4(y, 1));
        svmopa_za32_f32_m(2, p0, q2, x, svget4(y, 2));
        svmopa_za32_f32_m(3, p0, q3, x, svget4(y, 3));
      }
    }
    for (Dim r = 0; r < m; ++r) {
      const std::uint32_t slice = static_cast<std::uint32_t>(r);
      float* dst = c + r * ldc + j;
      svst1_hor_za32(0, slice, q0, dst);
      if (cols > v) svst1_hor_za32(1, slice, q1, dst + v);
      if (cols > 2 * v) svst1_hor_za32(2, slice, q2, dst + 2 * v);
      if (cols > 3 * v) svst1_hor_za32(3, slice, q3, dst + 3 * v);
    }
  }
}

// One row of c. ZA holds 4V array vectors; a vg1x4 group takes four of them,
// so V groups cover 4V * V columns per pass over k.
template <typename B>
__arm_locally_streaming __attribute__((target("sme2"))) void one_row(
    const float* a, const B* b, Dim ldb, float* c, Dim k, Dim n) noexcept
    __arm_inout("za") {
  const Dim v = static_cast<Dim>(svcntw());
  const Dim chunk = 4 * v;
  const Dim span = chunk * v;
  for (Dim j0 = 0; j0 < n; j0 += span) {
    const Dim cols = n - j0 < span ? n - j0 : span;
    const Dim groups = (cols + chunk - 1) / chunk;
    svzero_za();
    if constexpr (std::is_same_v<B, float>) {
      for (Dim p = 0; p < k; ++p) {
        const svfloat32_t x = svdup_n_f32(a[p]);
        const B* row = b + p * ldb + j0;
        for (Dim g = 0; g < groups; ++g) {
          const svcount_t pn = svwhilelt_c32(g * chunk, cols, 4);
          svmla_single_za32_f32_vg1x4(static_cast<std::uint32_t>(g),
                                      svld1_f32_x4(pn, row + g * chunk), x);
        }
      }
    } else {
      const svuint16_t zero = svdup_n_u16(0);
      for (Dim p = 0; p < k; ++p) {
        const svfloat32_t x = svdup_n_f32(a[p]);
        const B* row = b + p * ldb + j0;
        for (Dim g = 0; g < groups; ++g) {
          const svcount_t ph = svwhilelt_c16(g * chunk, cols, 2);
          const svuint16x2_t h = svld1_u16_x2(ph, row + g * chunk);
          const svuint16x2_t lo = svzip_u16_x2(svcreate2(zero, svget2(h, 0)));
          const svuint16x2_t hi = svzip_u16_x2(svcreate2(zero, svget2(h, 1)));
          svmla_single_za32_f32_vg1x4(
              static_cast<std::uint32_t>(g),
              svcreate4(svreinterpret_f32(svget2(lo, 0)),
                        svreinterpret_f32(svget2(lo, 1)),
                        svreinterpret_f32(svget2(hi, 0)),
                        svreinterpret_f32(svget2(hi, 1))),
              x);
        }
      }
    }
    for (Dim g = 0; g < groups; ++g) {
      const svcount_t pn = svwhilelt_c32(g * chunk, cols, 4);
      svst1_f32_x4(pn, c + j0 + g * chunk,
                   svread_za32_f32_vg1x4(static_cast<std::uint32_t>(g)));
    }
  }
}

// True when the caller's ZA is off: TPIDR2_EL0 is non-zero exactly while a
// caller's lazy save is pending.
__attribute__((target("sme"))) bool za_is_free() noexcept {
  std::uint64_t tpidr2 = 0;
  __asm__ volatile("mrs %0, TPIDR2_EL0" : "=r"(tpidr2));
  return tpidr2 == 0;
}

__attribute__((target("sme"))) void za_on() noexcept {
  __asm__ volatile("smstart za" ::: "memory");
}

__attribute__((target("sme"))) void za_off() noexcept {
  __asm__ volatile("smstop za" ::: "memory");
}

// The ZA-sharing kernels, seen as ordinary functions: valid only between
// za_on() and za_off().
template <typename B>
using PanelFn = void (*)(const float*, const B*, Dim, float*, Dim, Dim, Dim,
                         Dim, bool) noexcept;
template <typename B>
using RowFn = void (*)(const float*, const B*, Dim, float*, Dim, Dim) noexcept;

template <typename B>
void neon_instead(const float* a, Dim lda, const B* b, Dim ldb, float* c,
                  Dim ldc, Dim m, Dim k, Dim n) noexcept {
  KernelList neon;
  add_neon_kernels(neon);
  if constexpr (std::is_same_v<B, float>) {
    neon.items[0].run(a, lda, b, ldb, c, ldc, m, k, n);
  } else {
    neon.items[0].run_bf16(a, lda, b, ldb, c, ldc, m, k, n);
  }
}

template <typename B>
void kernel(const float* a, Dim lda, const B* b, Dim ldb, float* c, Dim ldc,
            Dim m, Dim k, Dim n) noexcept {
  if (!za_is_free()) {
    neon_instead(a, lda, b, ldb, c, ldc, m, k, n);
    return;
  }
  const RowFn<B> row = reinterpret_cast<RowFn<B>>(&one_row<B>);
  const PanelFn<B> block = reinterpret_cast<PanelFn<B>>(&panel<B>);
  const PanelFn<B> short_block = reinterpret_cast<PanelFn<B>>(&wide<B>);
  const Dim width = 2 * streaming_vl_floats();
  if (m == 1 || (m <= kRowsPath && n <= width * width)) {
    za_on();
    for (Dim i = 0; i < m; ++i) {
      row(a + i * lda, b, ldb, c + i * ldc, k, n);
    }
    za_off();
    return;
  }
  const Dim k_block = kPanelFloats / width;
  alignas(64) float ap[kPanelFloats];
  za_on();
  for (Dim k0 = 0; k0 < k; k0 += k_block) {
    const Dim kc = k - k0 < k_block ? k - k0 : k_block;
    for (Dim i = 0; i < m; i += width) {
      const Dim rows = m - i < width ? m - i : width;
      const bool narrow = rows <= width / 2 && n > width;
      transpose_panel(a + i * lda + k0, lda, rows, kc,
                      narrow ? width / 2 : width, ap);
      (narrow ? short_block : block)(ap, b + k0 * ldb, ldb, c + i * ldc, ldc,
                                     rows, kc, n, k0 == 0);
    }
  }
  za_off();
}

}  // namespace

void add_sme2_kernels(KernelList& list) noexcept {
  if (!has_sme2()) return;
  const Dim width = 2 * streaming_vl_floats();
  list.add({"sme2", ops::MatmulRounding::Fused, true, &kernel<float>,
            kPanelFloats / width, width, width, kRowsPath, 0, true, kSplitMinB,
            &kernel<std::uint16_t>});
}

}  // namespace forge::cpu

#else

namespace forge::cpu {
void add_sme2_kernels(KernelList&) noexcept {}
}  // namespace forge::cpu

#endif
