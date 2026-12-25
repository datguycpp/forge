// SME2 Q8 and Q4 matmul kernels (arm64, ADR 0018). Built with
// -ffp-contract=off. Requires a streaming vector length of 64 bytes (panels of
// 64 outputs are 4 vectors).
//
// ZA is switched on and off by hand, mirroring matmul_sme2.cpp, so the static
// archive does not depend on __arm_tpidr2_save from compiler-rt. If TPIDR2_EL0
// is non-zero (lazy save pending), the NEON kernel runs instead.

#include "quant_kernels.hpp"

#if defined(__aarch64__) && defined(FORGE_HAVE_SME2)
#include <arm_sme.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif

#include <cstddef>
#include <cstdint>
#include <forge/quant.hpp>

namespace forge::cpu {
namespace {

// ZT0 lookup table for Q4: 16 x 32-bit entries, low byte holds sign-extended
// 4-bit two's complement value for index i.
alignas(64) constexpr std::uint32_t kLut4[16] = {
    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
    0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0xFF,
};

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

__attribute__((target("sme2"))) Dim streaming_vl_bytes() noexcept {
  return static_cast<Dim>(svcntsb());
}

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

template <bool IsQ4>
__arm_locally_streaming __attribute__((target("sme2"))) void row_impl(
    const std::int8_t* x, const float* sx, const std::byte* w, Dim blocks,
    Dim panels, float* c) noexcept __arm_inout("za") __arm_out("zt0") {
  constexpr DType kDType = IsQ4 ? DType::Q4 : DType::Q8;
  constexpr std::size_t kBlockBytes = quant::block_bytes(kDType);
  constexpr std::size_t kGroupBytes = quant::group_bytes(kDType);
  if constexpr (IsQ4) svldr_zt(0, kLut4);
  const svbool_t all = svptrue_b8();
  const svbool_t ph = svptrue_b16();
  const svbool_t ps = svptrue_b32();
  const svcount_t pb = svptrue_c8();
  const svcount_t pn = svptrue_c32();
  const svuint16_t z16 = svdup_n_u16(0);

  for (Dim p = 0; p < panels; ++p) {
    svfloat32_t acc0 = svdup_n_f32(0.0f);
    svfloat32_t acc1 = svdup_n_f32(0.0f);
    svfloat32_t acc2 = svdup_n_f32(0.0f);
    svfloat32_t acc3 = svdup_n_f32(0.0f);
    const std::byte* wp = w + static_cast<std::size_t>(p) *
                                  static_cast<std::size_t>(blocks) *
                                  kBlockBytes;
    for (Dim b = 0; b < blocks; ++b) {
      const std::byte* blk = wp + static_cast<std::size_t>(b) * kBlockBytes;
      const auto* sc = reinterpret_cast<const std::uint16_t*>(blk);
      const std::byte* q = blk + quant::kScaleBytes;
      const svint8_t x0 = svld1rq_s8(all, x + b * quant::kBlockIn);
      const svint8_t x1 = svld1rq_s8(all, x + b * quant::kBlockIn + 16);
      svzero_za();
      for (int g = 0; g < quant::kGroups; ++g) {
        svint8x4_t wv;
        if constexpr (IsQ4) {
          const auto* qu = reinterpret_cast<const std::uint8_t*>(
              q + static_cast<std::size_t>(g) * kGroupBytes);
          const svint8x2_t lo = svluti4_lane_zt_s8_x2(0, svld1_u8(all, qu), 0);
          const svint8x2_t hi =
              svluti4_lane_zt_s8_x2(0, svld1_u8(all, qu + 64), 0);
          wv = svcreate4(svget2(lo, 0), svget2(lo, 1), svget2(hi, 0),
                         svget2(hi, 1));
        } else {
          wv = svld1_s8_x4(pb,
                           reinterpret_cast<const std::int8_t*>(
                               q + static_cast<std::size_t>(g) * kGroupBytes));
        }
        const svint8_t xr = g < 4 ? x0 : x1;
        switch (g & 3) {
          case 0:
            svdot_lane_za32_s8_vg1x4(0, wv, xr, 0);
            break;
          case 1:
            svdot_lane_za32_s8_vg1x4(0, wv, xr, 1);
            break;
          case 2:
            svdot_lane_za32_s8_vg1x4(0, wv, xr, 2);
            break;
          case 3:
            svdot_lane_za32_s8_vg1x4(0, wv, xr, 3);
            break;
        }
      }
      const svfloat32x4_t fsum = svcvt_f32_s32_x4(svread_za32_s32_vg1x4(0));
      const svfloat32_t vsx = svdup_n_f32(sx[b]);
      const svuint16_t h0 = svld1_u16(ph, sc);
      const svuint16_t h1 = svld1_u16(ph, sc + 32);
      const svfloat32_t sw0 = svreinterpret_f32(svzip1(z16, h0));
      const svfloat32_t sw1 = svreinterpret_f32(svzip2(z16, h0));
      const svfloat32_t sw2 = svreinterpret_f32(svzip1(z16, h1));
      const svfloat32_t sw3 = svreinterpret_f32(svzip2(z16, h1));
      acc0 = svmla_f32_x(ps, acc0, svmul_f32_x(ps, svget4(fsum, 0), vsx), sw0);
      acc1 = svmla_f32_x(ps, acc1, svmul_f32_x(ps, svget4(fsum, 1), vsx), sw1);
      acc2 = svmla_f32_x(ps, acc2, svmul_f32_x(ps, svget4(fsum, 2), vsx), sw2);
      acc3 = svmla_f32_x(ps, acc3, svmul_f32_x(ps, svget4(fsum, 3), vsx), sw3);
    }
    svst1_f32_x4(pn, c + p * quant::kPanelOut,
                 svcreate4(acc0, acc1, acc2, acc3));
  }
}

// 16 rows x 32 columns per pass (two passes per panel of 64 outputs):
// ZA0/ZA1 hold the block's integer SMOPA sums; ZA2/ZA3 hold the F32
// accumulators across blocks (arrays 4n+2, 4n+3) so nothing is spilled.
template <bool IsQ4>
__arm_locally_streaming __attribute__((target("sme2"))) void tile_impl(
    const std::int8_t* x, const float* sx, const std::byte* w, Dim blocks,
    Dim panels, float* c, Dim ldc, Dim rows) noexcept
    __arm_inout("za") __arm_out("zt0") {
  constexpr DType kDType = IsQ4 ? DType::Q4 : DType::Q8;
  constexpr std::size_t kBlockBytes = quant::block_bytes(kDType);
  constexpr std::size_t kGroupBytes = quant::group_bytes(kDType);
  if constexpr (IsQ4) svldr_zt(0, kLut4);
  const svbool_t all = svptrue_b8();
  const svbool_t ph = svptrue_b16();
  const svbool_t ps = svptrue_b32();
  const svcount_t pb = svptrue_c8();
  const svcount_t pn = svptrue_c32();
  const svuint16_t z16 = svdup_n_u16(0);
  const svbool_t pr =
      svwhilelt_b8(std::int64_t{0}, static_cast<std::int64_t>(rows) * 4);

  for (Dim p = 0; p < panels; ++p) {
    const std::byte* wp = w + static_cast<std::size_t>(p) *
                                  static_cast<std::size_t>(blocks) *
                                  kBlockBytes;
    float* out = c + p * quant::kPanelOut;
    for (int half = 0; half < 2; ++half) {
      svzero_za();
      const std::byte* wb = wp;
      for (Dim b = 0; b < blocks; ++b) {
        const auto* sc = reinterpret_cast<const std::uint16_t*>(wb) + 32 * half;
        const std::byte* q = wb + quant::kScaleBytes;
        svzero_mask_za(0x33);  // clear ZA0 and ZA1 integer tiles only
        if constexpr (IsQ4) {
          for (int g = 0; g < quant::kGroups; ++g) {
            const svint8_t xv =
                svld1_s8(all, x + (b * quant::kGroups + g) * 64);
            const auto* qu = reinterpret_cast<const std::uint8_t*>(
                q + static_cast<std::size_t>(g) * kGroupBytes + 64 * half);
            const svint8x2_t v = svluti4_lane_zt_s8_x2(0, svld1_u8(all, qu), 0);
            svmopa_za32_s8_m(0, pr, all, xv, svget2(v, 0));
            svmopa_za32_s8_m(1, pr, all, xv, svget2(v, 1));
          }
        } else {
          for (int g = 0; g < quant::kGroups; g += 2) {
            const svint8x2_t xv =
                svld1_s8_x2(pb, x + (b * quant::kGroups + g) * 64);
            const auto* qi = reinterpret_cast<const std::int8_t*>(
                q + static_cast<std::size_t>(g) * kGroupBytes + 128 * half);
            const svint8x2_t v = svld1_s8_x2(pb, qi);
            const svint8x2_t u = svld1_s8_x2(pb, qi + kGroupBytes);
            svmopa_za32_s8_m(0, pr, all, svget2(xv, 0), svget2(v, 0));
            svmopa_za32_s8_m(1, pr, all, svget2(xv, 0), svget2(v, 1));
            svmopa_za32_s8_m(0, pr, all, svget2(xv, 1), svget2(u, 0));
            svmopa_za32_s8_m(1, pr, all, svget2(xv, 1), svget2(u, 1));
          }
        }
        const svuint16_t h0 = svld1_u16(ph, sc);
        const svfloat32x2_t sw = svcreate2(svreinterpret_f32(svzip1(z16, h0)),
                                           svreinterpret_f32(svzip2(z16, h0)));
        const float* sb = sx + b * kQuantTileRows;
        Dim r = 0;
        for (; r + 1 < rows; r += 2) {
          const std::uint32_t slice = static_cast<std::uint32_t>(4 * r);
          const svint32x2_t i0 =
              svreinterpret_s32(svread_hor_za8_s8_vg2(0, slice));
          const svint32x2_t i1 =
              svreinterpret_s32(svread_hor_za8_s8_vg2(0, slice + 4));
          const svfloat32x4_t f = svcvt_f32_s32_x4(svcreate4(
              svget2(i0, 0), svget2(i0, 1), svget2(i1, 0), svget2(i1, 1)));
          const svfloat32_t sa = svdup_n_f32(sb[r]);
          const svfloat32_t sc1 = svdup_n_f32(sb[r + 1]);
          const svfloat32x2_t g0 = svcreate2(svmul_x(ps, svget4(f, 0), sa),
                                             svmul_x(ps, svget4(f, 1), sa));
          const svfloat32x2_t g1 = svcreate2(svmul_x(ps, svget4(f, 2), sc1),
                                             svmul_x(ps, svget4(f, 3), sc1));
          const std::uint32_t base = static_cast<std::uint32_t>((r >> 1) * 4);
          svmla_za32_f32_vg1x2(base + 2, g0, sw);
          svmla_za32_f32_vg1x2(base + 3, g1, sw);
        }
        if (r < rows) {
          const std::uint32_t slice = static_cast<std::uint32_t>(4 * r);
          const svint32x2_t i0 =
              svreinterpret_s32(svread_hor_za8_s8_vg2(0, slice));
          const svfloat32_t sa = svdup_n_f32(sb[r]);
          const svfloat32x2_t g0 =
              svcreate2(svmul_x(ps, svcvt_f32_s32_x(ps, svget2(i0, 0)), sa),
                        svmul_x(ps, svcvt_f32_s32_x(ps, svget2(i0, 1)), sa));
          svmla_za32_f32_vg1x2(static_cast<std::uint32_t>((r >> 1) * 4 + 2), g0,
                               sw);
        }
        wb += kBlockBytes;
      }
      for (Dim r = 0; r < rows; ++r) {
        svst1_f32_x2(
            pn,
            out + static_cast<std::size_t>(r) * static_cast<std::size_t>(ldc) +
                32 * half,
            svread_za32_f32_vg1x2(
                static_cast<std::uint32_t>((r >> 1) * 4 + 2 + (r & 1))));
      }
    }
  }
}

template <bool IsQ4>
void row_entry(const std::int8_t* x, const float* sx, const std::byte* w,
               Dim blocks, Dim panels, float* c) noexcept {
  if (!za_is_free()) {
    QuantKernelList neon;
    add_neon_quant_kernels(neon);
    (IsQ4 ? neon.items[0].row_q4 : neon.items[0].row_q8)(x, sx, w, blocks,
                                                         panels, c);
    return;
  }
  const auto fn = reinterpret_cast<QuantRowFn>(&row_impl<IsQ4>);
  za_on();
  fn(x, sx, w, blocks, panels, c);
  za_off();
}

template <bool IsQ4>
void tile_entry(const std::int8_t* x, const float* sx, const std::byte* w,
                Dim blocks, Dim panels, float* c, Dim ldc, Dim rows) noexcept {
  if (!za_is_free()) {
    QuantKernelList neon;
    add_neon_quant_kernels(neon);
    (IsQ4 ? neon.items[0].tile_q4 : neon.items[0].tile_q8)(
        x, sx, w, blocks, panels, c, ldc, rows);
    return;
  }
  const auto fn = reinterpret_cast<QuantTileFn>(&tile_impl<IsQ4>);
  za_on();
  fn(x, sx, w, blocks, panels, c, ldc, rows);
  za_off();
}

}  // namespace

void add_sme2_quant_kernels(QuantKernelList& list) noexcept {
  if (!has_sme2() || streaming_vl_bytes() != quant::kPanelOut) return;
  list.add({"sme2", &row_entry<false>, &row_entry<true>, &tile_entry<false>,
            &tile_entry<true>, true});
}

}  // namespace forge::cpu

#else

namespace forge::cpu {
void add_sme2_quant_kernels(QuantKernelList&) noexcept {}
}  // namespace forge::cpu

#endif
