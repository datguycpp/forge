// Portable Q8 and Q4 matmul kernels (ADR 0018). Built with -ffp-contract=off.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <forge/quant.hpp>

#include "quant_kernels.hpp"

namespace forge::cpu {
namespace {

inline float read_scale(const std::byte* blk, Dim o) noexcept {
  std::uint16_t bits = 0;
  std::memcpy(&bits, blk + static_cast<std::size_t>(o) * 2, sizeof bits);
  return quant::bf16_to_f32(bits);
}

inline std::int8_t unpack_q4_lo(std::uint8_t b) noexcept {
  return static_cast<std::int8_t>(static_cast<std::uint8_t>(b << 4)) >> 4;
}

inline std::int8_t unpack_q4_hi(std::uint8_t b) noexcept {
  return static_cast<std::int8_t>(b) >> 4;
}

template <bool IsQ4>
inline std::int32_t dot4(const std::int8_t* x, const std::byte* grp,
                         Dim o) noexcept {
  if constexpr (IsQ4) {
    const auto* q = reinterpret_cast<const std::uint8_t*>(grp + o * 2);
    return static_cast<std::int32_t>(x[0]) * unpack_q4_lo(q[0]) +
           static_cast<std::int32_t>(x[1]) * unpack_q4_hi(q[0]) +
           static_cast<std::int32_t>(x[2]) * unpack_q4_lo(q[1]) +
           static_cast<std::int32_t>(x[3]) * unpack_q4_hi(q[1]);
  } else {
    const auto* q = reinterpret_cast<const std::int8_t*>(grp + o * 4);
    return static_cast<std::int32_t>(x[0]) * q[0] +
           static_cast<std::int32_t>(x[1]) * q[1] +
           static_cast<std::int32_t>(x[2]) * q[2] +
           static_cast<std::int32_t>(x[3]) * q[3];
  }
}

template <bool IsQ4>
void row_kernel(const std::int8_t* x, const float* sx, const std::byte* w,
                Dim blocks, Dim panels, float* c) noexcept {
  constexpr DType kDType = IsQ4 ? DType::Q4 : DType::Q8;
  constexpr std::size_t kBlockBytes = quant::block_bytes(kDType);
  constexpr std::size_t kGroupBytes = quant::group_bytes(kDType);
  for (Dim p = 0; p < panels; ++p) {
    float acc[quant::kPanelOut] = {};
    const std::byte* wp = w + static_cast<std::size_t>(p) *
                                  static_cast<std::size_t>(blocks) *
                                  kBlockBytes;
    for (Dim b = 0; b < blocks; ++b) {
      const std::byte* blk = wp + static_cast<std::size_t>(b) * kBlockBytes;
      const float sb = sx[b];
      const std::int8_t* xb = x + b * quant::kBlockIn;
      for (Dim o = 0; o < quant::kPanelOut; ++o) {
        std::int32_t sum = 0;
        for (Dim g = 0; g < quant::kGroups; ++g) {
          sum += dot4<IsQ4>(xb + g * quant::kGroupIn,
                            blk + quant::kScaleBytes + g * kGroupBytes, o);
        }
        acc[o] =
            std::fma(static_cast<float>(sum) * sb, read_scale(blk, o), acc[o]);
      }
    }
    std::memcpy(c + p * quant::kPanelOut, acc,
                quant::kPanelOut * sizeof(float));
  }
}

template <bool IsQ4>
void tile_kernel(const std::int8_t* x, const float* sx, const std::byte* w,
                 Dim blocks, Dim panels, float* c, Dim ldc, Dim rows) noexcept {
  constexpr DType kDType = IsQ4 ? DType::Q4 : DType::Q8;
  constexpr std::size_t kBlockBytes = quant::block_bytes(kDType);
  constexpr std::size_t kGroupBytes = quant::group_bytes(kDType);
  for (Dim p = 0; p < panels; ++p) {
    float acc[kQuantTileRows][quant::kPanelOut] = {};
    const std::byte* wp = w + static_cast<std::size_t>(p) *
                                  static_cast<std::size_t>(blocks) *
                                  kBlockBytes;
    for (Dim b = 0; b < blocks; ++b) {
      const std::byte* blk = wp + static_cast<std::size_t>(b) * kBlockBytes;
      const float* sb = sx + b * kQuantTileRows;
      float sw[quant::kPanelOut];
      for (Dim o = 0; o < quant::kPanelOut; ++o) sw[o] = read_scale(blk, o);
      for (Dim r = 0; r < rows; ++r) {
        const float sr = sb[r];
        for (Dim o = 0; o < quant::kPanelOut; ++o) {
          std::int32_t sum = 0;
          for (Dim g = 0; g < quant::kGroups; ++g) {
            const std::int8_t* xg =
                x + ((b * quant::kGroups + g) * kQuantTileRows + r) *
                        quant::kGroupIn;
            sum +=
                dot4<IsQ4>(xg, blk + quant::kScaleBytes + g * kGroupBytes, o);
          }
          acc[r][o] = std::fma(static_cast<float>(sum) * sr, sw[o], acc[r][o]);
        }
      }
    }
    for (Dim r = 0; r < rows; ++r) {
      std::memcpy(
          c + static_cast<std::size_t>(r) * static_cast<std::size_t>(ldc) +
              p * quant::kPanelOut,
          acc[r], quant::kPanelOut * sizeof(float));
    }
  }
}

}  // namespace

void add_portable_quant_kernels(QuantKernelList& list) noexcept {
  list.add({"portable", &row_kernel<false>, &row_kernel<true>,
            &tile_kernel<false>, &tile_kernel<true>, false});
}

}  // namespace forge::cpu
