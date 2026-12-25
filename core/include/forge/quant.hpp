#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <forge/dtype.hpp>
#include <forge/shape.hpp>
#include <span>

// The block formats Q8 and Q4 of a weight matrix W [in, out] (ADR 0018).
//
// Outputs are taken in panels of 64, inputs in blocks of 32. One block holds
// the 32 x 64 weights of a panel and has one scale per output:
//
//   scales   64 x BF16                                       128 bytes
//   codes    8 groups x 64 outputs x 4 inputs, in this order
//            Q8: one int8 per code, -127 .. 127             2048 bytes
//            Q4: two codes per byte, the earlier one in the
//                low half, two's complement -8 .. 7         1024 bytes
//
// The code of W[i, o] is in panel o / 64, block i / 32, group (i % 32) / 4 at
// position (o % 64) * 4 + i % 4 of the group. Blocks of a panel follow each
// other, then comes the next panel. Every block starts on a multiple of 64
// bytes. Padding, where in or out is no multiple of 32 or 64, has code 0 and
// scale 0.
//
// The value of a code q with scale s is q * s, which is exact in F32: at most 8
// significant bits times 8, and weights beyond 2^127 are refused.
//
// Scales, for the weights w of one output in one block and m the one of largest
// magnitude (the first such, by input index):
//   Q8  s = up(|m| / 127)     q = rint(w / s)
//   Q4  s = up(m / -8)        q = min(rint(w / s), 7)
// Both quotients are F32 divisions, rint rounds ties to even, and up() is the
// BF16 value nearest to its argument that is not smaller in magnitude. When
// |m| < 2^-100 the scale and the codes are 0. A scale is therefore 0 or a
// normal BF16 number.
//
// Error: |w - q s| <= |s| / 2 (1 + 2^-16), except for a Q4 weight cut to 7,
// where it is <= |s|. With |m| < 2^-100 it is |w|.

namespace forge::quant {

inline constexpr Dim kBlockIn = 32;
inline constexpr Dim kPanelOut = 64;
inline constexpr Dim kGroupIn = 4;
inline constexpr Dim kGroups = kBlockIn / kGroupIn;
inline constexpr std::size_t kScaleBytes = 2 * kPanelOut;
inline constexpr float kTiny = 0x1p-100f;

// Bytes of one group's codes, and of one block. dtype is Q8 or Q4.
constexpr std::size_t group_bytes(DType dtype) {
  const auto codes = static_cast<std::size_t>(kPanelOut * kGroupIn);
  return dtype == DType::Q8 ? codes : codes / 2;
}
constexpr std::size_t block_bytes(DType dtype) {
  return kScaleBytes + static_cast<std::size_t>(kGroups) * group_bytes(dtype);
}
constexpr Dim blocks_of(Dim in) {
  return in / kBlockIn + (in % kBlockIn != 0 ? 1 : 0);
}
constexpr Dim panels_of(Dim out) {
  return out / kPanelOut + (out % kPanelOut != 0 ? 1 : 0);
}

// Bytes of a matrix [in, out] of any weight dtype. Throws std::invalid_argument
// on a negative size and std::overflow_error when the size does not fit.
std::size_t matrix_bytes(DType dtype, Dim in, Dim out);

// Quantizes outputs [out_begin, out_end) of a matrix [in, out] into `dst`, the
// start of the whole matrix. `rows` holds those outputs only, one after the
// other: `in` weights each, the layout of a PyTorch Linear weight. out_begin is
// a multiple of 64, out_end one too or equal to `out`; ranges that do not
// overlap may run on different threads. Writes every byte of its panels, the
// padding included, and allocates nothing. Throws std::invalid_argument on bad
// arguments, before writing, and on a NaN, an infinity or a magnitude above
// 2^127 in `rows`, after which its panels are unspecified.
void quantize_outputs(DType dtype, std::span<const float> rows, Dim in, Dim out,
                      Dim out_begin, Dim out_end, std::byte* dst);

// The F32 values of a BF16, Q8 or Q4 matrix, or of an F32 one.
// value[i] = W[i, column] for i < in.
void read_column(DType dtype, const void* data, Dim in, Dim out, Dim column,
                 float* value) noexcept;
// values[i * out + o] = W[i, o]; values.size() == in * out, else
// std::invalid_argument.
void dequantize(DType dtype, const void* data, Dim in, Dim out,
                std::span<float> values);

// Every BF16 value is an F32 value.
constexpr float bf16_to_f32(std::uint16_t bits) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}
// Nearest, ties to even. A finite value beyond the largest BF16 one gives an
// infinity; a NaN stays a NaN.
constexpr std::uint16_t f32_to_bf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<std::uint16_t>((bits >> 16) | 0x40u);
  }
  // Below the largest exponent this cannot carry into the sign.
  return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >>
                                    16);
}

}  // namespace forge::quant
