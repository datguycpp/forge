// The block formats of forge/quant.hpp (ADR 0018). Built with
// -ffp-contract=off: the header names every rounding.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <forge/quant.hpp>
#include <limits>
#include <stdexcept>

namespace forge::quant {
namespace {

// 2^127. Up to it, 127 and 8 times a scale that was rounded up stay finite.
constexpr std::uint32_t kLargestBits = 0x7F000000u;
constexpr std::uint32_t kAbsMask = 0x7FFFFFFFu;
// 1.5 * 2^23: adding it aligns |v| <= 128 to integer bits in default rounding.
constexpr float kRintMagic = 12582912.0f;
constexpr std::uint32_t kRintMagicBits = 0x4B400000u;

// Rounds a normal non-zero finite F32 away from zero to BF16. Valid here
// because |m| >= kTiny and |m| / 8 <= FLT_MAX / 8 (cannot carry into sign).
constexpr std::uint16_t f32_to_bf16_up(float value) noexcept {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0xFFFFu) >> 16);
}

inline int rint_small(float v) noexcept {
  const float shifted = v + kRintMagic;
  return static_cast<int>(static_cast<std::int32_t>(
      std::bit_cast<std::uint32_t>(shifted) - kRintMagicBits));
}

inline std::int8_t unpack_q4_lo(std::uint8_t b) noexcept {
  return static_cast<std::int8_t>(static_cast<std::uint8_t>(b << 4)) >> 4;
}

inline std::int8_t unpack_q4_hi(std::uint8_t b) noexcept {
  return static_cast<std::int8_t>(b) >> 4;
}

void write_u16(std::byte* p, std::uint16_t v) noexcept {
  std::memcpy(p, &v, sizeof v);
}

std::uint16_t read_u16(const std::byte* p) noexcept {
  std::uint16_t v = 0;
  std::memcpy(&v, p, sizeof v);
  return v;
}

void zero_output_in_block(std::byte* blk, DType dtype, Dim o_local) noexcept {
  write_u16(blk + static_cast<std::size_t>(o_local) * 2, 0);
  const std::size_t gb = group_bytes(dtype);
  const std::size_t per_out = dtype == DType::Q8 ? 4 : 2;
  const std::size_t o_off = static_cast<std::size_t>(o_local) * per_out;
  for (Dim g = 0; g < kGroups; ++g) {
    std::memset(blk + kScaleBytes + static_cast<std::size_t>(g) * gb + o_off, 0,
                per_out);
  }
}

void quantize_block_q8(const float (&w)[kBlockIn], float max_val,
                       std::byte* blk, Dim o_local) noexcept {
  const std::uint16_t s_bf16 = f32_to_bf16_up(max_val / 127.0f);
  const float s = bf16_to_f32(s_bf16);
  write_u16(blk + static_cast<std::size_t>(o_local) * 2, s_bf16);
  std::int8_t q[kBlockIn];
  for (Dim i = 0; i < kBlockIn; ++i) {
    q[i] = static_cast<std::int8_t>(rint_small(w[i] / s));
  }
  const std::size_t gb = group_bytes(DType::Q8);
  const std::size_t o_off = static_cast<std::size_t>(o_local) * 4;
  for (Dim g = 0; g < kGroups; ++g) {
    std::memcpy(blk + kScaleBytes + static_cast<std::size_t>(g) * gb + o_off,
                q + g * kGroupIn, 4);
  }
}

void quantize_block_q4(const float (&w)[kBlockIn], float m, std::byte* blk,
                       Dim o_local) noexcept {
  const std::uint16_t s_bf16 = f32_to_bf16_up(m / -8.0f);
  const float s = bf16_to_f32(s_bf16);
  write_u16(blk + static_cast<std::size_t>(o_local) * 2, s_bf16);
  std::uint8_t packed[kBlockIn / 2];
  for (Dim i = 0; i < kBlockIn; i += 2) {
    int q0 = rint_small(w[i] / s);
    int q1 = rint_small(w[i + 1] / s);
    if (q0 > 7) q0 = 7;
    if (q1 > 7) q1 = 7;
    packed[i / 2] =
        static_cast<std::uint8_t>((static_cast<unsigned>(q0) & 0x0Fu) |
                                  ((static_cast<unsigned>(q1) & 0x0Fu) << 4));
  }
  const std::size_t gb = group_bytes(DType::Q4);
  const std::size_t o_off = static_cast<std::size_t>(o_local) * 2;
  for (Dim g = 0; g < kGroups; ++g) {
    std::memcpy(blk + kScaleBytes + static_cast<std::size_t>(g) * gb + o_off,
                packed + g * 2, 2);
  }
}

}  // namespace

std::size_t matrix_bytes(DType dtype, Dim in, Dim out) {
  if (in < 0 || out < 0) {
    throw std::invalid_argument("quant: negative matrix size");
  }
  std::size_t rows = static_cast<std::size_t>(in);
  std::size_t cols = static_cast<std::size_t>(out);
  std::size_t unit = 0;
  if (is_block_dtype(dtype)) {
    rows = static_cast<std::size_t>(blocks_of(in));
    cols = static_cast<std::size_t>(panels_of(out));
    unit = block_bytes(dtype);
  } else {
    unit = dtype_size(dtype);
  }
  if (rows == 0 || cols == 0) return 0;
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  if (rows > kMax / cols || rows * cols > kMax / unit) {
    throw std::overflow_error("quant: matrix size overflows size_t");
  }
  return rows * cols * unit;
}

void quantize_outputs(DType dtype, std::span<const float> rows, Dim in, Dim out,
                      Dim out_begin, Dim out_end, std::byte* dst) {
  if (!is_block_dtype(dtype)) {
    throw std::invalid_argument("quantize_outputs: dtype must be Q8 or Q4");
  }
  if (in < 0 || out < 0 || out_begin < 0 || out_end < out_begin ||
      out_end > out) {
    throw std::invalid_argument("quantize_outputs: invalid range or size");
  }
  if (out_begin % kPanelOut != 0 ||
      (out_end != out && out_end % kPanelOut != 0)) {
    throw std::invalid_argument(
        "quantize_outputs: range must align to panel size");
  }
  const std::size_t n_rows = static_cast<std::size_t>(out_end - out_begin);
  const std::size_t in_sz = static_cast<std::size_t>(in);
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  if (in_sz != 0 && n_rows > kMax / in_sz) {
    throw std::invalid_argument("quantize_outputs: rows size overflows");
  }
  if (rows.size() != n_rows * in_sz) {
    throw std::invalid_argument("quantize_outputs: rows span size mismatch");
  }
  if (in == 0 || out_begin == out_end) return;
  if (dst == nullptr) {
    throw std::invalid_argument("quantize_outputs: null dst");
  }

  const Dim blocks = blocks_of(in);
  const std::size_t bbytes = block_bytes(dtype);
  const std::size_t panel_bytes = static_cast<std::size_t>(blocks) * bbytes;
  const std::uint32_t tiny_bits = std::bit_cast<std::uint32_t>(kTiny);
  const Dim p_begin = out_begin / kPanelOut;
  const Dim p_end = panels_of(out_end);

  for (Dim p = p_begin; p < p_end; ++p) {
    const Dim p_out = p * kPanelOut;
    const Dim panel_cols = std::min<Dim>(kPanelOut, out_end - p_out);
    std::byte* panel_dst = dst + static_cast<std::size_t>(p) * panel_bytes;
    for (Dim o_local = 0; o_local < panel_cols; ++o_local) {
      const float* row =
          rows.data() +
          static_cast<std::size_t>(p_out + o_local - out_begin) * in_sz;
      for (Dim b = 0; b < blocks; ++b) {
        const Dim i0 = b * kBlockIn;
        const Dim rem = std::min<Dim>(kBlockIn, in - i0);
        float w[kBlockIn];
        for (Dim i = 0; i < rem; ++i) w[i] = row[i0 + i];
        for (Dim i = rem; i < kBlockIn; ++i) w[i] = 0.0f;

        std::uint32_t max_abs = 0;
        float m = 0.0f;
        for (Dim i = 0; i < kBlockIn; ++i) {
          const std::uint32_t mag =
              std::bit_cast<std::uint32_t>(w[i]) & kAbsMask;
          if (mag > kLargestBits) {
            throw std::invalid_argument(
                "quantize_outputs: a weight is not finite or above 2^127");
          }
          if (mag > max_abs) {
            max_abs = mag;
            m = w[i];
          }
        }
        std::byte* blk = panel_dst + static_cast<std::size_t>(b) * bbytes;
        if (max_abs < tiny_bits) {
          zero_output_in_block(blk, dtype, o_local);
        } else if (dtype == DType::Q8) {
          quantize_block_q8(w, std::bit_cast<float>(max_abs), blk, o_local);
        } else {
          quantize_block_q4(w, m, blk, o_local);
        }
      }
    }
    for (Dim o_local = panel_cols; o_local < kPanelOut; ++o_local) {
      for (Dim b = 0; b < blocks; ++b) {
        zero_output_in_block(panel_dst + static_cast<std::size_t>(b) * bbytes,
                             dtype, o_local);
      }
    }
  }
}

void read_column(DType dtype, const void* data, Dim in, Dim out, Dim column,
                 float* value) noexcept {
  if (in <= 0) return;
  const std::size_t stride = static_cast<std::size_t>(out);
  const std::size_t col = static_cast<std::size_t>(column);
  if (dtype == DType::F32) {
    const auto* src = static_cast<const float*>(data);
    for (Dim i = 0; i < in; ++i) {
      value[i] = src[static_cast<std::size_t>(i) * stride + col];
    }
    return;
  }
  if (dtype == DType::BF16) {
    const auto* src = static_cast<const std::uint16_t*>(data);
    for (Dim i = 0; i < in; ++i) {
      value[i] = bf16_to_f32(src[static_cast<std::size_t>(i) * stride + col]);
    }
    return;
  }
  const Dim blocks = blocks_of(in);
  const std::size_t bbytes = block_bytes(dtype);
  const std::size_t gb = group_bytes(dtype);
  const Dim p = column / kPanelOut;
  const Dim o_local = column % kPanelOut;
  const auto* base =
      static_cast<const std::byte*>(data) +
      static_cast<std::size_t>(p) * static_cast<std::size_t>(blocks) * bbytes;
  for (Dim b = 0; b < blocks; ++b) {
    const std::byte* blk = base + static_cast<std::size_t>(b) * bbytes;
    const float s =
        bf16_to_f32(read_u16(blk + static_cast<std::size_t>(o_local) * 2));
    const Dim i0 = b * kBlockIn;
    const Dim rem = std::min<Dim>(kBlockIn, in - i0);
    for (Dim g = 0; g < kGroups; ++g) {
      const Dim gi = g * kGroupIn;
      if (gi >= rem) break;
      const Dim gk = std::min<Dim>(kGroupIn, rem - gi);
      const std::byte* grp =
          blk + kScaleBytes + static_cast<std::size_t>(g) * gb;
      if (dtype == DType::Q8) {
        const auto* q = reinterpret_cast<const std::int8_t*>(
            grp + static_cast<std::size_t>(o_local) * 4);
        for (Dim k = 0; k < gk; ++k) {
          value[i0 + gi + k] = static_cast<float>(q[k]) * s;
        }
      } else {
        const auto* q = reinterpret_cast<const std::uint8_t*>(
            grp + static_cast<std::size_t>(o_local) * 2);
        std::int8_t codes[4] = {unpack_q4_lo(q[0]), unpack_q4_hi(q[0]),
                                unpack_q4_lo(q[1]), unpack_q4_hi(q[1])};
        for (Dim k = 0; k < gk; ++k) {
          value[i0 + gi + k] = static_cast<float>(codes[k]) * s;
        }
      }
    }
  }
}

void dequantize(DType dtype, const void* data, Dim in, Dim out,
                std::span<float> values) {
  if (in < 0 || out < 0) {
    throw std::invalid_argument("dequantize: negative matrix size");
  }
  const std::size_t in_sz = static_cast<std::size_t>(in);
  const std::size_t out_sz = static_cast<std::size_t>(out);
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  if (out_sz != 0 && in_sz > kMax / out_sz) {
    throw std::invalid_argument("dequantize: size overflows");
  }
  const std::size_t total = in_sz * out_sz;
  if (values.size() != total) {
    throw std::invalid_argument("dequantize: values span size mismatch");
  }
  if (total == 0) return;
  if (data == nullptr) {
    throw std::invalid_argument("dequantize: null data");
  }
  if (dtype == DType::F32) {
    std::memcpy(values.data(), data, total * sizeof(float));
    return;
  }
  if (dtype == DType::BF16) {
    const auto* src = static_cast<const std::uint16_t*>(data);
    float* dst = values.data();
    for (std::size_t i = 0; i < total; ++i) dst[i] = bf16_to_f32(src[i]);
    return;
  }
  const Dim blocks = blocks_of(in);
  const Dim panels = panels_of(out);
  const std::size_t bbytes = block_bytes(dtype);
  const std::size_t gb = group_bytes(dtype);
  const auto* base = static_cast<const std::byte*>(data);
  float* dst = values.data();
  for (Dim p = 0; p < panels; ++p) {
    const Dim p_out = p * kPanelOut;
    const Dim cols = std::min<Dim>(kPanelOut, out - p_out);
    const std::byte* panel = base + static_cast<std::size_t>(p) *
                                        static_cast<std::size_t>(blocks) *
                                        bbytes;
    for (Dim b = 0; b < blocks; ++b) {
      const std::byte* blk = panel + static_cast<std::size_t>(b) * bbytes;
      float s[kPanelOut];
      for (Dim o = 0; o < cols; ++o) {
        s[o] = bf16_to_f32(read_u16(blk + static_cast<std::size_t>(o) * 2));
      }
      const Dim i0 = b * kBlockIn;
      const Dim rem = std::min<Dim>(kBlockIn, in - i0);
      for (Dim g = 0; g < kGroups; ++g) {
        const Dim gi = g * kGroupIn;
        if (gi >= rem) break;
        const Dim gk = std::min<Dim>(kGroupIn, rem - gi);
        const std::byte* grp =
            blk + kScaleBytes + static_cast<std::size_t>(g) * gb;
        if (dtype == DType::Q8) {
          const auto* q = reinterpret_cast<const std::int8_t*>(grp);
          for (Dim o = 0; o < cols; ++o) {
            const float sc = s[o];
            for (Dim k = 0; k < gk; ++k) {
              dst[static_cast<std::size_t>(i0 + gi + k) * out_sz +
                  static_cast<std::size_t>(p_out + o)] =
                  static_cast<float>(q[o * 4 + k]) * sc;
            }
          }
        } else {
          const auto* q = reinterpret_cast<const std::uint8_t*>(grp);
          for (Dim o = 0; o < cols; ++o) {
            const float sc = s[o];
            const std::uint8_t b0 = q[o * 2];
            const std::uint8_t b1 = q[o * 2 + 1];
            const std::int8_t codes[4] = {unpack_q4_lo(b0), unpack_q4_hi(b0),
                                          unpack_q4_lo(b1), unpack_q4_hi(b1)};
            for (Dim k = 0; k < gk; ++k) {
              dst[static_cast<std::size_t>(i0 + gi + k) * out_sz +
                  static_cast<std::size_t>(p_out + o)] =
                  static_cast<float>(codes[k]) * sc;
            }
          }
        }
      }
    }
  }
}

}  // namespace forge::quant
