// Block-format matmul kernel list, input quantization, scratch layout and
// threaded panel dispatch (ADR 0018). Built with -ffp-contract=off.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <forge/quant.hpp>
#include <limits>

#include "matmul_kernels.hpp"
#include "quant_kernels.hpp"
#include "thread_pool.hpp"

namespace forge::cpu {
namespace {

constexpr std::uint32_t kInfBits = 0x7F800000u;
constexpr std::uint32_t kAbsMask = 0x7FFFFFFFu;
constexpr float kRintMagic = 12582912.0f;
constexpr std::uint32_t kRintMagicBits = 0x4B400000u;
// SME2 streaming entry cost outweighs tiny products.
constexpr double kSmeMinWork = 4096.0 * 16.0;

inline std::size_t round_up_64(std::size_t n) noexcept {
  return (n + 63u) & ~std::size_t{63};
}

inline int rint_small(float v) noexcept {
  const float shifted = v + kRintMagic;
  return static_cast<int>(static_cast<std::int32_t>(
      std::bit_cast<std::uint32_t>(shifted) - kRintMagicBits));
}

void quantize_block(const float* xb, Dim rem, std::int8_t* cb,
                    float& scale) noexcept {
  std::uint32_t max_bits = 0;
  for (Dim i = 0; i < rem; ++i) {
    const std::uint32_t mag = std::bit_cast<std::uint32_t>(xb[i]) & kAbsMask;
    if (mag > max_bits) max_bits = mag;
  }
  if (max_bits >= kInfBits) {
    scale = std::numeric_limits<float>::quiet_NaN();
    std::memset(cb, 0, quant::kBlockIn);
    return;
  }
  if (max_bits < std::bit_cast<std::uint32_t>(quant::kTiny)) {
    scale = 0.0f;
    std::memset(cb, 0, quant::kBlockIn);
    return;
  }
  const float m = std::bit_cast<float>(max_bits);
  scale = m / 127.0f;
  const float inv = 127.0f / m;
  for (Dim i = 0; i < rem; ++i) {
    cb[i] = static_cast<std::int8_t>(rint_small(xb[i] * inv));
  }
  if (rem < quant::kBlockIn) {
    std::memset(cb + rem, 0, static_cast<std::size_t>(quant::kBlockIn - rem));
  }
}

const QuantKernelList& kernel_list() noexcept {
  static const QuantKernelList list = [] {
    QuantKernelList l;
    add_portable_quant_kernels(l);
    add_x86_quant_kernels(l);
    add_neon_quant_kernels(l);
    add_sme2_quant_kernels(l);
    return l;
  }();
  return list;
}

double work(Dim m, Dim in, Dim out) noexcept {
  return static_cast<double>(m) * static_cast<double>(in) *
         static_cast<double>(out);
}

struct Split {
  QuantRowFn row_fn;
  QuantTileFn tile_fn;
  const std::int8_t* codes;
  const float* scales;
  const std::byte* w;
  float* c;
  Dim ldc;
  Dim m;
  Dim out;
  Dim blocks;
  Dim panels;
  std::size_t panel_bytes;
  int chunks;
};

void run_chunk(void* ctx, int chunk) noexcept {
  const Split& s = *static_cast<const Split*>(ctx);
  const Dim p_begin = s.panels * chunk / s.chunks;
  const Dim p_end = s.panels * (chunk + 1) / s.chunks;
  if (p_begin >= p_end) return;

  const Dim tail = s.out % quant::kPanelOut;
  const bool has_tail = (p_end == s.panels) && (tail != 0);
  const Dim full_panels = (p_end - p_begin) - (has_tail ? 1 : 0);
  const Dim col_base = p_begin * quant::kPanelOut;
  const std::byte* wp = s.w + static_cast<std::size_t>(p_begin) * s.panel_bytes;

  if (s.m == 1) {
    if (full_panels > 0) {
      s.row_fn(s.codes, s.scales, wp, s.blocks, full_panels, s.c + col_base);
    }
    if (has_tail) {
      alignas(64) float tmp[quant::kPanelOut];
      s.row_fn(s.codes, s.scales,
               wp + static_cast<std::size_t>(full_panels) * s.panel_bytes,
               s.blocks, 1, tmp);
      std::memcpy(s.c + col_base + full_panels * quant::kPanelOut, tmp,
                  static_cast<std::size_t>(tail) * sizeof(float));
    }
    return;
  }

  const Dim tiles = (s.m + kQuantTileRows - 1) / kQuantTileRows;
  const std::size_t tile_code_stride =
      static_cast<std::size_t>(kQuantTileRows) *
      static_cast<std::size_t>(s.blocks) * quant::kBlockIn;
  const std::size_t tile_scale_stride =
      static_cast<std::size_t>(kQuantTileRows) *
      static_cast<std::size_t>(s.blocks);

  for (Dim t = 0; t < tiles; ++t) {
    const Dim r0 = t * kQuantTileRows;
    const Dim rows = std::min<Dim>(kQuantTileRows, s.m - r0);
    const std::int8_t* xt =
        s.codes + static_cast<std::size_t>(t) * tile_code_stride;
    const float* sxt =
        s.scales + static_cast<std::size_t>(t) * tile_scale_stride;
    float* ct =
        s.c + static_cast<std::size_t>(r0) * static_cast<std::size_t>(s.ldc);
    if (full_panels > 0) {
      s.tile_fn(xt, sxt, wp, s.blocks, full_panels, ct + col_base, s.ldc, rows);
    }
    if (has_tail) {
      alignas(64) float tmp[kQuantTileRows * quant::kPanelOut];
      s.tile_fn(xt, sxt,
                wp + static_cast<std::size_t>(full_panels) * s.panel_bytes,
                s.blocks, 1, tmp, quant::kPanelOut, rows);
      const Dim tail_col = col_base + full_panels * quant::kPanelOut;
      const std::size_t copy_bytes =
          static_cast<std::size_t>(tail) * sizeof(float);
      for (Dim r = 0; r < rows; ++r) {
        std::memcpy(
            ct + static_cast<std::size_t>(r) * static_cast<std::size_t>(s.ldc) +
                tail_col,
            tmp + r * quant::kPanelOut, copy_bytes);
      }
    }
  }
}

}  // namespace

std::size_t quant_scratch_bytes(Dim m, Dim in) noexcept {
  if (m <= 0 || in <= 0) return 0;
  const std::size_t blocks = static_cast<std::size_t>(quant::blocks_of(in));
  const std::size_t rows =
      m == 1 ? 1
             : ((static_cast<std::size_t>(m) + kQuantTileRows - 1) /
                kQuantTileRows) *
                   kQuantTileRows;
  return round_up_64(rows * blocks * quant::kBlockIn) +
         round_up_64(rows * blocks * sizeof(float));
}

void quantize_input(const float* x, Dim in, std::int8_t* codes,
                    float* scales) noexcept {
  const Dim blocks = quant::blocks_of(in);
  for (Dim b = 0; b < blocks; ++b) {
    const Dim i0 = b * quant::kBlockIn;
    const Dim rem = std::min<Dim>(quant::kBlockIn, in - i0);
    quantize_block(x + i0, rem, codes + b * quant::kBlockIn, scales[b]);
  }
}

std::span<const QuantKernel> quant_kernels() noexcept {
  const QuantKernelList& list = kernel_list();
  return {list.items, static_cast<std::size_t>(list.size)};
}

void quant_matmul_run(const QuantKernel& kernel, DType dtype, const float* a,
                      Dim lda, const std::byte* w, float* c, Dim ldc, Dim m,
                      Dim in, Dim out, int threads, std::byte* scratch,
                      Dim min_parallel) noexcept {
  if (m == 0 || out == 0) return;
  if (in == 0) {
    for (Dim i = 0; i < m; ++i) {
      std::fill_n(
          c + static_cast<std::size_t>(i) * static_cast<std::size_t>(ldc), out,
          0.0f);
    }
    return;
  }

  const Dim blocks = quant::blocks_of(in);
  const Dim panels = quant::panels_of(out);
  const std::size_t rows_alloc =
      m == 1 ? 1
             : ((static_cast<std::size_t>(m) + kQuantTileRows - 1) /
                kQuantTileRows) *
                   kQuantTileRows;
  const std::size_t codes_bytes = round_up_64(
      rows_alloc * static_cast<std::size_t>(blocks) * quant::kBlockIn);
  auto* codes = reinterpret_cast<std::int8_t*>(scratch);
  auto* scales = reinterpret_cast<float*>(scratch + codes_bytes);

  if (m == 1) {
    quantize_input(a, in, codes, scales);
  } else {
    const Dim tiles = (m + kQuantTileRows - 1) / kQuantTileRows;
    const std::size_t tile_code_stride =
        static_cast<std::size_t>(kQuantTileRows) *
        static_cast<std::size_t>(blocks) * quant::kBlockIn;
    const std::size_t tile_scale_stride =
        static_cast<std::size_t>(kQuantTileRows) *
        static_cast<std::size_t>(blocks);
    for (Dim t = 0; t < tiles; ++t) {
      const Dim r0 = t * kQuantTileRows;
      const Dim rows = std::min<Dim>(kQuantTileRows, m - r0);
      std::int8_t* xt = codes + static_cast<std::size_t>(t) * tile_code_stride;
      float* sxt = scales + static_cast<std::size_t>(t) * tile_scale_stride;
      for (Dim r = 0; r < rows; ++r) {
        const float* ar = a + static_cast<std::size_t>(r0 + r) *
                                  static_cast<std::size_t>(lda);
        for (Dim b = 0; b < blocks; ++b) {
          const Dim i0 = b * quant::kBlockIn;
          const Dim rem = std::min<Dim>(quant::kBlockIn, in - i0);
          std::int8_t q[quant::kBlockIn];
          float sc = 0.0f;
          quantize_block(ar + i0, rem, q, sc);
          sxt[b * kQuantTileRows + r] = sc;
          for (Dim g = 0; g < quant::kGroups; ++g) {
            std::memcpy(xt + ((b * quant::kGroups + g) * kQuantTileRows + r) *
                                 quant::kGroupIn,
                        q + g * quant::kGroupIn, quant::kGroupIn);
          }
        }
      }
      for (Dim r = rows; r < kQuantTileRows; ++r) {
        for (Dim b = 0; b < blocks; ++b) {
          sxt[b * kQuantTileRows + r] = 0.0f;
          for (Dim g = 0; g < quant::kGroups; ++g) {
            std::memset(xt + ((b * quant::kGroups + g) * kQuantTileRows + r) *
                                 quant::kGroupIn,
                        0, quant::kGroupIn);
          }
        }
      }
    }
  }

  const bool is_q4 = dtype == DType::Q4;
  Split split{
      is_q4 ? kernel.row_q4 : kernel.row_q8,
      is_q4 ? kernel.tile_q4 : kernel.tile_q8,
      codes,
      scales,
      w,
      c,
      ldc,
      m,
      out,
      blocks,
      panels,
      static_cast<std::size_t>(blocks) * quant::block_bytes(dtype),
      1,
  };
  if (threads > 1 && work(m, in, out) >= static_cast<double>(min_parallel)) {
    split.chunks = static_cast<int>(std::min<Dim>(panels, 2 * threads));
  }
  if (split.chunks > 1) {
    parallel_chunks(threads, split.chunks, &run_chunk, &split);
  } else {
    run_chunk(&split, 0);
  }
}

void quant_matmul_dispatch(DType dtype, const float* a, Dim lda,
                           const std::byte* w, float* c, Dim ldc, Dim m, Dim in,
                           Dim out, int threads, std::byte* scratch) noexcept {
  const QuantKernelList& list = kernel_list();
  const QuantKernel* kernel = &list.items[list.size - 1];
  // Avoid SME2 streaming entry cost on tiny products; on multi-row with >= 4
  // threads NEON beats SME2 on Apple M4.
  if (kernel->streaming &&
      (work(m, in, out) < kSmeMinWork || (m > 1 && threads >= 4))) {
    --kernel;
  }
  quant_matmul_run(*kernel, dtype, a, lda, w, c, ldc, m, in, out, threads,
                   scratch, kMinParallelWork);
}

}  // namespace forge::cpu
