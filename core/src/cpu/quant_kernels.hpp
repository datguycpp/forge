#pragma once

// Internal: matmul with a block-format weight (ADR 0018). Every kernel gives
// the same bits, so there is one definition and no rounding mode.
//
// 1. Each row x of the input is cut into blocks of 32 (the last one padded with
//    zeros). With m = max|x| over a block:
//      m not finite (a NaN counts):  sx = NaN, codes 0
//      m < quant::kTiny:             sx = 0, codes 0
//      else:                         sx = m / 127, code = rint(x * (127 / m))
//    where / and * are rounded F32 operations and rint rounds ties to even.
//    Codes are within -127 .. 127.
// 2. For every output, over the blocks in ascending order, starting at +0:
//      sum = the exact int32 sum of the block's 32 products code * weight code
//      acc = fma(float(sum) * sx, sw, acc)
//    with one rounding for the product and one for the fma. |sum| < 2^19, so
//    float(sum) is exact.
//
// A row that holds a NaN or an infinity therefore gives NaN in every output.

#include <cstddef>
#include <cstdint>
#include <forge/dtype.hpp>
#include <forge/shape.hpp>
#include <span>

namespace forge::cpu {

// Rows a tile kernel takes at once.
inline constexpr Dim kQuantTileRows = 16;

// Both kernels write whole panels: panels * 64 columns, k = blocks * 32.
// `w` is the first block of the first panel.
//
// One row. x: [blocks][32] codes, sx: [blocks].
using QuantRowFn = void (*)(const std::int8_t* x, const float* sx,
                            const std::byte* w, Dim blocks, Dim panels,
                            float* c) noexcept;
// 1 .. kQuantTileRows rows of c, ldc apart.
// x: [blocks][8 groups][kQuantTileRows][4] codes, sx: [blocks][kQuantTileRows];
// the entries of rows that are not there are 0.
using QuantTileFn = void (*)(const std::int8_t* x, const float* sx,
                             const std::byte* w, Dim blocks, Dim panels,
                             float* c, Dim ldc, Dim rows) noexcept;

struct QuantKernel {
  const char* name;
  QuantRowFn row_q8, row_q4;
  QuantTileFn tile_q8, tile_q4;
  bool streaming = false;  // SME: has an entry cost
};

// The kernels this binary holds and this machine can execute, the preferred one
// last. Never empty.
std::span<const QuantKernel> quant_kernels() noexcept;

// Bytes of scratch quant_matmul_run and quant_matmul_dispatch need for up to
// `m` rows and `in` inputs; monotonic in both, a multiple of 64.
std::size_t quant_scratch_bytes(Dim m, Dim in) noexcept;

// c[m, out] = a[m, in] @ w. dtype is Q8 or Q4; `scratch` as in raw_ops.hpp.
// Handles m, in or out of 0. threads > 1 splits the panels unless the product
// is small (m * in * out < min_parallel).
void quant_matmul_run(const QuantKernel& kernel, DType dtype, const float* a,
                      Dim lda, const std::byte* w, float* c, Dim ldc, Dim m,
                      Dim in, Dim out, int threads, std::byte* scratch,
                      Dim min_parallel) noexcept;
// The same with the kernel and the split chosen for the shape.
void quant_matmul_dispatch(DType dtype, const float* a, Dim lda,
                           const std::byte* w, float* c, Dim ldc, Dim m, Dim in,
                           Dim out, int threads, std::byte* scratch) noexcept;

// Step 1 for one row: blocks_of(in) * 32 codes and blocks_of(in) scales.
void quantize_input(const float* x, Dim in, std::int8_t* codes,
                    float* scales) noexcept;

struct QuantKernelList {
  QuantKernel items[4];
  int size = 0;
  void add(const QuantKernel& k) noexcept { items[size++] = k; }
};
void add_portable_quant_kernels(QuantKernelList& list) noexcept;
void add_x86_quant_kernels(QuantKernelList& list) noexcept;   // AVX2
void add_neon_quant_kernels(QuantKernelList& list) noexcept;  // FEAT_DotProd
void add_sme2_quant_kernels(QuantKernelList& list) noexcept;

}  // namespace forge::cpu
