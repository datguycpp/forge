#pragma once

// Internal (not installed, not public): the CPU matmul kernels and the way to
// run a chosen one, so tests and benches cover every path on a machine and not
// only the one ops::matmul would pick (ADR 0009). This is kernel selection
// inside the CPU backend, not the ADR 0004 backend boundary.

#include <cstdint>
#include <forge/ops.hpp>
#include <forge/shape.hpp>
#include <span>

namespace forge::cpu {

// c[m, n] = a[m, k] @ b[k, n] over row-major storage with row strides lda,
// ldb, ldc (elements), so a sub-rectangle of the output is just offset
// pointers. Preconditions: m, k, n > 0; c overlaps neither a nor b. Every
// kernel keeps one accumulator per output element that starts at +0 and adds
// the k terms in ascending order.
using MatmulFn = void (*)(const float* a, Dim lda, const float* b, Dim ldb,
                          float* c, Dim ldc, Dim m, Dim k, Dim n) noexcept;
using MatmulBf16Fn = void (*)(const float* a, Dim lda, const std::uint16_t* b,
                              Dim ldb, float* c, Dim ldc, Dim m, Dim k,
                              Dim n) noexcept;

struct MatmulKernel {
  const char* name;
  ops::MatmulRounding rounding;
  bool threadable;  // splitting the output across threads can pay
  MatmulFn run;
  // Blocking constants, exported so tests derive their shapes from them.
  Dim k_block;    // inner-dimension block
  Dim row_tile;   // output rows per tile
  Dim col_tile;   // output columns per tile
  Dim rows_path;  // m <= this takes the row-at-a-time path (0: never)
  Dim pack_rows;  // m > this packs b; 0: never (CPU kernels only)
  // What matmul_dispatch needs beyond the above.
  bool streaming = false;  // SME: has an entry cost, NEON serves tiny shapes
  Dim split_min_b = 0;     // dispatch splits only if b has k * n >= this
  // Placed last so aggregate initializers omitting it keep working.
  MatmulBf16Fn run_bf16 = nullptr;
};

// The kernels this binary holds and this machine can execute, in order of
// preference (the last one is the preferred one). Never empty.
std::span<const MatmulKernel> matmul_kernels() noexcept;

// What ops::matmul runs: picks the kernel for the shape, then matmul_run.
void matmul_dispatch(const float* a, const float* b, float* c, Dim m, Dim k,
                     Dim n, int threads) noexcept;

// Runs one kernel on contiguous operands. Handles empty outputs and k == 0.
// threads > 1 splits the output rectangle for threadable kernels; small
// problems stay on the calling thread unless `min_parallel` is lowered.
inline constexpr Dim kMinParallelWork = Dim{1} << 21;  // m*k*n
void matmul_run(const MatmulKernel& kernel, const float* a, const float* b,
                float* c, Dim m, Dim k, Dim n, int threads,
                Dim min_parallel = kMinParallelWork) noexcept;

// matmul_run and matmul_dispatch on operands with row strides (elements).
void matmul_run_strided(const MatmulKernel& kernel, const float* a, Dim lda,
                        const float* b, Dim ldb, float* c, Dim ldc, Dim m,
                        Dim k, Dim n, int threads,
                        Dim min_parallel = kMinParallelWork) noexcept;
void matmul_dispatch_strided(const float* a, Dim lda, const float* b, Dim ldb,
                             float* c, Dim ldc, Dim m, Dim k, Dim n,
                             int threads) noexcept;
void matmul_run_strided(const MatmulKernel& kernel, const float* a, Dim lda,
                        const std::uint16_t* b, Dim ldb, float* c, Dim ldc,
                        Dim m, Dim k, Dim n, int threads,
                        Dim min_parallel = kMinParallelWork) noexcept;
void matmul_dispatch_strided(const float* a, Dim lda, const std::uint16_t* b,
                             Dim ldb, float* c, Dim ldc, Dim m, Dim k, Dim n,
                             int threads) noexcept;

// Per-architecture factories. Each appends what it can run here.
struct KernelList {
  MatmulKernel items[4];
  int size = 0;
  void add(const MatmulKernel& k) noexcept { items[size++] = k; }
};
void add_portable_kernels(KernelList& list) noexcept;
void add_x86_kernels(KernelList& list) noexcept;
void add_neon_kernels(KernelList& list) noexcept;
void add_sme2_kernels(KernelList& list) noexcept;

}  // namespace forge::cpu
