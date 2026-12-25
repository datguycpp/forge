// Kernel list, kernel choice and the threaded split (ADR 0009).

#include <algorithm>
#include <type_traits>

#include "matmul_kernels.hpp"
#include "thread_pool.hpp"

namespace forge::cpu {
namespace {

const KernelList& kernel_list() noexcept {
  static const KernelList list = [] {
    KernelList l;
    add_portable_kernels(l);
    add_x86_kernels(l);
    add_neon_kernels(l);
    add_sme2_kernels(l);
    return l;
  }();
  return list;
}

// An SME2 machine runs NEON, which gives the same bits (both fused), for tiny
// products (entering streaming mode costs more than they do) and for outputs
// narrower than one SME2 column tile. Measured on Apple M4.
constexpr double kSmeMinWork = 4096;

double work(Dim m, Dim k, Dim n) noexcept {
  return static_cast<double>(m) * static_cast<double>(k) *
         static_cast<double>(n);
}

template <typename B>
struct Split {
  const MatmulKernel* kernel;
  const float* a;
  const B* b;
  float* c;
  Dim lda, ldb, ldc;
  Dim m, k, n;
  bool by_rows;
  Dim unit;
  Dim units;
  int chunks;
};

template <typename B>
void invoke_kernel(const MatmulKernel& kernel, const float* a, Dim lda,
                   const B* b, Dim ldb, float* c, Dim ldc, Dim m, Dim k,
                   Dim n) noexcept {
  if constexpr (std::is_same_v<B, float>) {
    kernel.run(a, lda, b, ldb, c, ldc, m, k, n);
  } else {
    kernel.run_bf16(a, lda, b, ldb, c, ldc, m, k, n);
  }
}

template <typename B>
void run_chunk(void* ctx, int chunk) noexcept {
  const Split<B>& s = *static_cast<const Split<B>*>(ctx);
  const Dim begin = s.units * chunk / s.chunks * s.unit;
  const Dim end = std::min(s.units * (chunk + 1) / s.chunks * s.unit,
                           s.by_rows ? s.m : s.n);
  if (s.by_rows) {
    invoke_kernel(*s.kernel, s.a + begin * s.lda, s.lda, s.b, s.ldb,
                  s.c + begin * s.ldc, s.ldc, end - begin, s.k, s.n);
  } else {
    invoke_kernel(*s.kernel, s.a, s.lda, s.b + begin, s.ldb, s.c + begin, s.ldc,
                  s.m, s.k, end - begin);
  }
}

template <typename B>
void run_strided_impl(const MatmulKernel& kernel, const float* a, Dim lda,
                      const B* b, Dim ldb, float* c, Dim ldc, Dim m, Dim k,
                      Dim n, int threads, Dim min_parallel) noexcept {
  if (m == 0 || n == 0) return;
  if (k == 0) {
    for (Dim i = 0; i < m; ++i) std::fill_n(c + i * ldc, n, 0.0f);
    return;
  }
  if (threads > 1 && kernel.threadable &&
      work(m, k, n) >= static_cast<double>(min_parallel)) {
    // Each thread computes a rectangle of c from the whole of k, so the split
    // cannot change a bit. Rows when there are enough of them, else columns.
    const Dim row_units = (m + kernel.row_tile - 1) / kernel.row_tile;
    const Dim col_units = (n + kernel.col_tile - 1) / kernel.col_tile;
    const bool by_rows = row_units >= 2 * threads || row_units >= col_units;
    Split<B> split{&kernel,
                   a,
                   b,
                   c,
                   lda,
                   ldb,
                   ldc,
                   m,
                   k,
                   n,
                   by_rows,
                   by_rows ? kernel.row_tile : kernel.col_tile,
                   by_rows ? row_units : col_units,
                   0};
    // Twice as many chunks as threads lets fast cores take more of them.
    split.chunks = static_cast<int>(std::min<Dim>(split.units, 2 * threads));
    if (split.chunks > 1) {
      parallel_chunks(threads, split.chunks, &run_chunk<B>, &split);
      return;
    }
  }
  invoke_kernel(kernel, a, lda, b, ldb, c, ldc, m, k, n);
}

template <typename B>
void dispatch_strided_impl(const float* a, Dim lda, const B* b, Dim ldb,
                           float* c, Dim ldc, Dim m, Dim k, Dim n,
                           int threads) noexcept {
  const KernelList& list = kernel_list();
  const MatmulKernel* kernel = &list.items[list.size - 1];
  if (kernel->streaming &&
      (n < kernel->col_tile || work(m, k, n) < kSmeMinWork)) {
    --kernel;  // NEON: the same bits, both fused
  }
  if (k * n < kernel->split_min_b) threads = 1;
  run_strided_impl(*kernel, a, lda, b, ldb, c, ldc, m, k, n, threads,
                   kMinParallelWork);
}

}  // namespace

std::span<const MatmulKernel> matmul_kernels() noexcept {
  const KernelList& list = kernel_list();
  return {list.items, static_cast<std::size_t>(list.size)};
}

void matmul_run(const MatmulKernel& kernel, const float* a, const float* b,
                float* c, Dim m, Dim k, Dim n, int threads,
                Dim min_parallel) noexcept {
  matmul_run_strided(kernel, a, k, b, n, c, n, m, k, n, threads, min_parallel);
}

void matmul_run_strided(const MatmulKernel& kernel, const float* a, Dim lda,
                        const float* b, Dim ldb, float* c, Dim ldc, Dim m,
                        Dim k, Dim n, int threads, Dim min_parallel) noexcept {
  run_strided_impl(kernel, a, lda, b, ldb, c, ldc, m, k, n, threads,
                   min_parallel);
}

void matmul_run_strided(const MatmulKernel& kernel, const float* a, Dim lda,
                        const std::uint16_t* b, Dim ldb, float* c, Dim ldc,
                        Dim m, Dim k, Dim n, int threads,
                        Dim min_parallel) noexcept {
  run_strided_impl(kernel, a, lda, b, ldb, c, ldc, m, k, n, threads,
                   min_parallel);
}

void matmul_dispatch(const float* a, const float* b, float* c, Dim m, Dim k,
                     Dim n, int threads) noexcept {
  matmul_dispatch_strided(a, k, b, n, c, n, m, k, n, threads);
}

void matmul_dispatch_strided(const float* a, Dim lda, const float* b, Dim ldb,
                             float* c, Dim ldc, Dim m, Dim k, Dim n,
                             int threads) noexcept {
  dispatch_strided_impl(a, lda, b, ldb, c, ldc, m, k, n, threads);
}

void matmul_dispatch_strided(const float* a, Dim lda, const std::uint16_t* b,
                             Dim ldb, float* c, Dim ldc, Dim m, Dim k, Dim n,
                             int threads) noexcept {
  dispatch_strided_impl(a, lda, b, ldb, c, ldc, m, k, n, threads);
}

}  // namespace forge::cpu
