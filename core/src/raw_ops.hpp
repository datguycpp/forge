#pragma once

// Internal (not public API): the arithmetic of the ops on raw pointers, for
// forge_models (ADR 0016). ops:: runs through the same functions, so there is
// one implementation of each. No checks and no allocation: the caller has
// validated shapes and aliasing. Names follow ops.hpp.

#include <cstddef>
#include <forge/dtype.hpp>
#include <forge/shape.hpp>

#include "cpu/vecmath_kernels.hpp"

namespace forge::raw {

// c[m, n] = a[m, k] @ b[k, n] with row strides lda, ldb, ldc in elements, on
// ops::num_threads() threads. c overlaps neither a nor b. k == 0 gives zeros.
// Every element has the bits ops::matmul gives for the same operands.
void matmul(const float* a, Dim lda, const float* b, Dim ldb, float* c, Dim ldc,
            Dim m, Dim k, Dim n) noexcept;

// A weight matrix [in, out] of any dtype: row-major and packed for F32 and
// BF16, forge/quant.hpp for the block formats. Borrowed.
struct Weight {
  DType dtype = DType::F32;
  const void* data = nullptr;
  Dim in = 0;
  Dim out = 0;
};

// Bytes of scratch matmul below needs for up to `m` rows and a weight of up to
// `in` inputs, whatever its dtype; grows with both. A multiple of 64.
std::size_t weight_scratch_bytes(Dim m, Dim in) noexcept;

// c[m, w.out] = a[m, w.in] @ w, with row strides lda and ldc in elements, on
// ops::num_threads() threads. c overlaps neither a nor w. `scratch` is 64-byte
// aligned, holds weight_scratch_bytes(m, w.in) and is only used by the block
// formats.
//   F32   matmul above.
//   BF16  the bits matmul above gives for the widened matrix.
//   Q8, Q4  cpu/quant_kernels.hpp: the same bits from every kernel, at every
//         thread count and for every way to divide the rows into calls.
void matmul(const float* a, Dim lda, const Weight& w, float* c, Dim ldc, Dim m,
            std::byte* scratch) noexcept;

// Starts the pool workers matmul may use at the current ops::num_threads(), so
// that a later call does not have to.
void reserve_threads() noexcept;

// out[i] = a[i] + b[i]; out may be a or b.
void add(const float* a, const float* b, float* out, Dim n) noexcept;
// out[i] = a[i] * b[i]; out may be a or b.
void mul(const float* a, const float* b, float* out, Dim n) noexcept;
// out[i] = alpha * x[i]; out may be x.
void scale(const float* x, float alpha, float* out, Dim n) noexcept;

// One row, n > 0; out does not overlap x.
inline void softmax_row(const float* x, float* out, Dim n) noexcept {
  cpu::vec_kernel().softmax(x, out, n);
}
inline void rmsnorm_row(const float* x, float* out, Dim n, float eps) noexcept {
  cpu::vec_kernel().rmsnorm(x, out, n, eps);
}
// out overlaps neither input.
inline void swiglu(const float* gate, const float* up, float* out,
                   Dim n) noexcept {
  cpu::vec_kernel().swiglu(gate, up, out, n);
}

// One row of 2 * half values through ops::rope's rotation, with cos and sin of
// `half` values. `scratch` holds 5 * stride values and overlaps nothing; the
// five parts start `stride` apart (ops::rope passes its five members through
// the second form). out may be x.
void rope_row(const float* x, const float* cos, const float* sin, float* out,
              Dim half, float* x1c, float* x2c, float* t1, float* t2,
              float* t3) noexcept;

}  // namespace forge::raw
