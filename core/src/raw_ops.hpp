#pragma once

// Internal (not public API): the arithmetic of the ops on raw pointers, for
// forge_models (ADR 0016). ops:: runs through the same functions, so there is
// one implementation of each. No checks and no allocation: the caller has
// validated shapes and aliasing. Names follow ops.hpp.

#include <forge/shape.hpp>

#include "cpu/vecmath_kernels.hpp"

namespace forge::raw {

// c[m, n] = a[m, k] @ b[k, n] with row strides lda, ldb, ldc in elements, on
// ops::num_threads() threads. c overlaps neither a nor b. k == 0 gives zeros.
// Every element has the bits ops::matmul gives for the same operands.
void matmul(const float* a, Dim lda, const float* b, Dim ldb, float* c, Dim ldc,
            Dim m, Dim k, Dim n) noexcept;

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
