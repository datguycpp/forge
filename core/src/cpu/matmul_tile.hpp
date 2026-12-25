// The fixed-width matmul kernel, written once and included once per
// instruction set (no include guard on purpose). The including file opens a
// namespace and provides:
//
// - FORGE_TARGET: function attribute selecting the ISA (or empty).
// - Vec, kW: vector type and its float count.
// - kMR, kNV: tile rows, and tile width in vectors.
// - kKC: inner-dimension block.
// - kRowsPath, kPackRows: see MatmulKernel::rows_path and pack_rows.
// - vzero, vload, vstore, vdup: vector helpers.
// - vmadd(acc, b, x): acc + b * x with this kernel's rounding.
// - smadd(acc, b, x): the same for one float.
//
// A target attribute per function, not a per-file -m flag: with a flag the
// linker could keep an AVX copy of a shared inline function and run it on a
// machine without AVX.
//
// Each output element is one accumulator: it starts at +0, takes the k terms
// in ascending order, and is parked in c between k blocks. Blocking therefore
// changes only the schedule, never the bits. Nothing is padded, so no value
// that is not part of an operand ever enters the arithmetic.

inline constexpr Dim kNR = kNV * kW;

template <typename B>
FORGE_TARGET inline float sload(const B* p) noexcept {
  if constexpr (std::is_same_v<B, float>) {
    return *p;
  } else {
    return quant::bf16_to_f32(*p);
  }
}

// R rows by NV vectors over kc steps. b holds row p at b + p * ldb.
template <int R, int NV, bool First, typename B>
FORGE_TARGET void tile(Dim kc, const float* a, Dim lda, const B* b, Dim ldb,
                       float* c, Dim ldc) noexcept {
  Vec acc[R][NV];
  for (int r = 0; r < R; ++r) {
    for (int q = 0; q < NV; ++q) {
      acc[r][q] = First ? vzero() : vload(c + r * ldc + q * kW);
    }
  }
  for (Dim p = 0; p < kc; ++p) {
    Vec bv[NV];
    for (int q = 0; q < NV; ++q) bv[q] = vload(b + p * ldb + q * kW);
    for (int r = 0; r < R; ++r) {
      const Vec x = vdup(a[r * lda + p]);
      for (int q = 0; q < NV; ++q) acc[r][q] = vmadd(acc[r][q], bv[q], x);
    }
  }
  for (int r = 0; r < R; ++r) {
    for (int q = 0; q < NV; ++q) vstore(c + r * ldc + q * kW, acc[r][q]);
  }
}

// R rows by one column: the columns left over after the vector tiles. R
// independent chains keep the multiply-add pipeline busy.
template <int R, bool First, typename B>
FORGE_TARGET void column(Dim kc, const float* a, Dim lda, const B* b, Dim ldb,
                         float* c, Dim ldc) noexcept {
  float acc[R];
  for (int r = 0; r < R; ++r) acc[r] = First ? 0.0f : c[r * ldc];
  for (Dim p = 0; p < kc; ++p) {
    const float bv = sload(b + p * ldb);
    for (int r = 0; r < R; ++r) acc[r] = smadd(acc[r], bv, a[r * lda + p]);
  }
  for (int r = 0; r < R; ++r) c[r * ldc] = acc[r];
}

// Turns the run-time row count and width into template arguments. NV == 0
// selects the single-column kernel.
template <int NV, bool First, int R = kMR, typename B>
FORGE_TARGET void rows_of(Dim r, Dim kc, const float* a, Dim lda, const B* b,
                          Dim ldb, float* c, Dim ldc) noexcept {
  if (r == R) {
    if constexpr (NV == 0) {
      column<R, First>(kc, a, lda, b, ldb, c, ldc);
    } else {
      tile<R, NV, First>(kc, a, lda, b, ldb, c, ldc);
    }
  } else if constexpr (R > 1) {
    rows_of<NV, First, R - 1>(r, kc, a, lda, b, ldb, c, ldc);
  }
}

// Every row of one column strip.
template <int NV = kNV, typename B>
FORGE_TARGET void strip(Dim nv, bool first, Dim m, Dim kc, const float* a,
                        Dim lda, const B* b, Dim ldb, float* c,
                        Dim ldc) noexcept {
  if (nv == NV) {
    for (Dim i = 0; i < m; i += kMR) {
      const Dim r = m - i < kMR ? m - i : kMR;
      if (first) {
        rows_of<NV, true>(r, kc, a + i * lda, lda, b, ldb, c + i * ldc, ldc);
      } else {
        rows_of<NV, false>(r, kc, a + i * lda, lda, b, ldb, c + i * ldc, ldc);
      }
    }
  } else if constexpr (NV > 0) {
    strip<NV - 1>(nv, first, m, kc, a, lda, b, ldb, c, ldc);
  }
}

// One output row, walking b row by row (four at a time) so that it is read
// sequentially and nothing is packed. This is the row-times-matrix shape of a
// decode step.
template <typename B>
FORGE_TARGET void one_row(const float* a, const B* b, Dim ldb, float* c, Dim k,
                          Dim n) noexcept {
  Dim p = 0;
  for (; p + 4 <= k; p += 4) {
    const B* b0 = b + p * ldb;
    const B* b1 = b0 + ldb;
    const B* b2 = b1 + ldb;
    const B* b3 = b2 + ldb;
    const Vec x0 = vdup(a[p]);
    const Vec x1 = vdup(a[p + 1]);
    const Vec x2 = vdup(a[p + 2]);
    const Vec x3 = vdup(a[p + 3]);
    Dim j = 0;
    for (; j + kW <= n; j += kW) {
      Vec v = p == 0 ? vzero() : vload(c + j);
      v = vmadd(v, vload(b0 + j), x0);
      v = vmadd(v, vload(b1 + j), x1);
      v = vmadd(v, vload(b2 + j), x2);
      v = vmadd(v, vload(b3 + j), x3);
      vstore(c + j, v);
    }
    for (; j < n; ++j) {
      float v = p == 0 ? 0.0f : c[j];
      v = smadd(v, sload(b0 + j), a[p]);
      v = smadd(v, sload(b1 + j), a[p + 1]);
      v = smadd(v, sload(b2 + j), a[p + 2]);
      v = smadd(v, sload(b3 + j), a[p + 3]);
      c[j] = v;
    }
  }
  for (; p < k; ++p) {
    const B* b0 = b + p * ldb;
    const Vec x0 = vdup(a[p]);
    Dim j = 0;
    for (; j + kW <= n; j += kW) {
      const Vec v = p == 0 ? vzero() : vload(c + j);
      vstore(c + j, vmadd(v, vload(b0 + j), x0));
    }
    for (; j < n; ++j) c[j] = smadd(p == 0 ? 0.0f : c[j], sload(b0 + j), a[p]);
  }
}

template <typename B>
FORGE_TARGET void kernel(const float* a, Dim lda, const B* b, Dim ldb, float* c,
                         Dim ldc, Dim m, Dim k, Dim n) noexcept {
  if (m <= kRowsPath) {
    for (Dim i = 0; i < m; ++i) {
      one_row(a + i * lda, b, ldb, c + i * ldc, k, n);
    }
    return;
  }
  // The only workspace: one strip of b, kKC x kNR floats on the stack
  // (unused where kPackRows == 0).
  alignas(64) float packed[kKC * kNR];
  const bool pack = kPackRows != 0 && m > kPackRows;
  for (Dim k0 = 0; k0 < k; k0 += kKC) {
    const Dim kc = k - k0 < kKC ? k - k0 : kKC;
    const bool first = k0 == 0;
    Dim j = 0;
    while (j + kW <= n) {
      const Dim left = (n - j) / kW;
      const Dim nv = left < kNV ? left : kNV;
      const Dim width = nv * kW;
      const B* bs = b + k0 * ldb + j;
      if (pack) {
        for (Dim p = 0; p < kc; ++p) {
          for (Dim q = 0; q < width; q += kW) {
            vstore(packed + p * width + q, vload(bs + p * ldb + q));
          }
        }
        strip(nv, first, m, kc, a + k0, lda, packed, width, c + j, ldc);
      } else {
        strip(nv, first, m, kc, a + k0, lda, bs, ldb, c + j, ldc);
      }
      j += width;
    }
    for (; j < n; ++j) {
      strip<0>(0, first, m, kc, a + k0, lda, b + k0 * ldb + j, ldb, c + j, ldc);
    }
  }
}
