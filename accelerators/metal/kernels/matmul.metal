#include <metal_stdlib>
using namespace metal;

struct MatmulParams {
  uint m;
  uint k;
  uint n;
  uint has_bias;
};

// One-row kernel (m == 1). A threadgroup of 8 SIMD-groups (256 threads) owns
// 128 consecutive output columns (4 per lane) and splits k across the 8
// SIMD-groups so strided reads of w stay saturated.
kernel void matmul_one_row(const device float* a [[buffer(0)]],
                           const device float* w [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           const device float* bias [[buffer(3)]],
                           constant MatmulParams& params [[buffer(4)]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kSimdGroups = 8u;
  constexpr uint kColsPerGroup = 128u;
  threadgroup float partials[kSimdGroups * kColsPerGroup];

  const uint col_offset = lane * 4u;
  const uint col = tgid * kColsPerGroup + col_offset;
  const ulong n_ul = ulong(params.n);

  const uint chunk = (params.k + kSimdGroups - 1u) / kSimdGroups;
  const uint i_begin = min(sg * chunk, params.k);
  const uint i_end = min(i_begin + chunk, params.k);

  float4 acc = float4(0.0f);
  if (col + 4u <= params.n) {
    // Scalar loads keep 4-byte-aligned buffer offsets valid.
    for (uint i = i_begin; i < i_end; ++i) {
      const float xv = a[i];
      const device float* wp = w + ulong(i) * n_ul + ulong(col);
      acc = fma(float4(xv), float4(wp[0], wp[1], wp[2], wp[3]), acc);
    }
  } else if (col < params.n) {
    const uint rem = params.n - col;
    for (uint i = i_begin; i < i_end; ++i) {
      const float xv = a[i];
      const device float* wp = w + ulong(i) * n_ul + ulong(col);
      for (uint j = 0u; j < rem; ++j) {
        acc[j] = fma(xv, wp[j], acc[j]);
      }
    }
  }

  const uint slot = sg * kColsPerGroup + col_offset;
  partials[slot + 0u] = acc.x;
  partials[slot + 1u] = acc.y;
  partials[slot + 2u] = acc.z;
  partials[slot + 3u] = acc.w;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && col < params.n) {
    // Sum the S partial vectors in fixed order for deterministic bits.
    float4 sum = float4(partials[col_offset + 0u], partials[col_offset + 1u],
                        partials[col_offset + 2u], partials[col_offset + 3u]);
    for (uint s = 1u; s < kSimdGroups; ++s) {
      const uint p = s * kColsPerGroup + col_offset;
      sum += float4(partials[p + 0u], partials[p + 1u], partials[p + 2u],
                    partials[p + 3u]);
    }
    if (col + 4u <= params.n) {
      if (params.has_bias != 0u) {
        sum += float4(bias[col + 0u], bias[col + 1u], bias[col + 2u],
                      bias[col + 3u]);
      }
      out[col + 0u] = sum.x;
      out[col + 1u] = sum.y;
      out[col + 2u] = sum.z;
      out[col + 3u] = sum.w;
    } else {
      const uint rem = params.n - col;
      for (uint j = 0u; j < rem; ++j) {
        float v = sum[j];
        if (params.has_bias != 0u) {
          v = v + bias[col + j];
        }
        out[col + j] = v;
      }
    }
  }
}

inline void load_partial_8x8(thread simdgroup_float8x8& dst,
                             const device float* mat, uint row_start,
                             uint col_start, uint rows, uint cols, uint lane,
                             threadgroup float* scratch) {
  const ulong cols_ul = ulong(cols);
  for (uint idx = lane; idx < 64u; idx += 32u) {
    const uint r = row_start + (idx >> 3);
    const uint c = col_start + (idx & 7u);
    scratch[idx] =
        (r < rows && c < cols) ? mat[ulong(r) * cols_ul + ulong(c)] : 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_load(dst, scratch, 8);
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline void store_block_8x8(thread const simdgroup_float8x8& blk,
                            device float* out, const device float* bias,
                            bool has_bias, uint row_start, uint col_start,
                            uint rows, uint cols, uint lane,
                            threadgroup float* scratch) {
  simdgroup_store(blk, scratch, 8);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const ulong cols_ul = ulong(cols);
  for (uint idx = lane; idx < 64u; idx += 32u) {
    const uint r = row_start + (idx >> 3);
    const uint c = col_start + (idx & 7u);
    if (r < rows && c < cols) {
      float v = scratch[idx];
      if (has_bias) {
        v = v + bias[c];
      }
      out[ulong(r) * cols_ul + ulong(c)] = v;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

// Tiled kernel (m > 1). One SIMD-group (32 threads) owns a 16 x 32 output tile
// as 2 x 4 simdgroup_float8x8 accumulators.
kernel void matmul_tiled(const device float* a [[buffer(0)]],
                         const device float* w [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         const device float* bias [[buffer(3)]],
                         constant MatmulParams& params [[buffer(4)]],
                         uint2 tgid [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint row0 = tgid.y * 16u;
  const uint col0 = tgid.x * 32u;
  const uint m = params.m;
  const uint k = params.k;
  const uint n = params.n;
  const ulong k_ul = ulong(k);
  const ulong n_ul = ulong(n);
  const bool has_bias = params.has_bias != 0u;

  threadgroup float scratch[64];

  simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const bool full_m = row0 + 16u <= m;
  const bool full_n = col0 + 32u <= n;

  if (full_m && full_n) {
    // Interior tiles take the unguarded fast path for all full 8-wide steps.
    const uint k_full = k & ~7u;
    for (uint i = 0u; i < k_full; i += 8u) {
      simdgroup_float8x8 ma0, ma1;
      simdgroup_float8x8 mw0, mw1, mw2, mw3;
      simdgroup_load(ma0, a + ulong(row0) * k_ul + ulong(i), k_ul);
      simdgroup_load(ma1, a + ulong(row0 + 8u) * k_ul + ulong(i), k_ul);
      const device float* w_base = w + ulong(i) * n_ul + ulong(col0);
      simdgroup_load(mw0, w_base, n_ul);
      simdgroup_load(mw1, w_base + 8u, n_ul);
      simdgroup_load(mw2, w_base + 16u, n_ul);
      simdgroup_load(mw3, w_base + 24u, n_ul);
      simdgroup_multiply_accumulate(c00, ma0, mw0, c00);
      simdgroup_multiply_accumulate(c01, ma0, mw1, c01);
      simdgroup_multiply_accumulate(c02, ma0, mw2, c02);
      simdgroup_multiply_accumulate(c03, ma0, mw3, c03);
      simdgroup_multiply_accumulate(c10, ma1, mw0, c10);
      simdgroup_multiply_accumulate(c11, ma1, mw1, c11);
      simdgroup_multiply_accumulate(c12, ma1, mw2, c12);
      simdgroup_multiply_accumulate(c13, ma1, mw3, c13);
    }
    if (k_full < k) {
      simdgroup_float8x8 ma0, ma1;
      simdgroup_float8x8 mw0, mw1, mw2, mw3;
      load_partial_8x8(ma0, a, row0, k_full, m, k, lane, scratch);
      load_partial_8x8(ma1, a, row0 + 8u, k_full, m, k, lane, scratch);
      load_partial_8x8(mw0, w, k_full, col0, k, n, lane, scratch);
      load_partial_8x8(mw1, w, k_full, col0 + 8u, k, n, lane, scratch);
      load_partial_8x8(mw2, w, k_full, col0 + 16u, k, n, lane, scratch);
      load_partial_8x8(mw3, w, k_full, col0 + 24u, k, n, lane, scratch);
      simdgroup_multiply_accumulate(c00, ma0, mw0, c00);
      simdgroup_multiply_accumulate(c01, ma0, mw1, c01);
      simdgroup_multiply_accumulate(c02, ma0, mw2, c02);
      simdgroup_multiply_accumulate(c03, ma0, mw3, c03);
      simdgroup_multiply_accumulate(c10, ma1, mw0, c10);
      simdgroup_multiply_accumulate(c11, ma1, mw1, c11);
      simdgroup_multiply_accumulate(c12, ma1, mw2, c12);
      simdgroup_multiply_accumulate(c13, ma1, mw3, c13);
    }
  } else {
    for (uint i = 0u; i < k; i += 8u) {
      const bool full_k = i + 8u <= k;
      simdgroup_float8x8 ma0, ma1;
      simdgroup_float8x8 mw0, mw1, mw2, mw3;
      if (full_k && row0 + 8u <= m) {
        simdgroup_load(ma0, a + ulong(row0) * k_ul + ulong(i), k_ul);
      } else {
        load_partial_8x8(ma0, a, row0, i, m, k, lane, scratch);
      }
      if (full_k && row0 + 16u <= m) {
        simdgroup_load(ma1, a + ulong(row0 + 8u) * k_ul + ulong(i), k_ul);
      } else {
        load_partial_8x8(ma1, a, row0 + 8u, i, m, k, lane, scratch);
      }
      if (full_k && col0 + 8u <= n) {
        simdgroup_load(mw0, w + ulong(i) * n_ul + ulong(col0), n_ul);
      } else {
        load_partial_8x8(mw0, w, i, col0, k, n, lane, scratch);
      }
      if (full_k && col0 + 16u <= n) {
        simdgroup_load(mw1, w + ulong(i) * n_ul + ulong(col0 + 8u), n_ul);
      } else {
        load_partial_8x8(mw1, w, i, col0 + 8u, k, n, lane, scratch);
      }
      if (full_k && col0 + 24u <= n) {
        simdgroup_load(mw2, w + ulong(i) * n_ul + ulong(col0 + 16u), n_ul);
      } else {
        load_partial_8x8(mw2, w, i, col0 + 16u, k, n, lane, scratch);
      }
      if (full_k && col0 + 32u <= n) {
        simdgroup_load(mw3, w + ulong(i) * n_ul + ulong(col0 + 24u), n_ul);
      } else {
        load_partial_8x8(mw3, w, i, col0 + 24u, k, n, lane, scratch);
      }
      simdgroup_multiply_accumulate(c00, ma0, mw0, c00);
      simdgroup_multiply_accumulate(c01, ma0, mw1, c01);
      simdgroup_multiply_accumulate(c02, ma0, mw2, c02);
      simdgroup_multiply_accumulate(c03, ma0, mw3, c03);
      simdgroup_multiply_accumulate(c10, ma1, mw0, c10);
      simdgroup_multiply_accumulate(c11, ma1, mw1, c11);
      simdgroup_multiply_accumulate(c12, ma1, mw2, c12);
      simdgroup_multiply_accumulate(c13, ma1, mw3, c13);
    }
  }

  if (full_m && full_n && !has_bias) {
    device float* o0 = out + ulong(row0) * n_ul + ulong(col0);
    device float* o1 = out + ulong(row0 + 8u) * n_ul + ulong(col0);
    simdgroup_store(c00, o0, n_ul);
    simdgroup_store(c01, o0 + 8u, n_ul);
    simdgroup_store(c02, o0 + 16u, n_ul);
    simdgroup_store(c03, o0 + 24u, n_ul);
    simdgroup_store(c10, o1, n_ul);
    simdgroup_store(c11, o1 + 8u, n_ul);
    simdgroup_store(c12, o1 + 16u, n_ul);
    simdgroup_store(c13, o1 + 24u, n_ul);
  } else {
    store_block_8x8(c00, out, bias, has_bias, row0, col0, m, n, lane, scratch);
    store_block_8x8(c01, out, bias, has_bias, row0, col0 + 8u, m, n, lane,
                    scratch);
    store_block_8x8(c02, out, bias, has_bias, row0, col0 + 16u, m, n, lane,
                    scratch);
    store_block_8x8(c03, out, bias, has_bias, row0, col0 + 24u, m, n, lane,
                    scratch);
    store_block_8x8(c10, out, bias, has_bias, row0 + 8u, col0, m, n, lane,
                    scratch);
    store_block_8x8(c11, out, bias, has_bias, row0 + 8u, col0 + 8u, m, n, lane,
                    scratch);
    store_block_8x8(c12, out, bias, has_bias, row0 + 8u, col0 + 16u, m, n, lane,
                    scratch);
    store_block_8x8(c13, out, bias, has_bias, row0 + 8u, col0 + 24u, m, n, lane,
                    scratch);
  }
}
