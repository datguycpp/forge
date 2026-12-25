// Weight kernels for BF16, Q8 and Q4 (ADR 0018). Concatenated after
// matmul.metal, elementwise.metal and attention.metal so MatmulParams,
// GatherParams, load_partial_8x8 and store_block_8x8 are already in scope.

constant bool kIsQ4 [[function_constant(0)]];

// Expands 4 packed 4-bit two's-complement codes (-8 .. 7) into float4.
inline float4 un4(ushort v) {
  return float4(short4(ushort4(v << 12, v << 8, v << 4, v)) >> 12);
}

// One-row BF16 kernel (m == 1). Matches matmul_one_row with bfloat weights
// widened at load so results match F32 arithmetic.
kernel void matmul_one_row_bf16(const device float* a [[buffer(0)]],
                                const device bfloat* w [[buffer(1)]],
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
    for (uint i = i_begin; i < i_end; ++i) {
      const float xv = a[i];
      const device bfloat* wp = w + ulong(i) * n_ul + ulong(col);
      acc = fma(float4(xv),
                float4(float(wp[0]), float(wp[1]), float(wp[2]), float(wp[3])),
                acc);
    }
  } else if (col < params.n) {
    const uint rem = params.n - col;
    for (uint i = i_begin; i < i_end; ++i) {
      const float xv = a[i];
      const device bfloat* wp = w + ulong(i) * n_ul + ulong(col);
      for (uint j = 0u; j < rem; ++j) {
        acc[j] = fma(xv, float(wp[j]), acc[j]);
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

// One-row Q8/Q4 kernel (m == 1). One threadgroup of 8 SIMD-groups (256 threads)
// owns one panel of 64 outputs; each thread owns 2 outputs and SIMD-group sg
// walks blocks sg, sg + 8, ... .
kernel void matmul_one_row_quant(const device float* a [[buffer(0)]],
                                 const device uchar* w [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 const device float* bias [[buffer(3)]],
                                 constant MatmulParams& params [[buffer(4)]],
                                 uint tgid [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kSimdGroups = 8u;
  constexpr uint kPanelOut = 64u;
  threadgroup float partials[kSimdGroups * kPanelOut];

  const uint blocks = (params.k - 1u) / 32u + 1u;
  const ulong block_bytes = kIsQ4 ? 1152ul : 2176ul;
  const device uchar* base = w + ulong(tgid) * ulong(blocks) * block_bytes;
  const uint c = lane * 2u;

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (uint b = sg; b < blocks; b += kSimdGroups) {
    const uint i0 = b * 32u;
    const device uchar* q = base + ulong(b) * block_bytes;
    const device bfloat* scales = (const device bfloat*)q;

    float s0 = 0.0f;
    float s1 = 0.0f;
    if (i0 + 32u <= params.k) {
      // packed_float4 keeps any 4-byte-aligned offset of `a` valid.
      const device packed_float4* a4 = (const device packed_float4*)(a + i0);
      if (kIsQ4) {
        const device ushort2* u = (const device ushort2*)(q + 128u) + lane;
        for (uint g = 0u; g < 8u; ++g) {
          const float4 xg = float4(a4[g]);
          const ushort2 v = u[g * 32u];
          s0 += dot(un4(v.x), xg);
          s1 += dot(un4(v.y), xg);
        }
      } else {
        const device char4* u = (const device char4*)(q + 128u) + c;
        for (uint g = 0u; g < 8u; ++g) {
          const float4 xg = float4(a4[g]);
          s0 += dot(float4(u[g * 64u]), xg);
          s1 += dot(float4(u[g * 64u + 1u]), xg);
        }
      }
    } else {
      if (kIsQ4) {
        const device ushort2* u = (const device ushort2*)(q + 128u) + lane;
        for (uint g = 0u; g < 8u; ++g) {
          const uint gi = i0 + g * 4u;
          if (gi >= params.k) break;
          float4 xg = float4(0.0f);
          if (gi + 4u <= params.k) {
            xg = float4(*(const device packed_float4*)(a + gi));
          } else {
            const uint rem = params.k - gi;
            for (uint t = 0u; t < rem; ++t) {
              xg[t] = a[gi + t];
            }
          }
          const ushort2 v = u[g * 32u];
          s0 += dot(un4(v.x), xg);
          s1 += dot(un4(v.y), xg);
        }
      } else {
        const device char4* u = (const device char4*)(q + 128u) + c;
        for (uint g = 0u; g < 8u; ++g) {
          const uint gi = i0 + g * 4u;
          if (gi >= params.k) break;
          float4 xg = float4(0.0f);
          if (gi + 4u <= params.k) {
            xg = float4(*(const device packed_float4*)(a + gi));
          } else {
            const uint rem = params.k - gi;
            for (uint t = 0u; t < rem; ++t) {
              xg[t] = a[gi + t];
            }
          }
          s0 += dot(float4(u[g * 64u]), xg);
          s1 += dot(float4(u[g * 64u + 1u]), xg);
        }
      }
    }

    acc0 = fma(s0, float(scales[c]), acc0);
    acc1 = fma(s1, float(scales[c + 1u]), acc1);
  }

  const uint slot = sg * kPanelOut + c;
  partials[slot] = acc0;
  partials[slot + 1u] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    // Fixed-order reduction across SIMD-groups keeps repeated runs bit-exact.
    const uint col = tgid * kPanelOut + c;
    if (col < params.n) {
      float sum0 = partials[c];
      for (uint s = 1u; s < kSimdGroups; ++s) {
        sum0 += partials[s * kPanelOut + c];
      }
      if (params.has_bias != 0u) {
        sum0 = sum0 + bias[col];
      }
      out[col] = sum0;
    }
    if (col + 1u < params.n) {
      float sum1 = partials[c + 1u];
      for (uint s = 1u; s < kSimdGroups; ++s) {
        sum1 += partials[s * kPanelOut + c + 1u];
      }
      if (params.has_bias != 0u) {
        sum1 = sum1 + bias[col + 1u];
      }
      out[col + 1u] = sum1;
    }
  }
}

// Tiled BF16 kernel (m > 1). One SIMD-group owns a 16 x 32 output tile; each
// lane widens its column of the next 8 inputs into w_tile[8][32].
kernel void matmul_tiled_bf16(const device float* a [[buffer(0)]],
                              const device bfloat* w [[buffer(1)]],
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
  threadgroup float w_tile[8][32];

  simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint col = col0 + lane;
  const bool full_m = row0 + 16u <= m;
  const bool full_n = col0 + 32u <= n;

  const device bfloat* wp = w + ulong(col0);
  const device float* a0 = a + ulong(row0) * k_ul;
  const device float* a1 = a0 + 8u * k_ul;
  // Interior tiles and whole steps: no guards.
  const uint k_fast = full_m && full_n ? k & ~7u : 0u;
  for (uint i = 0u; i < k_fast; i += 8u) {
    simdgroup_float8x8 ma0, ma1, mw0, mw1, mw2, mw3;
    simdgroup_load(ma0, a0 + i, k_ul);
    simdgroup_load(ma1, a1 + i, k_ul);
    const device bfloat* p = wp + lane;
    w_tile[0][lane] = float(p[0]);
    w_tile[1][lane] = float(p[n]);
    w_tile[2][lane] = float(p[n_ul * 2u]);
    w_tile[3][lane] = float(p[n_ul * 3u]);
    w_tile[4][lane] = float(p[n_ul * 4u]);
    w_tile[5][lane] = float(p[n_ul * 5u]);
    w_tile[6][lane] = float(p[n_ul * 6u]);
    w_tile[7][lane] = float(p[n_ul * 7u]);
    wp += 8u * n_ul;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(mw0, &w_tile[0][0], 32);
    simdgroup_load(mw1, &w_tile[0][8], 32);
    simdgroup_load(mw2, &w_tile[0][16], 32);
    simdgroup_load(mw3, &w_tile[0][24], 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_multiply_accumulate(c00, ma0, mw0, c00);
    simdgroup_multiply_accumulate(c01, ma0, mw1, c01);
    simdgroup_multiply_accumulate(c02, ma0, mw2, c02);
    simdgroup_multiply_accumulate(c03, ma0, mw3, c03);
    simdgroup_multiply_accumulate(c10, ma1, mw0, c10);
    simdgroup_multiply_accumulate(c11, ma1, mw1, c11);
    simdgroup_multiply_accumulate(c12, ma1, mw2, c12);
    simdgroup_multiply_accumulate(c13, ma1, mw3, c13);
  }
  for (uint i = k_fast; i < k; i += 8u) {
    const bool full_k = i + 8u <= k;
    simdgroup_float8x8 ma0, ma1;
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

    if (full_n && full_k) {
      const device bfloat* p = wp + lane;
      w_tile[0][lane] = float(p[0]);
      w_tile[1][lane] = float(p[n]);
      w_tile[2][lane] = float(p[n_ul * 2u]);
      w_tile[3][lane] = float(p[n_ul * 3u]);
      w_tile[4][lane] = float(p[n_ul * 4u]);
      w_tile[5][lane] = float(p[n_ul * 5u]);
      w_tile[6][lane] = float(p[n_ul * 6u]);
      w_tile[7][lane] = float(p[n_ul * 7u]);
    } else {
      const uint rem = col < n ? min(k - i, 8u) : 0u;
      for (uint r = 0u; r < rem; ++r) {
        w_tile[r][lane] = float(wp[ulong(r) * n_ul + ulong(lane)]);
      }
      for (uint r = rem; r < 8u; ++r) {
        w_tile[r][lane] = 0.0f;
      }
    }
    wp += 8u * n_ul;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mw0, mw1, mw2, mw3;
    simdgroup_load(mw0, &w_tile[0][0], 32);
    simdgroup_load(mw1, &w_tile[0][8], 32);
    simdgroup_load(mw2, &w_tile[0][16], 32);
    simdgroup_load(mw3, &w_tile[0][24], 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_multiply_accumulate(c00, ma0, mw0, c00);
    simdgroup_multiply_accumulate(c01, ma0, mw1, c01);
    simdgroup_multiply_accumulate(c02, ma0, mw2, c02);
    simdgroup_multiply_accumulate(c03, ma0, mw3, c03);
    simdgroup_multiply_accumulate(c10, ma1, mw0, c10);
    simdgroup_multiply_accumulate(c11, ma1, mw1, c11);
    simdgroup_multiply_accumulate(c12, ma1, mw2, c12);
    simdgroup_multiply_accumulate(c13, ma1, mw3, c13);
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

// Tiled Q8/Q4 kernel (m > 1). One SIMD-group owns a 16 x 32 output tile; each
// lane dequantizes its column of the next 8 inputs into w_tile[8][32].
kernel void matmul_tiled_quant(const device float* a [[buffer(0)]],
                               const device uchar* w [[buffer(1)]],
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

  const uint panel = tgid.x >> 1;
  const uint o_local = (tgid.x & 1u) * 32u + lane;
  const uint col = col0 + lane;
  const uint blocks = (k - 1u) / 32u + 1u;
  const ulong block_bytes = kIsQ4 ? 1152ul : 2176ul;
  const device uchar* panel_base =
      w + ulong(panel) * ulong(blocks) * block_bytes;

  threadgroup float scratch[64];
  threadgroup float w_tile[8][32];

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

  const device float* a0 = a + ulong(row0) * k_ul;
  const device float* a1 = a0 + 8u * k_ul;
  // Interior tiles and whole steps: no guards.
  const uint k_fast = full_m && full_n ? k & ~7u : 0u;
  for (uint i = 0u; i < k_fast; i += 8u) {
    simdgroup_float8x8 ma0, ma1, mw0, mw1, mw2, mw3;
    simdgroup_load(ma0, a0 + i, k_ul);
    simdgroup_load(ma1, a1 + i, k_ul);
    const device uchar* block = panel_base + ulong(i >> 5) * block_bytes;
    const float scale = float(((const device bfloat*)block)[o_local]);
    const uint g = ((i & 31u) >> 2) * 64u + o_local;
    float4 w0, w1;
    if (kIsQ4) {
      const device ushort* u = (const device ushort*)(block + 128u);
      w0 = un4(u[g]) * scale;
      w1 = un4(u[g + 64u]) * scale;
    } else {
      const device char4* u = (const device char4*)(block + 128u);
      w0 = float4(u[g]) * scale;
      w1 = float4(u[g + 64u]) * scale;
    }
    w_tile[0][lane] = w0.x;
    w_tile[1][lane] = w0.y;
    w_tile[2][lane] = w0.z;
    w_tile[3][lane] = w0.w;
    w_tile[4][lane] = w1.x;
    w_tile[5][lane] = w1.y;
    w_tile[6][lane] = w1.z;
    w_tile[7][lane] = w1.w;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(mw0, &w_tile[0][0], 32);
    simdgroup_load(mw1, &w_tile[0][8], 32);
    simdgroup_load(mw2, &w_tile[0][16], 32);
    simdgroup_load(mw3, &w_tile[0][24], 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_multiply_accumulate(c00, ma0, mw0, c00);
    simdgroup_multiply_accumulate(c01, ma0, mw1, c01);
    simdgroup_multiply_accumulate(c02, ma0, mw2, c02);
    simdgroup_multiply_accumulate(c03, ma0, mw3, c03);
    simdgroup_multiply_accumulate(c10, ma1, mw0, c10);
    simdgroup_multiply_accumulate(c11, ma1, mw1, c11);
    simdgroup_multiply_accumulate(c12, ma1, mw2, c12);
    simdgroup_multiply_accumulate(c13, ma1, mw3, c13);
  }
  for (uint i = k_fast; i < k; i += 8u) {
    const bool full_k = i + 8u <= k;
    simdgroup_float8x8 ma0, ma1;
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

    if (col < n) {
      const uint b = i >> 5;
      const uint g0 = (i & 31u) >> 2;
      const device uchar* q = panel_base + ulong(b) * block_bytes;
      const float sc = float(((const device bfloat*)q)[o_local]);
      float4 w0;
      float4 w1;
      if (kIsQ4) {
        const device ushort* u = (const device ushort*)(q + 128u) + o_local;
        w0 = un4(u[g0 * 64u]) * sc;
        w1 = un4(u[(g0 + 1u) * 64u]) * sc;
      } else {
        const device char4* u = (const device char4*)(q + 128u) + o_local;
        w0 = float4(u[g0 * 64u]) * sc;
        w1 = float4(u[(g0 + 1u) * 64u]) * sc;
      }
      if (full_k) {
        w_tile[0][lane] = w0.x;
        w_tile[1][lane] = w0.y;
        w_tile[2][lane] = w0.z;
        w_tile[3][lane] = w0.w;
        w_tile[4][lane] = w1.x;
        w_tile[5][lane] = w1.y;
        w_tile[6][lane] = w1.z;
        w_tile[7][lane] = w1.w;
      } else {
        const uint rem = k - i;
        w_tile[0][lane] = 0u < rem ? w0.x : 0.0f;
        w_tile[1][lane] = 1u < rem ? w0.y : 0.0f;
        w_tile[2][lane] = 2u < rem ? w0.z : 0.0f;
        w_tile[3][lane] = 3u < rem ? w0.w : 0.0f;
        w_tile[4][lane] = 4u < rem ? w1.x : 0.0f;
        w_tile[5][lane] = 5u < rem ? w1.y : 0.0f;
        w_tile[6][lane] = 6u < rem ? w1.z : 0.0f;
        w_tile[7][lane] = 7u < rem ? w1.w : 0.0f;
      }
    } else {
      for (uint r = 0u; r < 8u; ++r) {
        w_tile[r][lane] = 0.0f;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mw0, mw1, mw2, mw3;
    simdgroup_load(mw0, &w_tile[0][0], 32);
    simdgroup_load(mw1, &w_tile[0][8], 32);
    simdgroup_load(mw2, &w_tile[0][16], 32);
    simdgroup_load(mw3, &w_tile[0][24], 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_multiply_accumulate(c00, ma0, mw0, c00);
    simdgroup_multiply_accumulate(c01, ma0, mw1, c01);
    simdgroup_multiply_accumulate(c02, ma0, mw2, c02);
    simdgroup_multiply_accumulate(c03, ma0, mw3, c03);
    simdgroup_multiply_accumulate(c10, ma1, mw0, c10);
    simdgroup_multiply_accumulate(c11, ma1, mw1, c11);
    simdgroup_multiply_accumulate(c12, ma1, mw2, c12);
    simdgroup_multiply_accumulate(c13, ma1, mw3, c13);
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

// out[i, j] = float(table[j, ids[i]]) with BF16 table [d, vocab].
kernel void gather_rows_bf16(const device bfloat* table [[buffer(0)]],
                             const device uint* ids [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant GatherParams& params [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x;
  const uint i = gid.y;
  if (i >= params.m || j >= params.d) return;
  const ulong id = ulong(ids[i]);
  out[ulong(i) * ulong(params.d) + ulong(j)] =
      float(table[ulong(j) * ulong(params.vocab) + id]);
}

// out[i, j] = table[j, ids[i]] with Q8/Q4 table [d, vocab].
kernel void gather_rows_quant(const device uchar* table [[buffer(0)]],
                              const device uint* ids [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant GatherParams& params [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x;
  const uint i = gid.y;
  if (i >= params.m || j >= params.d) return;

  const uint o = ids[i];
  const uint panel = o >> 6;
  const uint o_local = o & 63u;
  const uint b = j >> 5;
  const uint g = (j & 31u) >> 2;
  const uint k_in = j & 3u;

  const uint blocks = (params.d - 1u) / 32u + 1u;
  const ulong block_bytes = kIsQ4 ? 1152ul : 2176ul;
  const device uchar* blk =
      table + (ulong(panel) * ulong(blocks) + ulong(b)) * block_bytes;
  const float scale = float(((const device bfloat*)blk)[o_local]);

  float code;
  if (kIsQ4) {
    const uchar byte_val =
        (blk + 128u + ulong(g) * 128ul)[o_local * 2u + (k_in >> 1)];
    const uint shift = (k_in & 1u) * 4u;
    code = float(int(char(uchar(byte_val << (4u - shift)))) >> 4);
  } else {
    code = float(
        ((const device char*)(blk + 128u + ulong(g) * 256ul))[o_local * 4u +
                                                              k_in]);
  }
  out[ulong(i) * ulong(params.d) + ulong(j)] = code * scale;
}
