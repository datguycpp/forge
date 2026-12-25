struct GatherParams {
  uint m;
  uint d;
  uint vocab;
};

struct NormParams {
  uint m;
  uint d;
  float eps;
};

struct RopeParams {
  uint m;
  uint heads;
  uint half_d;
  uint first;
  float scale;
};

// out[i, j] = table[j, ids[i]] with table [d, vocab] and out [m, d].
kernel void gather_rows(const device float* table [[buffer(0)]],
                        const device uint* ids [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant GatherParams& params [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint j = gid.x;
  const uint i = gid.y;
  if (i >= params.m || j >= params.d) return;
  const ulong id = ulong(ids[i]);
  out[ulong(i) * ulong(params.d) + ulong(j)] =
      table[ulong(j) * ulong(params.vocab) + id];
}

// One threadgroup of one SIMD-group (32 threads) per row of [m, d].
kernel void norm_rows(const device float* x [[buffer(0)]],
                      const device float* gain [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant NormParams& params [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  if (row >= params.m) return;
  const ulong row_off = ulong(row) * ulong(params.d);
  const device float* x_row = x + row_off;
  device float* out_row = out + row_off;

  float acc = 0.0f;
  for (uint j = lane; j < params.d; j += 32u) {
    const float v = x_row[j];
    acc = fma(v, v, acc);
  }
  const float sum = simd_sum(acc);
  // Keep steps separate so safe-mode contraction cannot fuse sum * inv_d + eps.
  const float inv_d = 1.0f / float(params.d);
  const float mean_sq = sum * inv_d;
  const float denom = sqrt(mean_sq + params.eps);

  for (uint j = lane; j < params.d; j += 32u) {
    const float normed = x_row[j] / denom;
    out_row[j] = normed * gain[j];
  }
}

// In-place half-split RoPE on x [m, heads, 2 * half].
kernel void rope_inplace(device float* x [[buffer(0)]],
                         const device float* cos_tbl [[buffer(1)]],
                         const device float* sin_tbl [[buffer(2)]],
                         constant RopeParams& params [[buffer(3)]],
                         uint3 gid [[thread_position_in_grid]]) {
  const uint j = gid.x;
  const uint head = gid.y;
  const uint row = gid.z;
  if (j >= params.half_d || head >= params.heads || row >= params.m) return;

  const ulong half_ul = ulong(params.half_d);
  const ulong x_base =
      (ulong(row) * ulong(params.heads) + ulong(head)) * half_ul * 2ul;
  const ulong tbl_off = (ulong(params.first) + ulong(row)) * half_ul + ulong(j);

  // Read both halves before writing either so the in-place update is exact.
  const float x1 = x[x_base + ulong(j)];
  const float x2 = x[x_base + half_ul + ulong(j)];
  const float c = cos_tbl[tbl_off];
  const float s = sin_tbl[tbl_off];

  const float x1c = x1 * c;
  const float x2s = x2 * s;
  const float x2c = x2 * c;
  const float x1s = x1 * s;
  const float y1 = (x1c - x2s) * params.scale;
  const float y2 = (x2c + x1s) * params.scale;

  x[x_base + ulong(j)] = y1;
  x[x_base + half_ul + ulong(j)] = y2;
}

// out[i] = (gate[i] * (1 / (1 + exp(-gate[i])))) * up[i], evaluated left to
// right.
kernel void swiglu_elements(const device float* gate [[buffer(0)]],
                            const device float* up [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            constant uint& n [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  const float g = gate[i];
  const float sigmoid = 1.0f / (1.0f + exp(-g));
  const float silu = g * sigmoid;
  out[i] = silu * up[i];
}

// a[i] += b[i]
kernel void add_inplace(device float* a [[buffer(0)]],
                        const device float* b [[buffer(1)]],
                        constant uint& n [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
  if (i >= n) return;
  a[i] = a[i] + b[i];
}
