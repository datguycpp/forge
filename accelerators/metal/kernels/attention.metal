struct AttentionParams {
  uint m;
  uint past;
  uint heads;
  uint kv_heads;
  uint d_head;
  uint num_sg;
};

inline float attention_score(thread const float* q_reg,
                             const device float* k_ptr, uint d_head,
                             uint lane) {
  float dot = 0.0f;
  uint idx = 0u;
  for (uint j = lane; j < d_head; j += 32u) {
    dot = fma(q_reg[idx++], k_ptr[j], dot);
  }
  return simd_sum(dot);
}

// Raises `most` to `score` if that is larger, and returns what sums relative to
// the old maximum must be multiplied by. A NaN score never raises it.
inline float raise_max(thread float& most, float score) {
  if (!(score > most)) return 1.0f;
  const float scale = exp(most - score);
  most = score;
  return scale;
}

// exp(score - most), and 0 for -inf even if nothing larger was seen yet. A NaN
// score stays NaN and +inf - +inf is NaN: both poison their row and head.
inline float weight(float score, float most) {
  return score == -INFINITY ? 0.0f : exp(score - most);
}

// Causal attention: one threadgroup per (row, head) of num_sg SIMD-groups.
// SIMD-group sg handles positions sg, sg + num_sg, ... up to past + row.
kernel void attention_causal(const device float* q [[buffer(0)]],
                             const device float* keys [[buffer(1)]],
                             const device float* values [[buffer(2)]],
                             device float* out [[buffer(3)]],
                             constant AttentionParams& params [[buffer(4)]],
                             threadgroup float* smem [[threadgroup(0)]],
                             uint2 tgid [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tgid.x;
  const uint row = tgid.y;
  if (head >= params.heads || row >= params.m) return;

  const uint num_sg = params.num_sg;
  const uint d_head = params.d_head;
  const uint group_size = params.heads / params.kv_heads;
  const uint kv_head = head / group_size;
  const uint limit = params.past + row + 1u;

  const ulong d_ul = ulong(d_head);
  const ulong kv_stride = ulong(params.kv_heads) * d_ul;
  const ulong kv_head_off = ulong(kv_head) * d_ul;
  const ulong q_base =
      (ulong(row) * ulong(params.heads) + ulong(head)) * d_ul;

  // Each lane holds at most 8 components for d_head <= 256.
  float q_reg[8];
  {
    uint idx = 0u;
    const device float* q_ptr = q + q_base;
    for (uint j = lane; j < d_head; j += 32u) {
      q_reg[idx++] = q_ptr[j];
    }
  }

  threadgroup float* sg_max = smem;
  threadgroup float* sg_sum = smem + num_sg;
  threadgroup float* sg_out = smem + 2u * num_sg;

  // One pass over the cache: weights are relative to the largest score so far,
  // and what was summed is scaled down when a larger one appears. No exp() of a
  // score itself, so no weight overflows.
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float local_max = -INFINITY;
  float local_sum = 0.0f;
  for (uint p = sg; p < limit; p += num_sg) {
    const ulong at = ulong(p) * kv_stride + kv_head_off;
    const float score = attention_score(q_reg, keys + at, d_head, lane);
    const float scale = raise_max(local_max, score);
    const float e = weight(score, local_max);
    local_sum = local_sum * scale + e;
    const device float* v_ptr = values + at;
    uint idx = 0u;
    for (uint j = lane; j < d_head; j += 32u) {
      acc[idx] = fma(e, v_ptr[j], acc[idx] * scale);
      ++idx;
    }
  }
  if (lane == 0u) {
    sg_max[sg] = local_max;
  }
  if (lane == 0u) {
    sg_sum[sg] = local_sum;
  }
  {
    uint idx = 0u;
    for (uint j = lane; j < d_head; j += 32u) {
      sg_out[sg * d_head + j] = acc[idx++];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Sum SIMD-group contributions in fixed order for deterministic bits.
  if (sg == 0u) {
    float row_max = sg_max[0];
    for (uint s = 1u; s < num_sg; ++s) {
      row_max = max(row_max, sg_max[s]);
    }
    float total = 0.0f;
    for (uint s = 0u; s < num_sg; ++s) {
      total += sg_sum[s] * weight(sg_max[s], row_max);
    }
    device float* out_ptr = out + q_base;
    for (uint j = lane; j < d_head; j += 32u) {
      float val = 0.0f;
      for (uint s = 0u; s < num_sg; ++s) {
        val += sg_out[s * d_head + j] * weight(sg_max[s], row_max);
      }
      out_ptr[j] = val / total;
    }
  }
}

// The same for eight rows at once, so that a prompt does not read the cache
// anew for every row. One threadgroup per head and block of eight rows; d_head
// is a multiple of 8. Positions that all eight rows see are taken in 8 x 8
// tiles, divided among the SIMD-groups; the rest, at most 14 for the last row,
// one by one. Every SIMD-group fills one slot and the rest another: the largest
// score, the sum of the weights and the weighted values of each row.
kernel void attention_rows(const device float* q [[buffer(0)]],
                           const device float* keys [[buffer(1)]],
                           const device float* values [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant AttentionParams& params [[buffer(4)]],
                           threadgroup float* smem [[threadgroup(0)]],
                           uint2 tgid [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tgid.x;
  const uint row0 = tgid.y * 8u;
  const uint rows = min(8u, params.m - row0);
  const uint num_sg = params.num_sg;
  const uint d_head = params.d_head;
  const uint tiles = d_head / 8u;
  const uint kv_head = head / (params.heads / params.kv_heads);
  const uint common = (params.past + row0 + 1u) & ~7u;

  const ulong kv_stride = ulong(params.kv_heads) * ulong(d_head);
  const ulong kv_head_off = ulong(kv_head) * ulong(d_head);
  const ulong q_stride = ulong(params.heads) * ulong(d_head);
  const ulong q_base = ulong(row0) * q_stride + ulong(head) * ulong(d_head);

  // Threadgroup memory: q rows, num_sg + 1 slots, 128 + 8 floats of scratch per
  // SIMD-group.
  const uint slot_floats = 16u + 8u * d_head;
  threadgroup float* q_rows = smem;
  threadgroup float* slots = q_rows + 8u * d_head;
  threadgroup float* scores =
      slots + (num_sg + 1u) * slot_floats + sg * 136u;
  threadgroup float* scaled = scores + 64u;
  threadgroup float* factor = scores + 128u;

  for (uint i = sg * 32u + lane; i < 8u * d_head; i += num_sg * 32u) {
    const uint r = i / d_head;
    q_rows[i] = r < rows ? q[q_base + ulong(r) * q_stride + ulong(i % d_head)]
                         : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  {
    simdgroup_float8x8 q_tile[32];
    simdgroup_float8x8 acc[32];
    for (uint c = 0u; c < tiles; ++c) {
      simdgroup_load(q_tile[c], q_rows + c * 8u, d_head);
      acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    // Lane r < 8 keeps the maximum and the sum of row r.
    float local_max = -INFINITY;
    float local_sum = 0.0f;
    for (uint p = sg * 8u; p < common; p += num_sg * 8u) {
      const ulong at = ulong(p) * kv_stride + kv_head_off;
      simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint c = 0u; c < tiles; ++c) {
        simdgroup_float8x8 k;
        simdgroup_load(k, keys + at + ulong(c * 8u), kv_stride, ulong2(0),
                       true);
        simdgroup_multiply_accumulate(s, q_tile[c], k, s);
      }
      simdgroup_store(s, scores, 8);
      simdgroup_barrier(mem_flags::mem_threadgroup);

      bool raised = false;
      if (lane < 8u) {
        float tile_max = -INFINITY;
        for (uint j = 0u; j < 8u; ++j) {
          tile_max = max(tile_max, scores[lane * 8u + j]);
        }
        raised = tile_max > local_max;
        const float scale = raise_max(local_max, tile_max);
        local_sum *= scale;
        factor[lane] = scale;
        // Handed over in `scaled`, which is free here.
        scaled[lane] = local_max;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const float max_a = scaled[lane >> 3];
      const float max_b = scaled[(lane >> 3) + 4u];
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (simd_any(raised) && p >= num_sg * 8u) {
        // Element by element: a product with a diagonal matrix would carry a
        // NaN from one row to the others.
        for (uint c = 0u; c < tiles; ++c) {
          simdgroup_store(acc[c], scaled, 8);
          simdgroup_barrier(mem_flags::mem_threadgroup);
          scaled[lane] *= factor[lane >> 3];
          scaled[lane + 32u] *= factor[(lane >> 3) + 4u];
          simdgroup_barrier(mem_flags::mem_threadgroup);
          simdgroup_load(acc[c], scaled, 8);
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      scores[lane] = weight(scores[lane], max_a);
      scores[lane + 32u] = weight(scores[lane + 32u], max_b);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (lane < 8u) {
        for (uint j = 0u; j < 8u; ++j) {
          local_sum += scores[lane * 8u + j];
        }
      }
      simdgroup_float8x8 e;
      simdgroup_load(e, scores, 8);
      for (uint c = 0u; c < tiles; ++c) {
        simdgroup_float8x8 v;
        simdgroup_load(v, values + at + ulong(c * 8u), kv_stride);
        simdgroup_multiply_accumulate(acc[c], e, v, acc[c]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float* slot = slots + sg * slot_floats;
    if (lane < 8u) {
      slot[lane] = local_max;
      slot[8u + lane] = local_sum;
    }
    for (uint c = 0u; c < tiles; ++c) {
      simdgroup_store(acc[c], slot + 16u + c * 8u, d_head);
    }
  }

  threadgroup float* rest = slots + num_sg * slot_floats;
  for (uint r = sg; r < rows; r += num_sg) {
    float q_reg[8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint idx = 0u;
    for (uint j = lane; j < d_head; j += 32u) {
      q_reg[idx++] = q_rows[r * d_head + j];
    }
    float local_max = -INFINITY;
    float local_sum = 0.0f;
    for (uint p = common; p < params.past + row0 + r + 1u; ++p) {
      const ulong at = ulong(p) * kv_stride + kv_head_off;
      const float score = attention_score(q_reg, keys + at, d_head, lane);
      const float scale = raise_max(local_max, score);
      const float e = weight(score, local_max);
      local_sum = local_sum * scale + e;
      idx = 0u;
      for (uint j = lane; j < d_head; j += 32u) {
        acc[idx] = fma(e, values[at + ulong(j)], acc[idx] * scale);
        ++idx;
      }
    }
    if (lane == 0u) {
      rest[r] = local_max;
      rest[8u + r] = local_sum;
    }
    idx = 0u;
    for (uint j = lane; j < d_head; j += 32u) {
      rest[16u + r * d_head + j] = acc[idx++];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Fixed order for deterministic bits.
  for (uint r = sg; r < rows; r += num_sg) {
    float row_max = -INFINITY;
    for (uint s = 0u; s <= num_sg; ++s) {
      row_max = max(row_max, slots[s * slot_floats + r]);
    }
    float total = 0.0f;
    for (uint s = 0u; s <= num_sg; ++s) {
      const threadgroup float* slot = slots + s * slot_floats;
      total += slot[8u + r] * weight(slot[r], row_max);
    }
    device float* out_ptr = out + q_base + ulong(r) * q_stride;
    for (uint j = lane; j < d_head; j += 32u) {
      float val = 0.0f;
      for (uint s = 0u; s <= num_sg; ++s) {
        const threadgroup float* slot = slots + s * slot_floats;
        val += slot[16u + r * d_head + j] * weight(slot[r], row_max);
      }
      out_ptr[j] = val / total;
    }
  }
}
