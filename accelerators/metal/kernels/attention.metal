struct AttentionParams {
  uint m;
  uint past;
  uint heads;
  uint kv_heads;
  uint d_head;
  uint num_sg;
};

// Shared by both passes so the score of a position comes from the same
// expression in both.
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

  // Pass 1: the maximum score. A NaN score never compares greater; it reaches
  // the result through pass 2.
  float local_max = -INFINITY;
  for (uint p = sg; p < limit; p += num_sg) {
    const device float* k_ptr = keys + ulong(p) * kv_stride + kv_head_off;
    local_max = max(local_max, attention_score(q_reg, k_ptr, d_head, lane));
  }
  if (lane == 0u) {
    sg_max[sg] = local_max;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float row_max = -INFINITY;
  for (uint s = 0u; s < num_sg; ++s) {
    row_max = max(row_max, sg_max[s]);
  }

  // Pass 2: the sums of exp(score - row_max) and of the weighted values. A NaN
  // score stays NaN; +inf - +inf is NaN as well; both poison this row and head.
  // -inf has weight 0 when there is a finite maximum.
  float acc[8];
  for (uint i = 0u; i < 8u; ++i) {
    acc[i] = 0.0f;
  }
  float local_sum = 0.0f;
  for (uint p = sg; p < limit; p += num_sg) {
    const device float* k_ptr = keys + ulong(p) * kv_stride + kv_head_off;
    const float score = attention_score(q_reg, k_ptr, d_head, lane);
    const float e = exp(score - row_max);
    local_sum += e;
    const device float* v_ptr = values + ulong(p) * kv_stride + kv_head_off;
    uint idx = 0u;
    for (uint j = lane; j < d_head; j += 32u) {
      acc[idx] = fma(e, v_ptr[j], acc[idx]);
      ++idx;
    }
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
    float total_sum = sg_sum[0];
    for (uint s = 1u; s < num_sg; ++s) {
      total_sum += sg_sum[s];
    }
    device float* out_ptr = out + q_base;
    for (uint j = lane; j < d_head; j += 32u) {
      float val = sg_out[j];
      for (uint s = 1u; s < num_sg; ++s) {
        val += sg_out[s * d_head + j];
      }
      out_ptr[j] = val / total_sum;
    }
  }
}
