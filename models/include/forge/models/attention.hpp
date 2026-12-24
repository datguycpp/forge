#pragma once

#include <forge/tensor.hpp>

// Models-layer causal self-attention (F-11, ADR 0006 pin).
//
// The helper composes the M1 ops in ADR 0006 §1.5's pinned order — no fused
// kernel, no hidden allocation: every buffer is caller-owned (the
// AttentionScratch members and `out`; per ADR 0002 §6 the helper itself
// allocates nothing). Placement is the models layer (ADR 0006 §1.6): causal
// pattern, head layout and scratch orchestration are architecture; the core
// keeps single-op primitives.
//
// Consumer contract (F-13 block / F-14 audit):
//   - AttentionScratch owns ONLY attention-stage buffers. The block's own
//     scratch (two [S, d] norm-out buffers, projections, residual, SwiGLU
//     intermediates) lives in a BlockScratch that contains this struct.
//   - Allocate once per forward pass; the layer loop reuses the same
//     AttentionScratch (same H, S, d every layer). Every call validates its
//     members and inputs before any write (throw leaves out and scratch
//     untouched — the out-contract class).
//   - Weights are not this helper's business: q/k/v/mask arrive as read-only
//     views validated at load by the caller; per-call validation covers the
//     activations and scratch only.

namespace forge::models {

// Attention-stage scratch (ADR 0006 §1.6, pinned shapes for one forward):
//   q_s    [S, d]  ops::scale(q_h, alpha) — the scale folded into q
//   k_t    [d, S]  contiguous k^T copy per head (the explicit transpose)
//   scores [S, S]  QK^T; the softmax output P reuses this buffer in place
//   masked [S, S]  scores + mask (additive causal mask, 0 / -inf)
// Dumb data: no methods, no hidden allocation; the caller owns every member.
struct AttentionScratch {
  Tensor q_s;
  Tensor k_t;
  Tensor scores;
  Tensor masked;
};

// Causal self-attention over head-major tensors (ADR 0006 §1; grouped-query
// extension ADR 0008 §2):
//   - q, out: contiguous F32, shape [H, S, d]; out writable;
//   - k, v: contiguous F32, shape [KV, S, d] with KV > 0 and KV dividing H;
//     query head h reads KV head h / (H / KV). KV == H is ungrouped. The KV
//     count is inferred from k's shape and must match v's;
//   - mask: contiguous F32 [S, S], additive causal (0 allowed, -inf masked),
//     shared across heads; -Inf entries are legal only here (the mask-stage
//     row and the masked-softmax declared row cover them);
//   - scratch: exact shapes above, contiguous F32, writable, disjoint from
//     inputs and out (all validated before any write);
//   - alpha = 1.0f / sqrt(float(d)) computed once (sqrt is IEEE
//     exactly-rounded, so the F32 value is deterministic; the ADR 0003
//     reference promotes that F32 value — ADR 0006 §1.2).
// After the call, scratch holds the staged checkpoints: q_s, k_t, masked,
// and scores = P (the softmax result; the pre-softmax scores are the matmul
// stage's own output and are observable by composing ops directly).
void attention(const Tensor& q, const Tensor& k, const Tensor& v,
               const Tensor& mask, AttentionScratch& scratch, Tensor& out);

}  // namespace forge::models
