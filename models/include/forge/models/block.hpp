#pragma once

#include <forge/models/attention.hpp>
#include <forge/ops.hpp>
#include <forge/tensor.hpp>

// Models-layer transformer block (F-13): pre-norm block composed from the M1
// ops and the F-11/F-12 helpers — no fused kernel, no hidden allocation.
// Every buffer is caller-owned: the BlockScratch members and `out`.
//
// Layout: activations are [S, d_model] row-major; projections are computed
// as matmul(x [S, in], w [in, out]) and scattered (zero arithmetic) into the
// head-major [H, S, d_head] layout the attention helper and per-head rope
// slices consume (head slices are then contiguous). Weights are read-only
// [in, out] views (the Phase 3 mmap pattern); their shapes are re-checked
// per call (cheap, O(1)) so a re-bound or remapped member cannot slip past
// the load-time audit — validate_block_weights() is the load-time home for
// the same checks with block: diagnostics.
//
// Block-level prelude (before any stage runs): inputs (x_in, mask, cos, sin),
// geometry (d_model == heads * d_head, d_head even, positive dims), eps
// (finite and positive, checked here so the throw names block:), weights,
// every scratch member against the geometry, and out/scratch disjointness
// from all inputs (weights included) and pairwise among themselves. A
// throwing call leaves out and scratch untouched (out-contract class).
//
// Sequence per call (one layer; call L times with the out->x_in ping-pong
// for L layers — out must be disjoint from x_in). Grouped-query: H query
// heads over KV = kv_heads K/V heads (ADR 0008 §2); the ungrouped overloads
// have KV = H.
//   norm1    = rmsnorm(x_in, eps) (* g1)                [S, d_model]
//   q,k,v    = scatter_headmajor(norm1 @ wq/wk/wv)      [H|KV, S, d_head]
//              (+ bq/bk/bv: one F32 row add after each matmul, ADR 0008 §3)
//   q_rope   = rope(q per head, cos, sin)                [H, S, d_head]
//   k_rope   = rope(k per KV head, cos, sin)
//   attn_out = attention(q_rope, k_rope, v, mask)        [H, S, d_head]
//   attn_merge = scatter_rowmajor(attn_out)             [S, d_model]
//   o_proj   = attn_merge @ wo                           [S, d_model]
//   x_resid  = x_in + o_proj                             [S, d_model]
//   norm2    = rmsnorm(x_resid, eps) (* g2)              [S, d_model]
//   mlp_gate = norm2 @ w_gate; mlp_up = norm2 @ w_up     [S, ffn]
//   mlp_act  = swiglu(mlp_gate, mlp_up)                  [S, ffn]
//   mlp_down = mlp_act @ w_down                          [S, d_model]
//   out      = x_resid + mlp_down                        [S, d_model]
// cos/sin are [S, d_head/2], shared across heads (hugo's F-13 pin).
// Every stage maps to an existing ADR 0003 row; the two scatters are exact
// (zero arithmetic, the k^T copy family). Checkpoints observable after the
// call: norm1, q, k, v, q_rope, k_rope, attn_out, attn_merge, o_proj,
// x_resid (never clobbered), norm2, mlp_gate, mlp_up, mlp_act, mlp_down,
// out, plus the attention internals in attn.{q_s, k_t, scores(=P), masked}
// (the attention internals hold the LAST head only; every head is checked by
// the vector runner's op-level replay, and the pre-bias projection is checked
// there too).
// `proj` is a transient per-projection temp by design (not a checkpoint).

namespace forge::models {

// Read-only weight views, [in, out] for the matmul convention (ADR 0008 §1):
//   wq  [d_model, heads*d_head]      wk/wv [d_model, kv_heads*d_head]
//   wo  [heads*d_head, d_model]      wo consumes the merged attention rows
//   w_gate/w_up  [d_model, ffn]      w_down [ffn, d_model]
// kv_heads == heads is the ungrouped case (every existing caller). With
// d_model == heads*d_head the q/o widths equal d_model.
//
// Optional q/k/v biases (ADR 0008 §3, Qwen2 attention): rank-1 F32 contiguous
// views, bq [heads*d_head], bk/bv [kv_heads*d_head]. Each is independently
// optional: nullptr means no bias for that projection (the default, so every
// bias-free aggregate initialisation compiles unchanged). There is no o_proj
// bias: Qwen2 and the ungrouped block have none. Applied as one F32 add per
// element right after the projection matmul (the matmul's rounding first).
//
// Optional norm gains (ADR 0010, Qwen2RMSNorm): rank-1 F32 contiguous
// [d_model] views, g1 for the norm before attention, g2 for the norm before
// the MLP. nullptr means no gain and leaves every output bit unchanged. Applied
// as one F32 multiply per element right after the rmsnorm, in place, so with a
// gain scratch.norm1 / norm2 hold what the projections consume (gain * norm).
// The un-gained norm is ops::rmsnorm(x_in) resp. ops::rmsnorm(scratch.x_resid);
// neither input is ever overwritten.
struct BlockWeights {
  const Tensor& wq;
  const Tensor& wk;
  const Tensor& wv;
  const Tensor& wo;
  const Tensor& w_gate;
  const Tensor& w_up;
  const Tensor& w_down;
  const Tensor* bq = nullptr;
  const Tensor* bk = nullptr;
  const Tensor* bv = nullptr;
  const Tensor* g1 = nullptr;
  const Tensor* g2 = nullptr;
};

// Dumb data: no methods, no hidden allocation; the caller owns every member.
// RopeScratch builds member-wise (no default constructor) — construct the
// nested member in BlockScratch's own initializer list.
struct BlockScratch {
  AttentionScratch attn;  // q_s [S,dh], k_t [dh,S], scores/masked [S,S]
  ops::RopeScratch rope;  // five [S, d_head/2] members
  Tensor norm1;           // [S, d_model]  F-14 norm-out #1
  Tensor norm2;           // [S, d_model]  F-14 norm-out #2
  Tensor proj;            // [S, d_model]  projection temp (not observable)
  Tensor q;               // [H, S, d_head] head-major projection
  Tensor k;               // [kv_heads, S, d_head]
  Tensor v;               // [kv_heads, S, d_head]
  Tensor q_rope;    // [H, S, d_head] post-rope q (rope out disjoint from its x)
  Tensor k_rope;    // [kv_heads, S, d_head] post-rope k
  Tensor attn_out;  // [H, S, d_head]
  Tensor attn_merge;  // [S, d_model]  merged heads (o-proj input)
  Tensor o_proj;      // [S, d_model]
  Tensor x_resid;     // [S, d_model]  first residual add (never clobbered)
  Tensor mlp_gate;    // [S, ffn]
  Tensor mlp_up;      // [S, ffn]
  Tensor mlp_act;     // [S, ffn]  swiglu output (disjoint from its inputs)
  Tensor mlp_down;    // [S, d_model]
};

// Load-time weight audit: F32, contiguous, exact shapes for the geometry.
// block() re-runs the same checks per call; calling this at load gives the
// failure at the earliest point with block: weights.<name>: diagnostics.
// The 3-argument form is the ungrouped case (kv_dim == d_model).
void validate_block_weights(const BlockWeights& weights, Dim d_model, Dim ffn);
// kv_dim = kv_heads * d_head: the wk/wv column count (ADR 0008 §1).
void validate_block_weights(const BlockWeights& weights, Dim d_model,
                            Dim kv_dim, Dim ffn);

// One pre-norm transformer layer. heads/d_head/ffn/eps are the geometry;
// d_model is x_in's second dim and must equal heads * d_head (d_head even).
// The 11-argument form is the ungrouped case: kv_heads == heads.
void block(const Tensor& x_in, const BlockWeights& weights, const Tensor& cos,
           const Tensor& sin, const Tensor& mask, Dim heads, Dim d_head,
           Dim ffn, float eps, BlockScratch& scratch, Tensor& out);

// Grouped-query form (ADR 0008 §2): kv_heads divides heads; query head h
// reads KV head h / (heads / kv_heads). k, v, k_rope scratch are
// [kv_heads, S, d_head]; the KV tensors are never repeated to `heads`.
void block(const Tensor& x_in, const BlockWeights& weights, const Tensor& cos,
           const Tensor& sin, const Tensor& mask, Dim heads, Dim kv_heads,
           Dim d_head, Dim ffn, float eps, BlockScratch& scratch, Tensor& out);

}  // namespace forge::models
