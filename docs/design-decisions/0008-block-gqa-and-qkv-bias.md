# 0008 — Block interface for grouped-query attention and q/k/v biases

Status: accepted (F-13). Extends ADR 0006 §1 (attention geometry) and the F-13
block composition; ADR 0006 itself is not edited. ADR 0004 stays reserved for
backend dispatch.

## Context

The Phase 3 target is Qwen2.5-0.5B-Instruct. Its attention is grouped-query
(14 query heads over 2 KV heads) and carries biases on q, k and v but not on o.
The F-13 block (commit 6eb1c40) took `wq/wk/wv/wo` as `[d_model, d_model]` with
no bias and a single head count, so it cannot load the target.

ADR 0006 §1 pins the attention inputs as head-major `[H, S, d]` with k and v
sharing q's head count. This ADR keeps the numerics of ADR 0006 §1.2–§1.6
unchanged and extends only the head-count contract of §1 (what k and v may
carry) and adds the block's bias stage.

## 1. Interface

```
struct BlockWeights {
  const Tensor& wq;      // [d_model, heads*d_head]
  const Tensor& wk;      // [d_model, kv_heads*d_head]
  const Tensor& wv;      // [d_model, kv_heads*d_head]
  const Tensor& wo;      // [heads*d_head, d_model]
  const Tensor& w_gate;  // [d_model, ffn]
  const Tensor& w_up;    // [d_model, ffn]
  const Tensor& w_down;  // [ffn, d_model]
  const Tensor* bq = nullptr;  // [heads*d_head]   optional
  const Tensor* bk = nullptr;  // [kv_heads*d_head] optional
  const Tensor* bv = nullptr;  // [kv_heads*d_head] optional
};
void block(x_in, weights, cos, sin, mask, heads, d_head, ffn, eps, scratch, out);  // kv_heads == heads
void block(x_in, weights, cos, sin, mask, heads, kv_heads, d_head, ffn, eps, scratch, out);
void validate_block_weights(weights, d_model, ffn);            // kv_dim == d_model
void validate_block_weights(weights, d_model, kv_dim, ffn);    // kv_dim = kv_heads*d_head
```

- The bias members are trailing and default to `nullptr`, so every existing
  aggregate initialisation keeps compiling.
- Each bias is independently optional. A bias that is present must be rank-1
  F32 contiguous with the exact width; a bias with a wrong width throws
  `block: weights.<name>: shape mismatch`.
- There is no `o` bias: neither Qwen2 nor the ungrouped block has one. Adding
  one later is an additive trailing member.
- The 11-argument `block()` and the 3-argument `validate_block_weights()` mean
  `kv_heads == heads` (resp. `kv_dim == d_model`) and forward to the grouped
  forms. A bias-free `BlockWeights` on those paths is the original behaviour,
  bit for bit.
- `d_model == heads * d_head` stays required (Qwen2.5-0.5B satisfies it:
  896 = 14 × 64). The q and o widths therefore equal `d_model`.

## 2. Grouped-query attention

- Query head `h` reads KV head `h / (heads / kv_heads)`. This matches the
  transformers reference (`repeat_kv` with `n_rep = heads / kv_heads`, so each
  KV head serves a contiguous run of query heads).
- `kv_heads` must be positive and divide `heads` (`block: heads must be a
  multiple of kv_heads`). `attention()` infers the KV count from `k`'s shape
  (`k`, `v`: `[KV, S, d]`, `KV | H`, `v` must match `k`).
- Scratch: `k`, `v`, `k_rope` are `[kv_heads, S, d_head]`; the K/V tensors are
  never physically repeated to `heads`.
- RoPE on `k` runs once per KV head; RoPE on `q` once per query head.
- The k^T copy in `attention()` is redone only when the KV group changes. Heads
  are processed in ascending order and groups are contiguous, so after the call
  `scratch.k_t` holds the last head's KV group's k^T (the last group).
- With `kv_heads == heads` the K/V projections write the same bytes as before
  (the `[S, kv_dim]` projection view covers all of `proj`), so the path is
  bit-identical to 6eb1c40.

## 3. Bias stage

- Where: `matmul(norm1, wq|wk|wv) -> + bias -> scatter to head-major`. The bias
  is one F32 add per element right after the matmul's rounding.
- Why in the models layer: `ops::add` has no broadcasting (ADR 0002 §6, M1), so
  a row-wise add cannot be expressed as a single core op call without an
  expanded bias buffer. The stage is a plain add loop with no multiply, so no
  FMA contraction can cross the matmul boundary (the matmul result is already
  stored in memory).
- No hidden allocation: the projection lands in `scratch.proj` (or its
  `[S, kv_dim]` prefix view for K/V). No new scratch member.
- Validation: biases join the block prelude (shape, dtype, contiguity), the
  disjointness checks against out and every scratch member, and
  `validate_block_weights`. A throwing call leaves out and scratch untouched.
- Verification: the pre-bias projection is observable only inside the block's
  `proj` transient, so the vector runner checks it at the op level (matmul on
  the block's own `norm1`), scored with the matmul row (its own op, ADR 0003).
- Row of the post-bias checkpoint (ADR 0006 §2: each checkpoint is scored by
  the row of its own op). A biased `q`/`k`/`v` is the output of the bias add,
  so the stage-fed check (§5) scores it with the **elementwise** row, from the
  carried F32 pre-bias bits (`ref_add(f64(pre32), f64(bias))`). Unbiased
  `q`/`k`/`v` are matmul outputs and keep the matmul row. Measured worst
  |d|/bound of the stage-fed post-bias q/k/v (block_pipeline_qwen_like, both
  layers): arm64 0.0052, x86_64 (Rosetta) 0.0052. The whole block vector set
  peaks at 0.0107 on arm64 and 0.0112 on x86_64, about 90x inside the bound, so
  the elementwise row stands.

## 4. Target configuration (Qwen2.5-0.5B-Instruct)

Values recorded from the published `config.json`
(https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/main/config.json):

| field | value |
|---|---|
| hidden_size (d_model) | 896 |
| num_attention_heads (heads) | 14 |
| num_key_value_heads (kv_heads) | 2 |
| head_dim (d_head) | 64 (no `head_dim` key; `hidden_size / num_attention_heads` per the modeling code) |
| intermediate_size (ffn) | 4864 |
| num_hidden_layers | 24 |
| rms_norm_eps | 1e-6 |
| rope_theta | 1000000.0 |
| hidden_act | silu |
| max_position_embeddings | 32768 |
| vocab_size | 151936 |
| tie_word_embeddings | true |
| attention_dropout | 0.0 |

Bias presence, from two authoritative sources:

- The published safetensors header
  (`model.safetensors`, read by range request: the header's tensor table, 290
  tensors): `self_attn.q_proj.bias` [896], `k_proj.bias` [128],
  `v_proj.bias` [128] present in all 24 layers; no `self_attn.o_proj.bias`;
  no `mlp.*.bias`. Shapes: `k_proj.weight` [128, 896] = 2 × 64 × 896 (PyTorch
  `[out, in]`; FORGE stores `[in, out]`).
- transformers `modeling_qwen2.py`: `q_proj`, `k_proj`, `v_proj` built with
  `bias=True`; `o_proj`, `gate_proj`, `up_proj`, `down_proj` with `bias=False`;
  `rotate_half` is the half-split pairing (ADR 0005); `scaling = head_dim**-0.5`;
  `num_key_value_groups = num_attention_heads // num_key_value_heads`.

Consequences for the block: `d_model = 896`, `heads = 14`, `kv_heads = 2`,
`d_head = 64`, `kv_dim = 128`, `ffn = 4864`, eps `1e-6`, RoPE base `1e6` (the
table generator takes the base as a parameter; the committed F-10 tables keep
base `1e4`). The vector batch's Qwen-like case uses a small geometry
(heads 6, kv_heads 3, d_head 4, ffn 10) with the target's structure (grouped
K/V, q/k/v biases, eps 1e-6, base 1e6), not the 0.5B dimensions, so the
vector files stay small.

## 5. Vector protocol for block_pipeline

Why the references are carried, not chained. The block vectors' references are
F64 values from the generator's F32 mirror chain (ADR 0006 §2). The matmul row
(ADR 0003) lets a kernel err by 2e-5 of scale, and that error flows into every
later stage. Scored at the tighter rows of those stages, a kernel within its own
rows fails: with matmul outputs perturbed by ±4e-6 of scale, q_rope reached
1.3–1.7×, x_resid 2.3–2.8× and attn_merge 3.5–4.3× over their bounds. Loosening
those rows would hide real errors, so the protocol removes the drift instead.

- Stage-fed values. The generator carries each stage's F32 input bits (the
  mirror values that stage consumes) as file inputs `l{L}.s.<stage>`. A stage's
  reference is the F64 computation of exactly those bits, so it carries no
  upstream error. The runner runs each stage op on the carried bits and scores
  it with that stage's own row (ADR 0006 §2), for every head.
- attn_merge is an exact copy, so its reference is the F64 image of the same F32
  bits: zero error by construction.
- Composed wiring, bitwise. `models::block()` runs for real. Layer 0 takes the
  file's x; layer l takes the previous block's out. Each block checkpoint is
  then recomputed with
  the same ops from the block's own consumed bits, using the file's named
  weights, biases, cos/sin, mask and eps. Every comparison is bitwise, so no
  tolerance is involved. The block's scratch holds only the last head's
  attention, so that head is checked stage by stage (q_s, k^T, masked, P) and
  every head through attn_out.
- Why the composed level does not compare to file references. A block
  checkpoint against a file reference always includes upstream drift, and no
  row bounds that drift without an invented number. The stage-fed level scores
  every stage's value on exact bits, and the composed level checks that the
  block wires those stages correctly.
- Geometry. The qwen-like case is H = 6, KV = 3 (group 2), with S, H, KV, d_head,
  ffn and H/KV pairwise distinct. KV = 3 keeps `h / KV` in range, so a wrong
  group map shows as a value error rather than an out-of-bounds read.
- Acceptance. With matmul outputs perturbed by ±4e-6 of scale (inside the matmul
  row), no block vector and no block bitwise test fails. Each wiring mutation
  is caught by a bitwise difference.
- Known limit. The committed `attention_pipeline_small` (ADR 0006 §1.6) uses the
  same mirror-chain references for its `masked` checkpoint. Under the same
  perturbation it fails at the mask_stage row. That file predates F-13 and stays
  byte-identical here; its stage-fed regeneration is a separate task.

## 6. Compatibility

- Existing call sites compile unchanged, and the ungrouped tests in
  `block_test.cpp` and `attention_test.cpp` keep their original bodies; this
  change only adds grouped and biased cases next to them.
- Bit-identity with 6eb1c40 for `kv_heads == heads` and no bias: a harness
  calling only the legacy API (the 11-argument `block()` and the 6-argument
  `attention()`; six geometries × three seeds × two layers with distinct
  weights, every checkpoint dumped as raw bytes) produces byte-identical output
  from the Release builds of 6eb1c40 and of the F-13 branch.

## 7. Out of scope

- KV cache, incremental decoding and non-causal masks (ADR 0006 scope guard).
- Scaled RoPE variants and sliding-window attention (`use_sliding_window` is
  false in the target).
- Fused or SIMD kernels (later task; the staged rounding contract of this ADR
  applies to whichever kernels replace them).
