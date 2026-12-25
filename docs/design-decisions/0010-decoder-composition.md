# 0010 — Assembled decoder: composition, learned norm gains, token matrix, workspace

Status: accepted (F-16, with the F-14 audit). Extends ADR 0008 (block interface). ADR 0004 stays reserved for backend dispatch.

## 1. F-14: the RMSNorm reuse audit

F-14 expected a no-op. It is not one: **Qwen2's RMSNorm has a learned gain**, and `models::block()` applied none, so it could not run the target.

Read from `transformers/models/qwen2/modeling_qwen2.py` (transformers 5.27.1), `Qwen2RMSNorm`:

```
x        = hidden_states as float32
variance = mean(x^2) over the last dimension
x        = x * rsqrt(variance + eps)
return weight * x (cast back to the input dtype)
```

| Question | Result |
|---|---|
| Gain | `weight`, [d_model], learned: `input_layernorm`, `post_attention_layernorm` and `model.norm` |
| eps | inside the square root, added to the mean; `rms_norm_eps` = 1e-6 at all three sites |
| Order | normalise, then multiply by the gain. FORGE's `ops::rmsnorm` is the same formula as a division by the square root, followed here by the multiply |
| Call sites | pre-norm before attention and before the MLP, residuals add the un-normalised stream; the final norm is applied to the last layer's output before `lm_head`. The block's two sites match; the final one is the decoder's |

Two differences from the reference remain and matter when per-layer outputs are compared with transformers (F-19):

- In a BF16 model `Qwen2RMSNorm` rounds the normalised value to BF16 before the multiply. FORGE is F32 throughout. A float32 reference run avoids this.
- `Qwen2RotaryEmbedding` computes `inv_freq` and the angles in float32. FORGE computes them in F64 and casts (ADR 0005). ADR 0005 measured up to 1.2e-03 between those two routes at position 32k.

## 2. Gains in the block

`BlockWeights` gains two trailing members, `g1` (before attention) and `g2` (before the MLP): optional rank-1 F32 [d_model], following the bias pattern of ADR 0008. They join validation, the overlap checks and `validate_block_weights`. Each is one F32 multiply per element right after the norm; `nullptr` leaves every bit as before.

The multiply is **in place**: `scratch.norm1` / `norm2` hold what the projections consume. The un-gained norm stays observable because it is `ops::rmsnorm` of `x_in` (resp. `scratch.x_resid`), neither of which is overwritten, and rmsnorm gives the same bits on every kernel. A second pair of buffers would have changed `BlockScratch`, which callers build member by member.

## 3. Composition

```
ids -> embedding -> layers x block(g1, g2) -> rmsnorm * final_gain -> logits
```

- Gains are **required** in `DecoderLayerWeights` and for the final norm: forgetting one is the failure F-14 found. A gain-free model passes ones, which changes no bit. q/k/v biases are optional.
- Two activation buffers alternate between layers, since a block's output may not overlap its input.
- `logits` is [n, vocab], 1 <= n <= S, and receives the last n positions; n is read from its shape. All S positions go through every layer and the final norm; only the output projection is restricted. Generation uses n = 1: at S = 2048 and vocab 151936 all rows would be 1.2 GB.
- Observation: an optional callback receives a read-only view of the embedding output, each layer's output and the final norm. It changes no arithmetic; unset it costs a test of an empty `std::function` per stage.
- All checks (config, weights, ids, logits, overlaps) run before anything is written. `logits` is written last, so a throwing observer leaves it untouched too.

## 4. The token matrix

The matrix is held once, as **[d_model, vocab]**. Logits are then `matmul(final [n, d_model], E [d_model, vocab])` with no copy, since matmul needs `b` as contiguous [K, N]. The embedding gathers column `id` of it: d_model reads a stride of vocab floats apart per token. A loader must transpose PyTorch's [vocab, d_model] once. An untied model has the same layout for `embedding` and a separate `head`.

The alternative, two copies, costs 545 MB of F32 at the target's size (151936 x 896). Holding [vocab, d_model] and transposing for the logits would need a transposed matmul that the core does not have. The gather's cost was not measured; it is d_model loads per token, against more than d_model x vocab multiply-adds for one row of logits.

`ops::embed` is not used: it takes a [vocab, d] table and F32 ids. The decoder takes `std::int32_t` ids, checks them against vocab, and copies.

## 5. Workspace

`DecoderWorkspace(config, capacity, allocator)` makes one tensor allocation of `bytes_required(config, capacity)` bytes holding every buffer (activations, mask, RoPE tables, the block scratch), each starting on a 64-byte boundary, with checked size arithmetic. The attention buffers are [S, S], so the size grows with capacity squared.

For a given S the workspace builds exact-shape views and the causal mask, and keeps them until S changes. Building views allocates small tensor metadata on the heap, as `models::block()` does for its name strings; no tensor storage is allocated during a forward.

The RoPE tables are computed once for positions 0 .. capacity-1, in F64 then cast, with the config's base.

## 6. KV cache (Phase 5)

Nothing here fixes positions at 0 except the callers of two buffers. With `past` cached positions: the tables are rows [past, past+S) of the precomputed ones (contiguous; capacity then bounds past+S); the mask becomes [S, past+S]; attention reads K and V of length past+S. The last item changes `models::attention` and `block` (their K/V and mask are [S]-long today). Logits for the last n rows already fit generation. A cancel check between layers is also Phase 5.

## 7. Verification

- `decoder_pipeline` vectors (tied, grouped, biased; and untied, ungrouped) follow ADR 0008 §5: every stage, each gain multiply, the final norm and the logits are scored on carried F32 bits by their own rows; the embedding by the exact `embed` row.
- Composed wiring is bitwise against `tests/models/decoder_reference.hpp`, which writes the pipeline out op by op and calls neither `models::block()` nor `models::attention()`.
- End to end against an F64 run from the ids, under the `decoder_e2e` row (ADR 0003 §2), which states the measurement and its regime.
- The decoder's RoPE tables are compared with the vector file's to within one F32 ulp (ADR 0005 §3).

The files are platform-specific in their F32 mirror bits (NumPy's matmul depends on its BLAS), so regeneration on another machine can change bytes. That was already so for `attention_pipeline_small` and, through NaN sign bits, for three non-finite cases.
