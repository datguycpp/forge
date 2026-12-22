# ADR 0006: attention composition — head layout, scale, causal mask, staged references

Status: proposed (draft for review — the F-11 pre-kernel pin; drafted by greg
from the room decisions of 2026-12-22; author gates: tessa (rows and staged
reference protocol), hugo (interface and scratch), bob (placement)).

Like ADR 0005 for RoPE, this pin fixes the layout, the composition order and
the reference protocol before the first attention code exists, so the first
implementation is validated against an agreed contract rather than defining
one. It changes no ADR 0002/0003 rule; it applies them.

## 1. Decisions

1. **Head-major layout `[H, S, d]` for q, k, v and out.** Verified against
   `Tensor::is_contiguous()` on the built library: the head slice of `[H, S,
   d]` (`{S, d}` strides `{d, 1}`) is contiguous; the head slice of `[S, H,
   d]` (`{S, d}` strides `{H*d, 1}`) is not, and would throw from
   `ops_util`. Head-major makes every head's slice a zero-copy contiguous
   input for the M1 kernels; the block-level projections (F-13) own whatever
   layout transform they need to produce `[H, S, d]`.
2. **Scale: new `ops::scale(x, alpha, out)`, applied to q before `Q K^T`.**
   `alpha` is an F32 scalar at the op boundary and the F64 reference computes
   from its cast bits (the rmsnorm-eps precedent; vectors carry it as a
   rank-0 block). `scale` joins the elementwise row (tessa: single-multiply
   rounding, ~20x inside the 1e-6 row; extending a row's op list is
   additive, not a revision bump). Placement: folded into q (`[S, d]` pass)
   rather than post-matmul on scores (`[S, S]` pass) — same arithmetic, one
   pass over the smaller tensor; the mirror order is
   `scores = matmul(scale(q, alpha), k_t)`. `alpha = 1.0f / sqrt(float(d))`,
   computed once; `sqrt` is IEEE-exactly-rounded so the F32 value is
   deterministic, and the reference promotes that F32 value.
3. **Causal mask: additive `-Inf`, declared masked-softmax row.** The mask is
   a constant `[S, S]` F32 tensor (0 allowed, `-Inf` masked) built once and
   shared; application is `ops::add(scores, mask, masked)` — no mask op.
   The softmax row is extended to a **declared** row (policy Declared,
   softmax constants `atol_scale 4e-6`): masked positions are exactly 0.0 in
   both precises (zero tolerance budget); a fully-masked row goes all-NaN
   (identity-compared, loud). The finite-mask alternative is rejected on
   tessa's measurement: at -1e9 the F32 ulp is ~64, real score deltas 0..3
   collapse to equal, and a fully-masked row yields a plausible uniform
   softmax instead of a loud NaN — the silent-wrong class. Vector cases:
   partially-masked + fully-masked-row.
4. **Transpose: explicit `.contiguous()` copy of `k^T` per head.** The
   transposed view (`{d, S}` strides `{1, d}`) is non-contiguous (verified:
   `is_contiguous() == 0`), so `k^T.contiguous()` materialises a `[d, S]`
   copy per head per layer. This is the first transposed-view pressure on
   ADR 0002 §2 and the first thing I-5 measures; a `matmul_nt` variant is the
   candidate if the copy dominates — not built speculatively.
5. **Composed-first, explicit scratch (ADR 0002 §6, no hidden allocations).**
   Per head, with `q_h, k_h, v_h, out_h` the contiguous `[S, d]` head slices:
   `q_s = scale(q_h, alpha)` · `k_t = contiguous(transpose(k_h))` ·
   `scores = matmul(q_s, k_t)` · `masked = add(scores, mask)` ·
   `p = softmax(masked)` (reuses the `scores` buffer as output) ·
   `out_h = matmul(p, v_h)`. Scratch (`q_s [S,d]`, `k_t [d,S]`, `scores
   [S,S]`, `masked [S,S]`) is owned by the caller and passed in — the block
   or runtime allocates it once and reuses it across heads and layers.
   *Open for review:* whether this lives as `forge::ops::attention` or as a
   models-layer helper taking the scratch; recommendation is the models
   layer (causal pattern + heads are architecture, not a core op).

## 2. Staged reference protocol (the criterion question)

Composed attention is multi-stage, so the reference is **staged exactly as
the kernel runs**, not an ideal F64 attention chain: each stage's reference
is computed from the F32 bits its inputs actually carry (ADR 0003's
F64-from-post-cast-bits rule applied per stage), and each checkpoint is
compared with the row of the op that produced it:

- `scores`: `matmul(f64(q_s32), f64(k_t32))` — matmul row;
- `p`: `softmax_f64(f64(masked32))` — masked-softmax declared row (masked
  entries exact 0, fully-masked row all-NaN identity);
- `out`: `matmul(f64(p32), f64(v32))` — matmul row.

The end-to-end `out` reference is the last stage of that staged chain, not a
full-F64 recomputation (which would differ in the last ulps and fail every
correct kernel). *Open for tessa:* confirm the staged protocol and the
checkpoint set (scores, p, out; whether `q_s` and `masked` are also
vector-compared).

## 3. Vector cases for the F-11 batch

Shapes `{H=2, S=4, d=4}` (alpha = 1/2, exact) and `{H=1, S=1, d=4}`
(single allowed element); a partially-masked case and a fully-masked-row
case; `d=2` (alpha = 1/sqrt(2), non-power-of-two) to exercise the scale
rounding; masked positions asserted exact 0.0; `-Inf` mask entries allowed
only inside the declared masked-softmax row.

## 4. Consequences

- `ops::scale` joins the elementwise block of `ops.hpp` and the elementwise
  row's op list (F-11 claim commit).
- The masked-softmax declared row + its vector cases enter the fixtures
  table additively (ADR 0003's versioning: adding a row is additive, not a
  criterion-revision bump — per tessa's #13 wording).
- `k^T` copy cost is an I-5 measurement target; `matmul_nt` deferred.
- Attention stays composed (no fused attention kernel) until I-5 /
  profiling numbers say otherwise.
