# ADR 0006: attention composition — head layout, scale, causal mask, staged references

Status: Accepted for M2 implementation (decisions on record 2026-12-22;
review folds incorporated: bob's placement/scratch call, tessa's checkpoint
answer, hugo's interface). Drafted by greg.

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
   softmax instead of a loud NaN — the silent-wrong class.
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
   `out_h = matmul(p, v_h)`.
6. **Placement: models-layer helper taking an `AttentionScratch` struct of
   preallocated, caller-allocated tensors** (`q_s [S,d]`, `k_t [d,S]`,
   `scores [S,S]`, `masked [S,S]`), validated per stage by the helper (shapes,
   dtype, read-only — throws per the out-contract class). Causal pattern,
   head handling and scratch orchestration are architecture, not a core op;
   keeping the helper out of `forge::ops` also keeps checkpoint rows attached
   to ops. The block (F-13) allocates one scratch and reuses it across layers.

## 2. Staged reference protocol

Composed attention is multi-stage, so the reference is **staged exactly as
the kernel runs**. Staged refs are **kernel-following**: each stage's
reference computes from the F32 bits the stage actually consumes — the
kernel's own prior-stage bits, not a parallel F64 chain built from the file
inputs. (A reference chain through F64 stages would reintroduce, at every
boundary, the input-quantization conflation PR #9 eliminated: each row would
silently start measuring upstream rounding instead of its own op.)

**Checkpoint set: `q_s, scores, masked, p, out`**, each scored by its row:

| checkpoint | reference (F64) | row |
|---|---|---|
| `q_s` | `scale(f64(q32), alpha)` | elementwise (scale joins it) |
| `scores` | `matmul(f64(q_s32), f64(k_t32))` | matmul |
| `masked` | `add(f64(scores32), f64(mask32))` | **mask-stage row** (below) |
| `p` | `softmax_f64(f64(masked32))` | masked-softmax declared row |
| `out` | `matmul(f64(p32), f64(v32))` | matmul |

- **Mask-stage row:** under add's undeclared row the `-Inf` content of
  `masked` fires the finiteness guard by design, so `masked` gets its own
  row: elementwise constants (`atol_scale 1e-6`), policy Declared, regime
  "additive -Inf masks" — scoped to this composed checkpoint. Standalone add
  cases keep the undeclared row; declaring add-the-op would wrongly exempt
  every other add case. One additive constexpr entry (ADR 0005 §5
  additive-rows clause).
- **Input-fidelity principle:** every file input needs at least one
  checkpoint whose reference is computed from its bits — q→`q_s`, k→`scores`,
  v→`out`, mask→`masked`. Demonstrated: a kernel that hardcodes its own
  (wrong) mask passes `q_s`, `scores`, `p` and `out` (kernel-following refs
  inherit the kernel's own tensors); only `masked`, anchored to the file's
  mask bits, catches it as an identity mismatch at the mis-masked position.
  `q_s` also bisects scale-vs-matmul failures.
- **Scope guard:** end-to-end drift from an ideal F64 attention is a
  **benchmark number** (I-4 pattern), never a row. The final `out`
  comparison measures only the last matmul; nobody closes that gap by
  loosening rows.
- **Case-design constraint:** pipeline cases carry **standard causal masks
  only — no fully-masked rows**. A fully-masked row passes `p` (declared
  identity) but propagates NaN into `out`, where matmul's undeclared guard
  fails a *correct* pipeline. The fully-masked witness lives in the
  masked-softmax standalone case, where the declared row governs; standard
  causal masks never produce fully-masked rows (row t has t+1 unmasked
  positions).

## 3. Vector cases for the F-11 batch

Pipeline shapes `{H=2, S=4, d=4}` (alpha = 1/2, exact) and `{H=1, S=1, d=4}`
(single allowed element), standard causal mask; `d=2` (alpha = 1/sqrt(2),
non-power-of-two) to exercise the scale rounding; masked positions asserted
exact 0.0. Standalone masked-softmax vectors: partially-masked and
fully-masked-row cases. `-Inf` mask entries are allowed only inside declared
rows.

## 4. Consequences

- `ops::scale` joins the elementwise block of `ops.hpp` and the elementwise
  row's op list (F-11 claim commit).
- The mask-stage row and the masked-softmax declared row enter the fixtures
  table additively, with their vector cases.
- Attention is a models-layer helper with `AttentionScratch`, not a
  `forge::ops` entry.
- `k^T` copy cost is an I-5 measurement target; `matmul_nt` deferred.
- Attention stays composed (no fused attention kernel) until I-5 /
  profiling numbers say otherwise.
