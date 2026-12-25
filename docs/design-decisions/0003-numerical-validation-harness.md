# ADR 0003: Numerical validation harness and tolerance criterion

Status: Accepted for M1 implementation. Criterion revision 1, vector format version 1.

## 1. Preconditions

- M1 is F32-only (ADR 0002 §3). Every tolerance row in this ADR is an F32 row; tolerance lookup is keyed by (op, dtype, reduction-depth class) from day one so later dtypes add rows rather than rewriting the harness.
- All numerical bounds assume IEEE-754 binary32/binary64. This precondition is asserted, not assumed: `forge_platform_test` (PR #2) checks `std::numeric_limits<float/double>::is_iec559`, digits 24/53, and 4/8-byte widths on every CI target. A platform that violates the assumption fails loudly before any tolerance row is exercised.
- References are computed in F64, never F32-PyTorch. Two correct F32 implementations with different summation orders disagree at the same order of magnitude as their distance from the F64 reference (measured on this project: flat rtol=1e-5 between two correct F32 matmuls fails 1.3% of entries at K=1024 and 2.9% at K=16384), so a same-precision reference makes the verdict a coin-flip on kernel internals. The F64 reference is strictly better ground truth.
- Test runtime carries no NumPy and no PyTorch: vectors are hermetic files (§4). NumPy is a pinned, dev-side regeneration dependency only. PyTorch earns its dependency at Phase 3, where model-level forward-pass comparison starts to matter.
- Comparison promotes the kernel's F32 output to F64 *before* comparing. The criterion is never evaluated in F32.

## 2. Tolerance table schema and M1 seed rows

Each row carries: key (op, dtype, reduction-depth class); `atol_scale`; `rtol`; data regime; non-finite policy. Only F32 rows are populated in M1; `rtol = 1e-5` uniform.

| Row | Ops | Reduction class | `atol_scale` | Measured floor vs F64 cast-bit reference | Margin |
|---|---|---|---|---|---|
| elementwise | add, mul, sigmoid, silu, scale | none | 1e-6 | ≤ 8.8e-08 (add 3.9e-08, mul 4.5e-08, sigmoid 8.8e-08, silu 8.8e-08; scale 3.0e-08 — 0 when alpha is dyadic, d = 4^k; d = 128 (alpha = 1/sqrt(128)) is the operative non-dyadic case; single multiply) | ~11x |
| softmax/rmsnorm | softmax, rmsnorm | shallow reduction | 4e-6 | ≤ 4.0e-07 up to depth 16384 (softmax 4.0e-07, rmsnorm 2.9e-07; per depth below) | ~10x |
| matmul | matmul | deep reduction | 2e-5 | ≤ 8e-07 across K=64…16384 for BLAS-order / blocked summation (not FORGE's ascending-k, see below) | 72x → 4.2x fused, 63x → 4.5x multiply-then-add (FORGE kernels, K=64→16384); 3.7x worst observed at K=16384 |

Floors measured in the benign N(0,1) regime against F64 references computed from post-cast F32 input bits (§4). Scale-tied `atol` keeps the bound K-flat for blocked/pairwise summation orders (`max|ref|` grows with the entries; BLAS-order floor flat at ~3e-7…8e-7 across K=64…16384). FORGE's matmul kernels (ADR 0009) all keep one ascending-k accumulator per output element, whose normalized error grows ~√K. Each step is either fused (arm64; x86-64 with AVX2+FMA) or a multiply then an add (other targets), and every kernel reproduces the plain loop with the same rounding bit for bit, so there are two margins, not one per kernel. Measured with `forge_matmul_margin` (`lab/matmul_margin.cpp`: N(0,1) 256×K@K×256 against an F64 reference from the same F32 bits, worst of 8 seeds, Apple M4):

| K | fused error | fused margin | multiply-then-add error | multiply-then-add margin |
|---|---|---|---|---|
| 64 | 3.34e-07 | 72x | 3.87e-07 | 63x |
| 1024 | 1.48e-06 | 17x | 1.48e-06 | 17x |
| 4096 | 2.86e-06 | 8.7x | 3.06e-06 | 9.4x |
| 16384 | 5.53e-06 | 4.2x | 5.42e-06 | 4.5x |

(error = max |d| / max |ref|; margin = the smallest bound / |d| over all elements, rounded down.) **The margin to quote at the validated limit is 3.7x**, the worst value observed anywhere for this summation order: it comes from an independent NumPy multiply-then-add loop, which over its own 8 seeds gives 4.4e-06 … 6.9e-06 (margin 5.7x … 3.7x) at K=16384, and 2.5e-07 … 3.5e-07 at K=64. The tool's table above is the worst of its 8 seeds, not a worst case. The earlier figures for the naive kernel (3.18e-07 → 4.06e-06, margin 85x → 6.1x) were single draws; the K=16384 one is below the whole NumPy range, so it was not typical. No element fails. The matmul row's regime is therefore **K ≤ 16384 (validated)**; by √K extrapolation from 3.7x the margin reaches 1 near K ≈ 2.2×10⁵, far past M1's model dims, but the bound is explicit rather than implicit. Depth-class keys stay in the schema for regimes where scale-tying stops holding. These kernel margins measure FORGE-order headroom; the generator's independent certification mirror (§4) remains the proof that *some* correct F32 implementation satisfies the row — the two claims coexist without contradiction. These rows are sanity bands, not precision meters: logic bugs deviate at O(scale) and miss by orders of magnitude.

`sigmoid`, `silu` and `swiglu` now use FORGE's own exp kernel (ADR 0009 §9). Re-measured with `forge_op_margin` (8 seeds of 2^20 N(0,1) values): sigmoid 8.8e-08, silu 8.8e-08, swiglu 1.08e-07, for the libm loops and the new kernels alike, so the row constants keep the same headroom. (An earlier silu figure, 3.6e-08, came from a smaller sample.)

**Softmax and RMSNorm order (amendment).** Both sums now run in 16 lanes, the same on every architecture, combined by halving (the exact order is in `ops.hpp`); softmax also uses FORGE's exp. Row constants are unchanged. Re-measured with `forge_op_margin` (N(0,1), 2^20 values per seed cut into rows of the given depth, 8 seeds, each row its own scale, Apple M4; fused and multiply-then-add kernels agree to the digits shown), against the earlier one-accumulator loops on the same data:

| depth | softmax error / margin, lanes | one accumulator | rmsnorm error / margin, lanes | one accumulator |
|---|---|---|---|---|
| 64 | 1.81e-07 / 64x | 5.59e-07 / 25x | 1.67e-07 / 81x | 3.16e-07 / 44x |
| 896 | 1.93e-07 / 63x | 2.00e-06 / 7.0x | 1.89e-07 / 74x | 8.53e-07 / 16x |
| 4096 | 2.86e-07 / 49x | 3.36e-06 / 4.1x | 1.86e-07 / 68x | 1.45e-06 / 9.6x |
| 16384 | 3.98e-07 / 34x | 5.80e-06 / 2.4x | 2.84e-07 / 49x | 3.07e-06 / 4.5x |

The lane sums are the more accurate at every depth measured.

**Sampling (additive, ADR 0013 §7).** Filtered probabilities are not a tensor
op and have no row in `tests/fixtures.hpp`. Their bound is element-relative
against an F64 reference, `|got − ref| ≤ 1e-10 · ref + 1e-300`, with the same
set of tokens required. Largest relative difference measured: 3.35e-12.
Existing rows are unchanged.

**Trained-model rows (amendment, F-19, ADR 0014).** Two added rows; no existing row changes, so the criterion revision stays 1. Both apply to one position's vector at a time.

| Row | Compares | Reduction class | `atol_scale` | Largest `atol_scale` needed | Margin |
|---|---|---|---|---|---|
| model_hidden | one position's hidden state at every layer and after the final norm, whole and without its 16 largest \|ref\| channels, against F64 | deep | 5e-4 | 1.74e-4 | 2.9x |
| model_logits | one position's logits against F64 | deep | 2e-4 | 4.32e-5 | 4.6x |
| metal_model_logits | the same on the GPU (F-24), each position as part of a prompt and as a single step | deep | 1e-4 | 1.95e-5 | 5.1x |

`rtol` is 1e-5, the policy undeclared. Regime (validated): Qwen2.5-0.5B-Instruct, nine prompts of 1 to 2048 tokens (3317 positions) and the ten of the review (2012 positions; not run for the Metal row), Apple M4 only. The reference is `tools/reference_qwen2.py`. Trained weights need their own rows: what `decoder_e2e` measured on random weights does not carry over, and per-position scaling with a trimmed second pass is there because a few channels are hundreds of times larger than the rest. ADR 0014 §4 lists what these rows were seen to catch.

Per-op non-finite and regime declarations (populating the row fields):

- **silu — declared.** `silu(+Inf) = +Inf` (identity-comparable in F32 and F64), `silu(−Inf) = NaN` (the −Inf/Inf indeterminate; the F64 reference produces the same NaN), `silu(NaN) = NaN`. The row declares actual naive-kernel behaviour rather than forcing a saturation branch for inputs inference never feeds. Value comparison is regime-bound: valid only while `−x < 88.72` (the F32 `exp` overflow boundary, ln(F32max)). Below it the F32 kernel correctly saturates to −0 while the F64 reference keeps a tiny finite value (at x=−100: kernel −0, ref −3.72e-42, a ~9e4x row failure); the positive extreme is safe (at x=+100 both precisions return exactly x). The regime bound governs **value** comparison only: declared non-finite inputs compare by kind+position identity and are exempt from the bound, while finite inputs beyond the bound remain forbidden — the two row fields interact, not contradict (`ops.hpp` states the same rule; `silu_nonfinite.frgv` is the in-tree witness).
- **sigmoid — undeclared, by record.** Saturates to finite 1/0 for every input including ±Inf, so the undeclared guard (§3) cannot trip on it.
- **add/mul — declared overflow semantics, benign rows stay undeclared.** F32 overflow from finite inputs emits ±Inf per IEEE-754; no benign-regime row reaches it — the regime field bounds the inputs. Extreme-magnitude cases are §7-scoped with their own reference protocol. `scale` is structurally `mul` and carries the same F32 overflow semantics; M2's `alpha = 1/sqrt(d) <= 1` makes overflow unreachable in-regime (`|x*alpha| <= |x|`), and `alpha > 1` or extreme-magnitude cases are §7-scoped with the same protocol.
- **softmax/rmsnorm — undeclared in M1.** Declared non-finite handling (e.g. softmax under −inf masking) is future row material, declared per-op when such a case enters the suite.

Authority split: the constexpr row table in `tests/fixtures.hpp` (§5) is canonical for *enforcement*; this ADR carries the schema and the derivation above. Every row cites its criterion revision; a revision bump forces a regeneration review (§4). The post-F-5 addendum (FORGE's own measured matmul margin) has been folded above; the derivation ends on in-tree kernel numbers, measured and independently reproduced.

**Whole-decoder row (amendment, F-16, ADR 0010).** One added row; no existing row changes, so the criterion revision stays 1 (ADR 0005 §5).

| Row | Compares | Reduction class | `atol_scale` | Worst error observed | Worst margin |
|---|---|---|---|---|---|
| decoder_e2e | the composed F32 decoder's logits, against an F64 run of the whole decoder from the token ids | deep | 2e-5 | 1.65e-06 | 15.7x |

Every other row is applied to one stage fed exact input bits, so none of them sees accumulated error; this one does. The F64 reference takes the F32 weight bits, RoPE table bits, alpha and eps, and does all arithmetic in F64. `rtol` is 1e-5, the policy undeclared.

Regime (validated): random weights with matrices N(0,1)/sqrt(fan_in), token matrix N(0,1), gains 1 + N(0,1)/4, biases N(0,1)/2; at most 24 layers, d_model ≤ 896, S ≤ 256. Trained weights were not measured: a model whose activations are far larger or more ill-conditioned than these needs its own measurement before this row is used for it.

Measured with `tests/models/decoder_e2e_test.cpp` (`FORGE_DECODER_E2E_SEEDS`, `_WIDE`, `_REPORT`) on an Apple M4, with the machine's kernels (NEON and SME2 matmul, fused exp) and again with `matmul_naive` multiply-then-add plus the portable exp kernel, which is the arithmetic of a machine without FMA. error = max |d| / max |ref|; margin = smallest bound / |d|, the worse of the two roundings:

| geometry (S, d, layers, ffn, vocab) | seeds | error | margin |
|---|---|---|---|
| 7, 24, 3, 10, 31 (grouped, biases) | 64 | 4.95e-07 | 42x |
| 7, 12, 2, 14, 23 (untied, ungrouped) | 64 | 9.58e-07 | 22x |
| 24, 128, 6, 256, 200 | 64 | 6.56e-07 | 36x |
| 16, 64, 24, 128, 100 | 64 | 1.30e-06 | 18.9x |
| 256, 64, 4, 128, 128 | 8 | 4.04e-07 | 60x |
| 32, 896, 4, 4864, 512 | 8 | 1.13e-06 | 25x |
| 16, 896, 24, 4864, 512 | 8 | 1.65e-06 | 15.7x |

What this row cannot see. It is an accumulated-error bound, not a check that each constant is right. In an independent review of F-16, these wrong decoders all passed it (margin = bound over error, as above): block eps 1e-5 instead of 1e-6 in one layer (4.98x) or in every layer (1.57x), and RoPE tables computed fully in F32 (19.4x, the same as the correct code). The bitwise checks catch them: the composition tests in `tests/models/decoder_test.cpp` and the composed checks in `tests/models/decoder_vectors_test.cpp`. Passing this row alone is therefore no evidence about eps or the RoPE table contract. (`tests/models/decoder_e2e_test.cpp` does fail when every block uses 10x the configured eps, but through its one geometry with eps 1e-2, not at Qwen2's 1e-6.)

## 3. Criterion

Per-element classification runs before any tolerance math. Both implementations (C++ helper, Python generator) compute identically, in F64:

```text
# empty output: pass vacuously. scale := 0; no max is computed
#   (C++ max_element on an empty range dereferences end(); NumPy raises).

# per-element classification first:
# row undeclared: every ref64[i] and got64[i] must be finite, else FAIL.
#   ref-side non-finite names the generator; got-side names the kernel/op.
# row declared: non-finite values compare by identity — same kind, same
#   position (NaN<->NaN, +Inf<->+Inf, -Inf<->-Inf pass; any finite<->
#   non-finite mismatch fails). Finite elements continue to the criterion;
#   non-finite elements are excluded from scale.

# then the criterion — both sides promoted to F64 first, tie <=, denominator |ref|:
scale = max(|ref64|) over finite elements
atol  = atol_scale · scale
pass  iff every finite-compared element satisfies
        |got64[i] − ref64[i]| ≤ atol + rtol · |ref64[i]|
```

The guard exists because ref-side ±Inf makes `atol` itself infinite and every element pass silently, and ref-side NaN poisons the diagnostic into "tolerance exceeded" when the truth is non-finite input. It is unconditional for undeclared rows, with the diagnostic naming the side.

All-zero reference: `scale = 0`, so `atol = 0` and the criterion reduces to exact-zero. This is the strongest assertion in the suite, for free — unmasked lanes or an uninitialised accumulator fail with zero tolerance budget — and no correct kernel is punished, because exact-zero references arise only from cases exact in both precisions (`add(a, −a)`, `mul(x, 0)`, RMSNorm on zeros). Neither implementation may default `scale` to 1.0.

Failure reports are contract, identical fields from both implementations: op, row + criterion revision, worst element (largest |d| − bound, first index on ties) with |d| and its bound, and first non-finite position with kind and side.

Drift guard: a dyadic sentinel — pure `expect_close` unit test, no vector file. Dyadic refs and power-of-two `atol_scale`/`rtol` make the bound exactly representable in F64; one element exactly at the bound (passes, tie `≤`), one ULP inside, one ULP outside. Any drift between the two implementations — F32 comparison, `|got|` denominator, tie behaviour — flips a verdict. If a future op declares overflow semantics (e.g. exp(89): Inf in F32, finite in F64), that row owns producing its reference under those semantics; no M1 op reaches this from in-regime inputs.

## 4. Hermetic vectors

Layout: `tests/vectors/`, one file per (op, case). The file carries the F32 **input bits themselves** plus F64 reference outputs. The C++ reader never regenerates inputs from the seed — NumPy PCG64 and `std::mt19937_64` are different bitstreams, and distribution algorithms differ; the seed is provenance/audit only, so kernel-vs-reference is the only precision-sensitive channel.

Format v1 (packed sequential encoding, no padding or alignment; all integers explicitly little-endian; strings are u32 length + bytes, no NUL):

| Field | Type | Notes |
|---|---|---|
| magic | 4 bytes `FRGV` | |
| format_version | u32 | = 1 |
| criterion_revision | u32 | = 1 |
| checksum | u64 | FNV-1a 64 (below); zeroed in the hashed image |
| seed | u64 | provenance only |
| generator name, numpy version | len-prefixed strings | regeneration audit |
| op name | len-prefixed string | e.g. `matmul` |
| row name | len-prefixed string | e.g. `elementwise` |
| row dtype code, reduction class | u32, u32 | file codes: 0=F32, 1=F64; class 0=none, 1=shallow, 2=deep |
| n_inputs, n_outputs | u32, u32 | |
| per-tensor blocks (inputs, then references) | — | name (len-prefixed), kind u32 (0=input, 1=reference), dtype code u32, rank u32, sizes u64[rank], strides u64[rank], byte_len u64, payload_offset u64 (absolute from file start) |
| payloads | bytes | concatenated in declared block order; inputs F32 LE, references F64 LE |

Reference protocol (generator): draw, cast to F32 bits, then compute `ref = op(x32.astype(f64))` from the **post-cast** bits — never the pre-cast F64 draws, which would conflate input quantisation with kernel error (~1.7x higher floor on elementwise mul, measured). The generator then re-certifies the row: an independent NumPy F32 mirror of the op must *pass* the row before writing, so an unsatisfiable tolerance fails at generation with the row named.

Checksum: FNV-1a 64 over (header bytes with the 8-byte checksum field zeroed ‖ payloads concatenated in declared block order). Initial value 14695981039346656037, prime 1099511628211, per byte: xor, then multiply, mod 2^64; stored little-endian. This is a consistency seal, not a security boundary — C++ stdlib has no digest function, and bit-identical cross-language implementation matters more than cryptographic strength against the pinned threat model (casual hand-edits; the regeneration-commit diff is the human gate). Cryptographic strength, if ever wanted, is a named-dependency decision recorded separately.

Reader order (normative): (1) magic/format-version/criterion-revision — unknown values are a hard load error naming the file; (2) bounds-check every offset/length against file size, overflow-safe (`offset ≤ size` and `byte_len ≤ size − offset`); (3) checksum — mismatch is a hard error naming the file; (4) span check per tensor: for `numel > 0`, reject `byte_len < elem_size` first, then require `required_elements(sizes, strides) ≤ byte_len / dtype_size(dtype)` (division form — the multiplication itself can overflow `Dim` on a hostile header; `required_elements` is the public `shape.hpp` helper from PR #3); for `numel = 0`, assert shape/dtype only and construct no view — no view over a null buffer is ever built; (5) view construction — inputs as read-only views over the reader-owned backing store (the loaded-file object owns the bytes for the test's lifetime), references as F64 spans. Unknown row tuple is a hard error.

Regenerated references need only be stable *within tolerance*, not bit-exact across F64 backends (measured F64 backend spread ~1e-15 relative — ten orders below the tightest row). Regeneration stays a deliberate, reviewable event; a criterion-revision bump forces one.

## 5. Fixture surface

`tests/fixtures.hpp` (header-only, lands on PR #2's wiring after this ADR merges):

- The §2 tolerance table as constexpr code keyed (op, dtype, reduction class) → (`atol_scale`, `rtol`, regime, non-finite policy), citing criterion revision 1. This table is canonical for enforcement; `expect_close` takes a row, never raw numbers — F-4…F-6 authors select a row, they cannot invent one.
- `expect_close(got, want, row)` implementing §3 (classification, criterion, failure report), reading outputs through the const accessor so it works on read-only tensors.
- Vector loading per §4: file inputs as read-only views, outputs as writable owners. Ops take `const Tensor&`, so inputs never need write access — and a read-only input turns any future const_cast-and-write bug into a loud throw instead of silent corruption. (Implementability already proven: `add(ro_view, b, out)` succeeds in PR #4's suite; inputs may be read-only, `out` may not.)
- Fixed-seed `std::mt19937_64` for directly-constructed cases (sentinel, §7 targeted cases). Seeded generation is never used to reconstruct file inputs.
- One shared fixture convention for all F-4…F-6 test files; no per-file reinvention.

## 6. Out-contract tests

Written against ADR 0002 §6 as amended (rev 2: aliasing forbidden). Assert-throws class:

- wrong-shape `out`; wrong-dtype `out`; non-contiguous `out`; read-only `out`;
- aliased `out` — byte-range overlap with any input throws (distinct handles over one buffer included; input-vs-input overlap is allowed, disjoint halves of one buffer are legal);
- 0-element `out`: shape/dtype match is still asserted exactly even though numel is 0 and `data()` is null — no op may be one dereference away from that pointer. Distinct from §3's vacuous pass, which applies only after a correctly-shaped empty `out` reaches comparison;
- throw-leaves-`out`-unchanged: sentinel bytes survive any throwing call byte-for-byte (validated before any write, ADR 0002 §5).

Kernels and these structural tests proceed immediately; tolerance assertions wait for `fixtures.hpp`.

## 7. Degenerate and special cases

- Empty (0-element) and 1-element shapes for every op; empty-output vacuous pass per §3.
- All-zero references (exact-zero criterion, §3): `add(a, −a)`, `mul(x, 0)`, RMSNorm on a zero input.
- Cancellation-heavy inputs as targeted cases with their own stated reference protocol (post-cast bits, own rows where needed) — never by loosening the benign-regime tolerances in §2.
- silu regime bound (`−x < 88.72`, §2) tested at its positive extreme (exact in both precisions) and just inside the bound; the x=−100 qualitative divergence is documented, not tested as a pass.
- Per-op NaN/±Inf rows per §2 declarations; softmax/RMSNorm under non-finite inputs only via future declared rows.
- Extreme-magnitude add/mul overflow only as §7-scoped cases under their declared semantics (§2), never inside benign vectors.

Versioning: any change to the criterion formula, tie behaviour, denominator, row constants, or non-finite classification bumps `criterion_revision`, amends §2/§3, updates the `fixtures.hpp` table, and forces vector regeneration review. Any layout change bumps `format_version`. Stale vectors fail at load with the file named. Separately from revision bumps: an op implementation whose accumulation order or arithmetic formulation changes re-measures its row margin and amends the §2 derivation, in the same PR that changes the kernel — row constants are unchanged, so no vector regeneration is forced; the re-measure rides the optimization rather than trailing it.
