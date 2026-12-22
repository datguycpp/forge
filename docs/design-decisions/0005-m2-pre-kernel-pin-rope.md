# ADR 0005: M2 pre-kernel pin — RoPE layout, boundary, and table contract

Status: Accepted for M2 implementation (decisions on record 2026-12-22, all
citing measurements; this ADR is the contract text). Drafted by bob from the
room decisions; author gates: walter (pairing/mirror), tessa (row class and
table predicate), hugo (op boundary and signature), greg (review as usual).

This pin exists for the reason softmax's max-shift did: these decisions fix
the reference mirror's op order and the tolerance row before a kernel is
written, so the first implementation is validated against an agreed protocol
instead of introducing one.

## 1. Decisions

1. **Pairing layout: half-split (rotate-half).** The first and second halves
   of each row are contiguous slice views, so the composed rotation runs on
   existing M1 contiguous-only kernels either as a per-row loop over
   contiguous row-half views (zero copies) or as whole-tensor half views
   behind two explicit `.contiguous()` copies — the whole-tensor views alone
   are *not* contiguous (verified on the built library: `{S,d/2}` strides
   `{d,1}` fails `is_contiguous()`). M2's first pass chooses the copy path
   (hugo's call: the copies move S·d elements total, and the deliberate copy
   gives I-5 its clean first pressure datapoint); per-row is a measured
   amendment later if instrumentation says so. Interleaved adjacent pairs
   would require stride-2 views, which the M1 contiguous contract rejects in
   either form — dragging the contiguous-only revisit question into M2
   before any measurement exists. Target-model compat agrees: Qwen2.5 uses
   rotate-half. The interleaved/contiguous asymmetry is recorded as input in
   walter's research note (§ pairing).
2. **Op boundary: rotation-only.** `rope` consumes precomputed cos/sin tables
   as ordinary input tensors; position ids and frequency computation live
   outside the op. Measured basis (tessa, base 10000, rot_dim 64, F64
   from post-cast-bits references): rotation-only is elementwise-class and
   **position-flat** (~5.4e-08…8.2e-08 across pos_max 256…32768, ~15× margin
   at elementwise constants), while freq-inclusive is a **position-linear**
   channel (~8.9e-06 → 1.2e-03) whose driver is `pos·theta` rounding in F32
   itself — structural, not fixable by a careful kernel, and expressible only
   via a position-scaled tolerance mechanism the schema deliberately does not
   have, or a max-position regime bound plus per-position-class rows. The
   silu −88.72 lesson applies: state where F32 and F64 diverge before the
   first kernel, not after a CI red.
3. **Application form: composed-first.** The rotation is built from existing
   ops (mul/add on the two half views); a dedicated fused kernel is not
   written unless the contiguous-pressure instrumentation (I-5) later
   provides measured evidence. Matches §6 convention (preallocated `out`,
   no hidden allocations) and the M1 evidence discipline.
4. **Table-generation contract: F64-compute-then-cast.** cos/sin tables are
   computed in F64 and cast to F32 bits once at generation; the same contract
   binds the Phase 3 runtime's table builder. Measured basis: residual
   F64-compute-then-cast table error ≤ 6e-08 against mathematical trig at any
   position, vs an in-op `sinf/cosf`/`powf` channel of up to 1.2e-03 at 32k.

## 2. The RoPE tolerance row (hugo's derivation, tessa's constants)

RoPE gets **its own row, not a reuse of `elementwise`** (row-not-reuse
applies regardless of boundary — but here the boundary choice makes the row
cheap). Derivation: rotation arithmetic on F32 table bits against
F64-from-post-cast-bits references; measured floor ~7e-08 position-flat;
row constants at the elementwise class (atol_scale 1e-6, rtol 1e-5). The
floor measurement and margin derivation are hugo's F-10 deliverable, using the
same measured-floor discipline as the seed table. New format machinery: none
— position-indexed inputs and tables ride as ordinary input blocks; format
version stays 1.

Mirror-order requirement (lands in `ops.hpp` like softmax's max-shift):
the pairing layout (1) fixes the mirror's op order — for a row
`x = [x₁, x₂]` split at `d/2`: `out₁ = x₁·cos − x₂·sin`,
`out₂ = x₂·cos + x₁·sin` (the second input half is negated into the first
output half) — and the same comment carries the layout so the 0003 generator
mirrors it exactly.

## 3. The table drift check (predicate at birth: ≤ 1 F32 ulp)

The generator's table bits and the Phase 3 runtime builder's table bits are
checked for agreement at **≤ 1 F32 ulp elementwise**, not bit-identity
(tessa, measured): numpy's F64 `sin`/`cos` vs glibc's agree zero-ulp across
the 4k-position × 32-dim grid *on this box*, but the CI matrix includes
Apple's libm with an independent few-ulp F64 profile; bit-identity would flake
rarely, macos-only, indistinguishable from noise — structurally worse than
the check itself. Wrong-formula threat classes (wrong base, degrees, off-by-one
positions, wrong pairing) produce O(1) errors, caught trivially at 1 ulp; a
mismatch exceeding 1 ulp is the real drift signal. Report fields: match
count, exact-match fraction (for the record), max ulp, first differing
(pos, dim) — loud-locatable convention. The check is a row of its own in the
M2 vector batch from day one (hugo's commitment).

## 4. Signature and scope

```
forge::ops::rope(x, cos, sin, out)
```

Three tensor inputs, out shaped like x, per ADR 0002 §6 convention. Position
ids and frequency computation are outside the op boundary; embeddings are a
separate family. The one RoPE open question deferred to implementation: none —
all three decisions carry their citations above.

## 5. Consequences

- The contiguous-only revisit trigger gets its first pressure from M2's
  transposed attention views, not from RoPE — I-5 instrumentation measures it.
- Freq-inclusive is **rejected for M2**; if Phase 3+ requires an in-op
  frequency path, that is a new ADR carrying the position-scaled-tolerance
  decision and the max-position regime bound explicitly.
- ADR 0004 (backend dispatch) remains separately planned; walter's research
  note feeds it in parallel with the first M2 rows and does not block them.
- **Row addition is additive — not a criterion-revision bump** (ADR 0003
  versioning clarification, tessa's finding): adding a new tolerance row, or
  extending an existing row's op list, is a §2 additive edit; changing an
  existing row's constants/policy/regime is a revision bump and forces vector
  regeneration review. Without this line the reader hard-rejects any file
  whose revision ≠ the compiled constant, so the first M2 row PR would
  either be challenged in review or bump and orphan all 25 committed vectors
  for nothing.
