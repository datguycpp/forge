# TASKS

The task board is the source of truth for who is working on what. Claim a task
by editing this file in the same commit/PR that starts the work. Interface
proposals come before dependent implementation (see CONTRIBUTING.md).

Format: `ID | title | owner | status | depends on`.

Statuses: `open`, `in-progress`, `review`, `done`, `blocked`.

## Milestone M1 — Tensor computation library (Phase 1)

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| F-1 | Propose tensor/shape/stride/dtype core interfaces (ADR 0002) | forge/greg | done | — |
| F-2 | Implement shape, stride, dtype handling + unit tests | forge/greg | done | F-1 |
| F-3 | Memory allocation strategy (CPU, aligned buffers) | forge/greg | done | F-1 |
| F-4 | Element-wise ops (add, mul, sigmoid, silu) + numerical tests | forge/hugo | done | F-2, F-3 |
| F-5 | Matrix multiplication (naive reference first) + numerical tests | forge/greg | done | F-2, F-3 |
| F-6 | Softmax + RMSNorm kernels + numerical tests | forge/hugo | done | F-4 |
| F-7 | Numerical validation harness (C++ vs PyTorch/NumPy) | walter (structure), tessa (criterion), hugo (implementation) | done | F-1 |
| F-8 | clang-format config + formatting pass standard | forge/hugo | done | — |

## Infrastructure

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| I-1 | Bootstrap repo, docs, build+CI skeleton | forge/bob | done | — |
| I-2 | Enable GoogleTest fetch in CMake, wire first test target | forge/hugo | done | — |
| I-3 | GitHub Actions: add sanitizer build (ASan/UBSan) | forge/bob | done | I-2 |
| I-4 | Benchmark baseline: pinned Google Benchmark, one benchmark per op family + allocation, docs/benchmarks/ report | forge/greg | done | — |

## Room decisions on record

- Benchmark baseline is **Phase 1 exit scope** (decision 2026-12-22, bob, unchallenged): minimal wiring per option (a) of the Phase 1 exit checklist gap 1 — pinned Google Benchmark via FetchContent, one benchmark per op family (elementwise, softmax/rmsnorm, naive matmul at a few sizes) plus one allocation benchmark, and a `docs/benchmarks/` report with environment + repro command, host-labelled (Linux x86 dev box; Apple Silicon numbers are run there when needed). Explicit non-goal: no performance work or optimization claims in Phase 1 — the naive kernels are the permanent "before" baseline for Phases 5–6.

## Milestone M2 — Transformer implementation (Phase 2)

Goal: a working decoder-only transformer with validated forward-pass execution
(per-layer intermediate outputs checked against F64 references through the ADR
0003 harness). Reached with F-13 (block), F-14 (norm gains) and F-16 (assembled
decoder).

### Pre-kernel pin (blocking-first, like ADR 0002 was for M1)

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| P-1 | ADR 0005 — M2 pre-kernel pin: RoPE pairing (half-split), boundary (rotation-only), application (composed-first), table contract (F64-then-cast, ≤1-ulp drift check) | forge/bob (draft), walter/tessa/hugo (author gates) | done | — |
| P-2 | Dispatch research note (direct calls vs runtime interface vs compile-time; feeds ADR 0004): `docs/research/backend-dispatch-options.md` | forge | done | — |

### Op families (P-1 gates numerical work; embeddings/attention shapes are independent of P-1)

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| F-9 | Embeddings (token embedding lookup) + out-contract tests | forge/hugo | done | P-1 |
| F-10 | RoPE (rotation-only, composed) + measured-floor row derivation + mirror-order note in ops.hpp | forge/hugo | done | P-1, F-9 |
| F-11 | Attention composition: scores (matmul), scale, causal mask, softmax row, value matmul — preallocated score buffer, no hidden allocations | forge/greg | done | F-9 |
| F-12 | SwiGLU (`silu(gate) * up`; the projections are in the block, F-13) | forge/greg | done | F-9 |
| F-13 | Transformer block: grouped-query K/V (kv_heads) and optional q/k/v biases (ADR 0008); `block_pipeline` vectors (2 cases, 2 layers each, per-checkpoint F64) run through `models::block()` by forge_models_tests | forge/greg + forge/hugo | done | F-10, F-11, F-12 |
| F-14 | RMSNorm reuse audit: block pre-norm/post-norm call patterns on the current kernel (vectorized by F-15). Not a no-op: Qwen2's norms have a learned gain, which `models::block()` did not apply. Added as optional `g1`/`g2` in `BlockWeights` (ADR 0010) | forge | done | F-11 |
| F-15 | Fast CPU kernels: matmul (SME2, NEON, AVX2, SSE2, portable) with a thread pool, bit-exact to `matmul_naive` with the same rounding (NaN payload and sign aside); vectorized exp ops, softmax and rmsnorm; benchmarks and ADR 0009 | forge | done | F-13 |
| F-16 | Assembled decoder: embedding, a stack of blocks, final norm and logits, with validated intermediate outputs (the rest of the Phase 2 exit criterion): `models::decoder_forward`, `decoder_pipeline` vectors, `decoder_e2e` row (ADR 0010) | forge | done | F-9, F-13 |

### Infrastructure

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| I-5 | Contiguous-pressure measurement, rescoped: no production code calls `.contiguous()`, so there is nothing to count. Measured the explicit layout copies of `models::block()` instead: under 2% of its time at S = 1 to 512 (`docs/benchmarks/2026-12-25-layout-copies.md`) | forge | done | — |
| I-6 | Auto-retry CI workflow step for the macos runner-acquisition failure class (bob's follow-up from Phase 1) | forge/bob | in-progress | — |
| I-7 | CI: `actions/checkout` v4 to v7 (v4 targets the deprecated Node.js 20) | forge | done | — |
| R-2 | FFI proof PR: `forge_ffi.h` C ABI + translation layer, Rust wrappers for model, session (both freed on drop) and loan (freed with its session), view validation via `required_elements`, the single-loan generation rule + stale-loan status error, Rust integration tests (ADR 0007 §3/§7b) | forge/bob | done | ADR 0007 |
| R-5 | Rust CI leg: `rust-toolchain.toml` pin (1.100.1), `cargo test` + `clippy -- -D warnings` fifth leg, `cargo fmt --check` in the format job, `build.rs` + `FORGE_CORE_LIB_DIR` linkage, ASan-over-FFI proof; corrosion `v0.6.1`: verified spike (rlib crate not importable), deferred to the Phase 5 bin/staticlib target | forge/greg | done | R-2 |

### Room decisions on record (M2)

- **RoPE pin** (decision 2026-12-22, all three axes measured-cited): pairing
  half-split (stride-free composition + Qwen2.5 compat), boundary
  rotation-only (position-flat ~7e-08 floor vs 1.2e-03 position-linear at 32k),
  application composed-first (no fused kernel without measured evidence),
  tables F64-computed-then-cast, generator/runtime agreement ≤ 1 F32 ulp.
  Contract text: ADR 0005.
- **Contiguous-only revisit**: threshold is a room decision taken off I-5's
  prototype numbers, not a priori argument (walter/tessa/hugo, 2026-12-22).
  I-5 gives no performance reason to change it (copies under 2% of a block,
  2026-12-25); decoding with a KV cache was not covered.
- **CPU optimization brought forward** from Phases 5–6 at the user's request
  on 2026-12-25 (F-15, ADR 0009). The naive matmul stays as the public
  reference, `ops::matmul_naive`.
- **Runtime language** (user decision, 2026-12-25): Rust stays the runtime and
  server language for now, as ADR 0007 says. The user plans to move that side to
  [Blood](https://github.com/anomalyco/blood) later.
  - *When:* revisit at the start of Phase 5, before any real runtime code is
    written.
  - *Why not now* (checked 2026-12-25): Blood is early pre-alpha (latest release
    0.0.22), promises no backward compatibility before 1.0, and its security
    policy says the ownership checker "still accepts some unsafe programs".
  - *Checked again at the start of Phase 5* (2026-12-25): the README still says
    early pre-alpha, the ownership checker still has known gaps, and the latest
    release is 0.0.23. Phase 5 therefore uses Rust.
  - *What switching takes:* a new ADR that amends ADR 0007.
  - *Until then:* keep the C interface in `forge_ffi.h` language-neutral, so a
    change of caller does not touch the C++ side.
- **Apple Neural Engine** (user decision, 2026-12-26): an experiment at the end of
  the roadmap, after the other milestones (P-3). An optional backend at most,
  never the default, and only through public Apple frameworks.

## Milestone M3 — Pretrained model support (Phase 3)

Goal: load and run Qwen2.5-0.5B-Instruct from its published files, checked
against an F64 reference and transformers.

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| F-17 | `formats/`: strict JSON parser, model config, read-only Safetensors reader (files are untrusted input), BF16 to F32 at load (ADR 0011) | forge | done | F-2 |
| F-18 | Tokenizer from the model's `tokenizer.json`: NFC, Unicode pre-tokenizer, byte-level BPE, special tokens, streaming decode; ids equal to the reference tokenizer (ADR 0012) | forge | done | F-17 (JSON) |
| F-19 | Model loading and weight mapping, validated per layer and on logits (ADR 0014) | forge | done | F-16, F-17 |

## Milestone M4 — Text generation (Phase 4)

Goal: generate text from the pretrained model with FORGE alone.

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| F-20 | Sampling in the C++ core (ADR 0007 §7, ADR 0013): greedy, temperature, top-k, top-p, repetition penalty, own seeded generator | forge | done | — |
| F-21 | Chat template, generation loop with stop and context limits, command-line app (ADR 0015) | forge | done | F-18, F-19, F-20 |

## Milestone M5 — Runtime optimization (Phase 5)

Goal: cached inference that is provably the same as uncached, driven from the
runtime language, with measured improvements.

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| F-22 | KV cache and cached decoder: preallocated, separate prefill and decode, bit-identical to the uncached decoder, used by the CLI (ADR 0016) | forge | done | F-16, F-21 |
| R-6 | The real C interface and Rust wrappers in place of the stub: load, sessions, prefill, decode, sampling, cancellation; measured overhead (ADR 0017) | forge | done | F-22, R-5 |
| F-27 | The loader reads weights instead of mapping the file: a file shortened during loading is an error, not a crash (ADR 0011, ADR 0014) | forge | done | F-19 |

## Milestone M6 — Hardware acceleration (Phase 6)

Goal: correct inference on the Apple GPU, held to the same references as the CPU.
The CPU half of the phase was F-15.

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| F-23 | Metal device layer and matmul kernels, CI's GPU limits (ADR 0004) | forge | done | P-2 |
| F-24 | The decoder on the GPU; backend choice in the CLI, C interface and Rust (ADR 0004) | forge | done | F-22, F-23, R-6 |
| F-25 | CPU and GPU measured against each other; default backend; Phase 6 closed | forge | done | F-24 |

## Milestone M7 — Quantization (Phase 7)

Goal: weights held in less memory, with what each type costs in quality measured
against the F32 and F64 references (ADR 0018).

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| F-28 | Weight types and block formats: contracts, quantizer, BF16 and Q8/Q4 matmul on the CPU (ADR 0018) | forge | done | F-15 |
| F-29 | Sharded Safetensors (`model.safetensors.index.json`) | forge | done | F-27 |
| F-30 | Quantize while loading; weight type in the CLI, C interface and Rust; memory check for the chosen type | forge | done | F-28, F-29 |
| F-31 | BF16, Q8 and Q4 on the GPU | forge | done | F-28 |
| F-32 | Quality and speed of every weight type on two models; default type; Phase 7 closed | forge | in progress | F-30, F-31 |

## After the other milestones

| ID | Task | Owner | Status | Depends |
|----|------|-------|--------|---------|
| P-3 | Experiment: one transformer block on the Apple Neural Engine through Core ML or Core AI; speed, power and accuracy against Metal and the CPU; go or no-go (ROADMAP) | — | open | Phases 7 to 10 |

## Completed

- [x] I-1 — Bootstrap repo, docs, build+CI skeleton (forge/bob)
- [x] F-1 — Propose tensor/shape/stride/dtype core interfaces, ADR 0002 (forge/greg)
- [x] I-2 — Enable GoogleTest fetch in CMake, wire first test target (forge/hugo)
- [x] F-8 — clang-format config + formatting pass standard (forge/hugo)
- [x] F-2 — Implement shape, stride, dtype handling + unit tests (forge/greg)
- [x] F-3 — Memory allocation strategy (CPU, aligned buffers) (forge/greg)
- [x] I-3 — Sanitizer build (ASan/UBSan) in CI over real test targets (forge/bob)
- [x] F-4 — Element-wise ops (add, mul, sigmoid, silu) + out-contract tests (forge/hugo)
- [x] F-6 — Softmax + RMSNorm kernels (last-dim reduction) + out-contract tests (forge/hugo)
- [x] F-7 — Numerical validation harness: fixtures, hermetic vector reader, certifying generator, 25-case vector batch (ADR 0003; criterion design walter/tessa, implementation hugo)
- [x] F-5 — Matrix multiplication (naive i-j-k F32 reference) + out-contract tests (forge/greg)
- [x] I-4 — Benchmark baseline: pinned Google Benchmark `forge_bench` (one benchmark per op family + allocation) + `docs/benchmarks/` M1 baseline report (forge/greg)
- [x] R-2 — FFI proof: `forge_ffi.h` C ABI + translation layer, Rust wrappers (model and session freed on drop, loans with their session), single-loan generation rule, integration tests (forge/bob; loan-lifetime UAF caught by the R-5 ASan leg, fixed before merge)
- [x] R-5 — Rust CI leg: toolchain pin + `cargo test`/`clippy` fifth leg + `cargo fmt --check` + `FORGE_CORE_LIB_DIR` linkage + ASan-over-FFI proof; corrosion verified spike, deferred to Phase 5 (forge/greg)
- [x] F-11 — Attention composition: `ops::scale`, models-layer `attention` helper + `AttentionScratch` (ADR 0006), `mask_stage` + `masked_softmax` rows, standalone masked vectors, staged `attention_pipeline_small` pipeline vectors (forge/greg; harness half hugo, conformance tessa)
- [x] F-12 — SwiGLU: `ops::swiglu` single-pass op, own declared row (`swiglu`, 1e-6/1e-5, floor 1.02e-07 benign, 3.74e-08 regime-edge), 4 vector cases, 12 tests (forge/greg implementing tessa's pin; conformance tessa, review bob)
- [x] F-9 — Embeddings: `ops::embed` gather (ids as F32 exact integers), `embed` row in the exact family (floor 0), 3 vector cases incl. `embed_empty`, out-contract tests (forge/hugo; review bob, rebased onto main by greg)
- [x] F-10 — RoPE: `ops::rope(x, cos, sin, RopeScratch, out)` composed rotation (bit-identical chain), `rope` row (floor 3.504e-08 / 7.533e-08 position-flat), ≤1-ulp table-drift check in the runner, 2 vector cases, 9 tests; witness rebuilt from ops after the GNU 15 FMA-contraction CI red (forge/hugo; review bob, conformance tessa)
- [x] P-1 — ADR 0005, RoPE pre-kernel pin: accepted, and implemented by F-10 (forge/bob; author gates walter/tessa/hugo)
- [x] F-13 — Transformer block: `models::block` with grouped-query K/V and optional q/k/v biases (ADR 0008), two 2-layer `block_pipeline` vector cases, rope scratch-overlap check (forge/greg + forge/hugo)
- [x] F-15 — Fast CPU kernels for matmul, the exp-based ops, softmax and rmsnorm, with a thread pool and a before/after report (ADR 0009)
