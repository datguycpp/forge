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
