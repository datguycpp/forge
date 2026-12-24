# Changelog

All meaningful changes to FORGE are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); version 0.x until the first
inference-capable release.

## [Unreleased]

### Added
- Ops: `scale` (F-11), `swiglu` (F-12), `embed` (F-9) and `rope` (F-10, ADR
  0005).
- Models layer: `models::attention` (F-11, ADR 0006) and `models::block`
  (F-13), with grouped-query K/V heads and optional q/k/v biases (ADR 0008).
- Vector cases for the new ops, the attention pipeline and the two-layer block.
- C interface `forge_ffi.h` and a Rust crate over it (R-2, R-5, ADR 0007),
  against a stub backend.
- CI: Rust tests, clippy and rustfmt on Linux, Rust tests on macOS, the C
  interface under ASan/UBSan, and an automatic re-run when no macOS runner is
  available (I-6).

### Fixed
- R-5: the Rust crate links on macOS. `build.rs` now picks the C++ runtime from
  the target platform instead of always using `stdc++`.
- R-2: `forge_loan_take` now checks strided views against the buffer size. It
  used to accept strides that reach past the end of the buffer.
- R-2: no exception can cross the C interface, and a failed `forge_loan_take`
  leaves the previous loan usable.
- F-10: `rope` rejects scratch buffers that overlap its inputs, its output or
  each other. Some overlaps used to corrupt an input or the output silently.
- F-7: the test vector reader returns aligned data.

## [0.1.0] — 2026-12-22

### Added
- Tensor computation core (`core/`): `Tensor` handle over ref-counted
  `Storage` (owning + read-only/writable views), shape/stride/dtype system
  with overflow-checked span validation, injectable 64-byte-aligned
  `Allocator` seam, public `required_elements` helper (ADR 0002 rev 2).
- Seven M1 ops with a shared validated prelude and explicit-preallocated-`out`
  convention: `add`, `mul`, `sigmoid`, `silu`, `matmul` (naive i-j-k),
  `softmax` (max-shift), `rmsnorm` (eps as explicit argument).
- ADR 0003 numerical validation harness: constexpr tolerance table,
  `evaluate_close`/`expect_close` criterion (per-element non-finite
  classification, dyadic drift sentinel), hermetic vector format v1 with
  FNV-1a consistency seal and overflow-safe reader, dev-side certifying
  generator (`tools/gen_vectors.py`), 25-case vector batch.
- M1 performance baseline: pinned Google Benchmark (I-4), per-op benchmarks,
  `docs/benchmarks/2026-12-22-m1-baseline.md`.
- Research note: tensor-core alternatives vs ADR 0002 (PyTorch/ggml
  comparison, `docs/research/`).
- CI: ubuntu/macos builds, ASan/UBSan sanitizer job, pinned clang-format
  check — 100 tests green.

### Notes
- Phase 1 exit criteria met per `docs/phase-1-exit-checklist.md`; ROADMAP
  Phase 1 marked DONE. No inference code beyond the tensor core — model
  execution starts in Phase 2.

## Bootstrap (before 0.1.0)

### Added
- Project documentation scaffold: README, ROADMAP, TASKS, ARCHITECTURE,
  CONTRIBUTING, this changelog.
- Team coordination rules (TASKS.md as task board, ADR process, commit tagging).
- CMake build skeleton (C++20) and GitHub Actions CI (ubuntu + macos builds,
  ctest, sanitizer job placeholder).
- ADR 0001: repository bootstrap and coordination model.

### Notes
- No inference code yet. Milestone M1 (tensor computation library) is the
  active milestone; see TASKS.md.
