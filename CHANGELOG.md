# Changelog

All meaningful changes to FORGE are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); version 0.x until the first
inference-capable release.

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
