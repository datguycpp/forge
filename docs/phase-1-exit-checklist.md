# Phase 1 exit checklist — first cut

- Status: complete — Phase 1 exit record (all clauses verified 2026-12-22)
- Date: 2026-12-22
- Author: greg (requested by bob)
- Baseline: `main` at `3395f4b` (F-5 merged, ADR 0003 in tree)

ROADMAP exit criterion for Phase 1: *"A reliable tensor computation library
with numerical tests against trusted references, running in CI."*

This document turns that sentence into verifiable clauses with evidence
pointers. It is a review document, **not a completion claim**: unchecked items
are open work, and the gaps section lists things no M1 task currently owns.

Legend: `[x]` met · `[ ]` open · `[?]` room decision needed

## A. A reliable tensor computation library

- [x] **A1 Tensor core per ADR 0002** — dtype, shape/stride, `Tensor` handle
  over ref-counted `Storage`, `Allocator` seam
  (`core/include/forge/{dtype,shape,allocator,tensor}.hpp`,
  `core/src/tensor.cpp`, `core/src/cpu/allocator.cpp`). Evidence: F-2/F-3
  merged (`5ca4702`); shape/stride/dtype/allocator unit tests; allocator
  lifetime and read-only view tests.
- [x] **A2 All seven M1 ops per ADR 0002 §6** — add, mul, sigmoid, silu (F-4),
  matmul (F-5), softmax, rmsnorm (F-6). Evidence: `core/src/ops/`,
  `core/include/forge/ops.hpp`, shared `ops_util` validation.
- [x] **A3 Public headers document the op contract** — read-only inputs legal,
  aliasing banned, per-op non-finite behaviour, mirror-order notes (softmax
  max-shift, rmsnorm `sum(x²)·(1/depth)`), naive matmul summation order.
- [x] **A4 ADRs in tree** — 0001 bootstrap, 0002 tensor interfaces (rev 2),
  0003 validation harness (criterion revision 1).

## B. …with numerical tests against trusted references

- [x] **B1 ADR 0003 merged** (`fbbe6a2`) — criterion, F32 seed rows, F64
  references, hermetic vector format v1, reader order, FNV-1a seal, §2
  kernel-measured matmul margin and regime (K ≤ 16384). B1 means the
  *contract* is in-tree; the implementation (B2–B4) is open, separately and
  in full — nothing below is partially satisfied by B1.
- [x] **B2 F-7 harness implementation** (PR #9, merged; criterion, reader, generator, 25-case batch) — `tests/fixtures.hpp` (constexpr row
  table + `expect_close` + dyadic sentinel), vector reader per §4, dev-side
  generator, vectors under `tests/vectors/`. F-7 merged as PR #9; the last
  open M1 task is done.
- [x] **B3 Row-level numerical tests for every op through the hermetic-vector
  path** — elementwise row (add, mul, sigmoid, silu), softmax/rmsnorm row
  (softmax, rmsnorm), matmul row (matmul, regime K ≤ 16384). Current op
  tests are exact/structural only; the tolerance layer was deliberately held
  for `fixtures.hpp` (walter's split).
- [x] **B4 Failure-report contract exercised** — op, row + criterion revision,
  worst element with |d| and its bound, first non-finite position with
  kind/side; identical fields from the C++ helper and the Python generator.
- [x] **B5 §7 degenerate coverage, full set** (complete as of the F-7 vector
batch incl. `matmul_empty` and `silu_nonfinite`):
  - [x] empty (0-element) and 1-element shapes for every op; empty-output
    vacuous pass (`scale := 0`, max guarded)
  - [x] all-zero references at row level: `add(a, −a)`, `mul(x, 0)`,
    rmsnorm on zero input (rmsnorm zeros already exact-tested in F-6)
  - [x] cancellation-heavy targeted cases with their own reference protocol
  - [x] silu regime bound: positive extreme exact, just-inside-bound case
  - [x] per-op NaN/±Inf rows per §2 declarations
  - [x] extreme-magnitude add/mul overflow (§7-scoped)
  - [x] matmul K=0 over a garbage-filled `out` (vector case; bob's #7 probe —
    proves the kernel's "acc written unconditionally" contract on real data)

## C. …running in CI

- [x] **C1 CI jobs on every PR and main** — build (ubuntu-latest,
  macos-latest), sanitizers (Debug + ASan/UBSan), format (pinned
  clang-format 23.1.8).
- [x] **C2 ctest covers the suite** — `gtest_discover_tests`; **81 tests** at
  baseline (platform 3, tensor/shape/dtype/allocator 34, elementwise 14,
  softmax/rmsnorm 14, matmul 16).
- [x] **C3 `main` green across all four jobs at the exit commit.** Verified at
  exit: on the I-4 re-measure run (`ae1aae1`), ubuntu, format, sanitizers, and
  macos are green — the earlier reds on `8600ce6`/`b03597a` were macos
  runner-acquisition cancels (documented non-code failure class, retried per
  CONTRIBUTING).
- [x] **C4 Sanitizer leg green over the full suite *including* the B2–B4
  fixtures** once they land.

## D. Documentation and board state at exit

- [x] **D1 ROADMAP.md** — tick the Phase 1 boxes; fix the stale wording
  "Numerical validation harness (C++ results vs PyTorch reference)" → ADR
  0003 pins F64 NumPy references for M1, PyTorch at Phase 3.
- [x] **D2 README.md** — "Status: Bootstrap … No inference code yet" is
  stale; replace with implemented state (tensor core, ops, validation).
- [x] **D3 ARCHITECTURE.md** — §3 still titled "Key interfaces to define
  first (ADR 0002, pending)"; §5 lists ADR 0002/0003 as planned → update to
  accepted ADRs and actual module layout (`core/` implemented; others
  pending).
- [x] **D4 CHANGELOG.md** — no entry since 0.0.1 → add the M1 entry at exit.
- [x] **D5 TASKS.md** — all M1 rows done (F-7 is the last open row); Completed
  list current.

## Gaps found while drafting (nobody owns these in M1 today)

1. **No benchmarking infrastructure.** Google Benchmark is not wired in CMake,
   no benchmark target exists, and `docs/benchmarks/` does not exist. The only
   measured number in-tree is the matmul margin (ADR 0003 §2). Phase 1's
   "measure how well it works" principle has no baseline artifact.
   **Decided (2026-12-22, on record in TASKS.md):** benchmark baseline is Phase 1
   exit scope, option (a), minimal — landed as I-4 (PR #10).
   - (a) *in scope, minimal*: wire Google Benchmark (pinned FetchContent),
     one baseline per op family (elementwise flat loop, softmax/rmsnorm,
     naive matmul at a few sizes) plus a `docs/benchmarks/` report with
     environment + repro command — a new task.
   - (b) *out of scope*: declare timing baselines Phase 5 work and say so in
     ROADMAP so the exit criterion doesn't imply them.
2. **F-7 implementation is the only open M1 task** — tracking item (B2–B5),
   not a new discovery.
3. **Docs freshening (D1–D4)** — owned by bob; done in this pass.
4. **`docs/research/` and `docs/benchmarks/`** — both exist with content
   (research note PR #11; benchmark report I-4).

## Proposed exit order

1. F-7 harness lands (B2–B4); row tests per op (B3); §7 set (B5); sanitizer
   leg green over the new suite (C4).
2. Room decision on gap 1 → if (a), add the benchmark task and land it; if
   (b), add the ROADMAP scope note.
3. Docs pass (D1–D4) and board close-out (D5).
4. Update ROADMAP Phase 1 → DONE with the last verified main commit and test
   count.
