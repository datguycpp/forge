# ADR 0007: Rust integration — the C++/Rust boundary for FORGE RUNTIME and SERVER

Status: Proposed for room decision (drafted by bob per the user's architecture
amendment, 2026-12-22; author gates requested: walter (ecosystem comparison),
tessa (validation implications), hugo (runtime surface), greg (build/CI)).

## 1. Context

The user amended the technology direction: Rust becomes a first-class language
alongside C++20/23. The proposed split gives C++ everything numeric (tensor
computation, kernels, transformer execution) and Rust the runtime layer
(scheduling, concurrency, memory-lifecycle coordination, model management,
HTTP serving). The amendment's own constraints bind this decision: no
rewriting for its own sake, no unnecessary copying, clear ownership rules,
measured FFI overhead, modular subsystems.

**The decisive timing fact:** FORGE is at Phase 2; the RUNTIME and SERVER
subsystems do not exist yet. There is nothing to migrate — adopting Rust now
is a boundary decision made before the affected code is written, which is the
lowest-cost moment it will ever have. Deferring it would mean either
rewriting a working C++ runtime later (the amendment's forbidden case) or
never adopting it at all.

## 2. Decision

**Adopt the split as proposed, with the boundary drawn at the session level,
not the op level.**

| Subsystem | Language | Status |
|-----------|----------|--------|
| CORE (tensor, ops, kernels) | C++20/23 | existing — unchanged |
| MODELS (architecture defs, forward pass) | C++20/23 | Phase 2 — unchanged |
| FORMATS (safetensors, GGUF) | C++20/23 | unchanged |
| ACCELERATORS (CPU, Metal, CUDA) | C++/device | unchanged |
| **RUNTIME** (lifecycle, scheduling, batching, sessions, memory coordination) | **Rust** | Phase 5+ — Rust from day one |
| **SERVER** (HTTP, OpenAI-compat API, streaming) | **Rust** | Phase 8 — Rust from day one |
| LAB (benchmarks, profiling) | Python/C++ (existing), Rust added where it measures the runtime | unchanged |

The boundary is **coarse-grained**: Rust drives C++ at the granularity of
"load a model", "start a session", "run one decode step", "cancel a request" —
never per kernel call. This is what makes the FFI overhead question almost
moot (§5) and is the single most important line in this ADR: a per-op FFI
boundary would be a redesign of the core's call structure; a per-session
boundary is a small, stable surface.

## 3. FFI strategy: manual C ABI, opaque handles, no exceptions across

- **Mechanism:** a small hand-written `include/forge_ffi.h` (C ABI) +
  `ffi/forge_ffi.cpp` translations, consumed by Rust via `bindgen`-generated
  declarations pinned in-tree. `cxx`/`autocxx` are deliberately **not**
  adopted at M-start: our crossing surface is a handful of C functions over
  opaque pointers, and a codegen dependency for that is weight without
  benefit. Revisit only if the surface grows beyond ~20 functions.
- **Views:** every crossing view carries `(ptr, shape, strides, dtype_code)`
  and passes the same overflow-safe `required_elements(…) ≤ byte_len/elem`
  validation the vector reader performs (public since PR #3) — boundary
  validation is a one-line reuse, not new machinery. The dtype code is F32
  now; Phase 7's quantized dtypes crossing as borrowed views extend it
  additively (§8's surface-growth review trigger governs).
- **Errors:** C++ exceptions must not unwind into Rust (UB). Every FFI
  function returns a `forge_status` code (`OK`, `INVALID_ARG`, `RUNTIME`,
  `OOM`); on non-OK, `forge_last_error()` returns a thread-local UTF-8
  message. The translation layer is a mechanical try/catch at the boundary.
- **Data:** no C++ types cross. Everything numeric crosses as **borrowed
  views**: `(ptr: *mut f32, shape: *const i64, rank: u32, stride:
  *const i64)` — the same metadata our Tensor already carries, plus explicit
  lifetime rules (§4). No copying at the boundary; Rust reads/frames buffers
  it does not own.
- **Sessions/models/tensors-as-resources:** opaque handles
  (`forge_session_t`, `forge_model_t`) created and destroyed by paired C++
  functions (`forge_session_create`/`forge_session_free`). Rust never
  dereferences a handle — it stores it and passes it back. Rust-side wrapper
  types own the handle and implement `Drop` calling the free function, so RAII
  survives the language crossing.

## 4. Memory ownership strategy

Rule, stated once and applied everywhere: **the allocating language frees.**

- C++ CORE owns the allocator, the KV-cache arena, all tensor storage. Rust
  runtime coordinates *quantities* (how much cache, which session gets
  blocks) but never allocates or frees C++ memory — it calls C++ functions
  that do. This is ADR 0002 §4's borrowed-allocator discipline raised to the
  process level, and it eliminates the classic FFI double-free/UAF class by
  construction.
- Rust owns scheduler state, queues, sessions bookkeeping, connections,
  task spawning — all plain safe Rust, no unsafe except the three handle
  wrappers (`model`, `session`, `view`) which are the audited unsafe surface.
- Cross-lifetime rule: a Rust-held borrowed view must be released (or its
  session dropped) before any C++ object it points into is freed; the API
  shape (views are scoped to one decode step, never stored across calls)
  makes the rule enforceable by signature rather than by convention.
- The room's standing goal — very large models on modest RAM — lives exactly
  here: weight-mmap coordination, cache budgeting, and eviction policy are
  Rust-runtime decisions executed through C++ allocation functions; the
  FORMATS loader stays C++ but exposes streaming/mmap entry points designed
  for a non-owning runtime caller.

## 5. Performance and the measurement obligation

- Expected overhead per C-ABI call: tens of nanoseconds. At the session
  boundary (a handful of calls per generated token, each doing microseconds
  of work) this is noise. **The boundary is placed so that this claim is
  checkable**: I-4's benchmark pattern gets an `ffi_roundtrip` benchmark
  (no-op call, view-frame call, decode-step call) before Phase 8 lands, and
  the ADR's overhead budget is "FFI total < 1% of decode-step wall time,
  measured" — not assumed.
- If measurement ever falsifies the coarse-grained claim, the failure mode is
  a boundary-granularity change (batch more work per call), not a language
  revert — record that as the designed escape hatch.

## 6. Build integration

- `corrosion` (CMake ↔ Cargo bridge, widely used, maintained) builds the Rust
  workspace from the existing CMake flow; `forge_core` static lib links into
  the Rust `forge-ffi` crate for tests and into the runtime binary.
  **Pinned tag `v0.6.1` exactly** (greg's verified spike: FetchContent
  configures against our CMake 4.5.2 in ~4 s; both-direction linking — C++
  exe → Rust staticlib, Rust bin → C++ staticlib — works in-tree; v0.6.1 is
  current, released Jan 2026, healthy upstream). Exact tag, not the
  upstream snippet's floating `v0.6`, per the pinned-tag convention
  (gtest v1.17.0, google/benchmark v1.10.0). Scope note (R-5, verified):
  `corrosion_import_crate` imports the first Rust **bin/staticlib** target —
  the Phase 5 runtime binary — where the spike proved import and
  `corrosion_link_libraries` work under CMake 4.5.2; the R-2 proof crate is
  an rlib and needs no CMake import (corrosion hard-errors on rlib-only
  crates: "Found no targets in 1 packages").
- **Standalone `cargo test` linkage (one mechanism, one source of truth):**
  the crate's `build.rs` reads a `FORGE_CORE_LIB_DIR` env — CI sets it after
  the CMake C++ build, CMake sets it in-tree — and emits
  `cargo:rustc-link-search` + `cargo:rustc-link-lib=static=forge_core` +
  `stdc++`. Without it, standalone `cargo build` fails on undefined C++
  symbols (verified in the spike); with it, the Rust half is buildable and
  testable without CMake, and corrosion keeps the CMake-side link it owns.
- MSRV pinned and documented; `Cargo.lock` committed.
- CI gains a Rust leg alongside the four existing jobs: build + `cargo test`
  + `cargo clippy -- -D warnings` (added at the first Rust code, not
  speculatively) + `cargo fmt --check` added to the format job. The macos
  runner-acquisition saga continues to apply to it — I-6's auto-retry step
  becomes more valuable, not less.
- **ASan-over-FFI is an R-5 deliverable, not an assumption** (greg): C++ lib
  built `-fsanitize=address`, `RUSTFLAGS=-Clink-arg=-fsanitize=address`,
  `ASAN_OPTIONS=detect_leaks=0` for the Rust test driver — proven on the CI
  leg before it is counted as coverage.
- Toolchain bootstrap is the one real cost: first build pulls a Rust toolchain
  (~few hundred MB). Documented in README build instructions; no vendoring.

## 7. Testing strategy across the boundary

- **The hermetic vector harness is already language-agnostic** — the `.frgv`
  format, tolerance rows, and reader spec are defined in ADR 0003 independent
  of C++. The harness validates **Rust-driven** numeric paths with zero new
  format machinery: the existing C++ reader/runner validates the C++ ops the
  Rust runtime drives, while Rust-side tests own handles, lifetimes, and
  error translation. "Rust-*executed*" numeric paths are reserved for the
  gated case below — under the boundary as drawn, none exists by
  construction.
- **Sampling placement pin (the boundary's most important §7 rule):**
  sampling arithmetic — greedy, temperature, top-k, top-p — is **a C++ core
  op family** (Phase 4 tolerance rows, additive per the ADR 0005 §5
  additive-rows clause). The Rust runtime *selects and invokes* sampling;
  it never computes it. This matters because sampling is arithmetic on
  logits (a temperature softmax, a top-k partition, a top-p cumulative
  renormalization) and the natural Phase 5+ shape puts it scheduler-side —
  which would make it the first Rust-executed numeric path and would add a
  tolerance concept at the boundary: a third implementation of ADR 0003 §3
  (a Rust-side criterion, rows, mirrors, and its own dyadic sentinel). The
  pin forecloses that by construction. If Phase 9 ever genuinely needs
  scheduler-side token arithmetic, that is an explicit ADR amendment
  carrying the third-criterion cost — never a quiet drift.
- Cross-language integration tests live in the Rust workspace: Rust test
  binaries drive `forge_ffi` against the real `libforge_core.a` — handle
  lifecycle (create/abort/free pairs under `Drop`), error-code translation
  (trigger a C++ `invalid_argument` through FFI, assert `INVALID_ARG` and
  message), view-lifetime scoping, and the out-contract violations raised
  across the boundary instead of aborted.
- Rust's own safety net covers the Rust side natively (no ASan-equivalent
  needed for safe Rust); the C++ side keeps the existing sanitizer leg, and
  the FFI surface additionally runs under ASan in one CI job since it is C++
  code called from a different driver.
- Criterion unchanged: every numeric behavior is still validated by ADR 0003
  rows regardless of which language drives it. The boundary adds no new
  tolerance concept — that is a deliberate design property, made structural
  by the sampling placement pin above.

## 7b. Decode-loop view-lifetime design (R-3, hugo — transcribed)

Everything here reuses in-tree machinery rather than inventing concepts:
read-only views (ADR 0002 rev 2), the borrowed-allocator rule (§4), and the
reader's overflow-safe span validation. Three classes of views cross the
boundary, and they have different lifetimes — the design error to avoid is
giving them one rule:

1. **Weight views — read-only, mmap-backed, session-lifetime.** Born at model
   load as `Tensor::view(const void*, …)` over the mapping, die at model drop
   (C++ munmaps; Rust never frees). Not re-loaned per step: stable address
   ranges for the session's whole life — exactly the 30GB-on-16GB mechanism;
   resident-set budgeting and page eviction are Rust-runtime *decisions*
   executed through C++ entry points (madvise-class hooks), never Rust-owned
   bytes. R-1's three precedents converge on precisely this split; no
   precedent suggests the runtime must own bytes to budget them.
2. **Session storage — KV arena, embedding tables.** C++-owned, wholesale
   release per ADR 0002's Phase 5 carve-out (arena release does not route
   through per-storage deallocate). Rust coordinates *quantities* — budget,
   block counts, eviction — through allocation entry points, never pointers.
3. **Per-step loans — logits out, and anything Rust must read between step
   and sampling. The only class that needs a new rule: the single-loan
   rule.** At most one outstanding data loan per session; a new `step()` or
   `loan()` call invalidates the previous loan (generation counter
   increments); every FFI entry that consumes a loaned view validates the
   generation and returns a stale-loan error instead of touching freed
   memory — misuse is a status code + `last_error` naming the session and
   generation, loud-locatable, never UB. Loan validity window: issue → next
   loan invalidation on the same session, which covers the
   step→sample→next-step arc exactly.

Boundary validation reuses the reader's check, not new machinery: every view
crossing carries (ptr, shape, strides, dtype code) and passes the same
overflow-safe `required_elements(…) ≤ byte_len/elem` validation the vector
reader does. Rust-side `Drop` guards tie loan validity to the session guard's
scope so the compiler makes stale loans hard to *write*; the C++ generation
check stays as the belt to the type system's suspenders.

**The sampling-pin interlock (structural, not cosmetic):** sampling-as-C++-op
(Rust selects and invokes, never computes) is what makes the single-loan rule
sufficient — the logits loan's only consumer between steps *is* the C++
sampling op, invoked back through the FFI; Rust holds the loan solely to hand
it back. If sampling had landed scheduler-side, the loan would carry numeric
state across the boundary and the lifetime story would be a different, worse
ADR. The two decisions were made together.

**Testable consequences (R-2/R-5 deliverables):** a Rust integration test
that takes a loan, steps, then uses the stale loan → must return the
stale-loan error, not crash (the FFI analogue of the out-contract class —
assert-throws/assert-errors, sentinel preserved); the ASan job covering the
loan path (§6); the <1% decode-step budget benchmark timed *with* generation
validation in the loop, since that is the per-call cost the boundary actually
pays.

## 8. Trade-offs, stated honestly

- **Cost:** two toolchains, two dependency systems, one more CI leg, an FFI
  surface to keep in sync (bindgen pinned), and the standing risk that the
  boundary erodes ("just this once, one more function") — mitigated by
  keeping `forge_ffi.h` reviewable in one screen and requiring ADR-level
  review for surface growth.
- **Cost:** hiring/team context — any contributor must now read Rust. The
  user's amendment accepts this explicitly.
- **Benefit:** the runtime layer is where the concurrency bugs (scheduler
  state, cancellation races, connection handling) historically live, and it
  is the layer Rust's type system was built to make boring. The HTTP server
  story (axum/hyper ecosystem) is mature in a way a hand-rolled C++ server is
  not at our team size.
- **Benefit:** process-level memory discipline (§4) is enforced by API shape
  rather than by review vigilance.
- **Benefit:** the numeric core — the part already written, tested, and
  reviewed — is untouched. This decision spends zero of the existing work.

## 9. What this decision does NOT change

- No existing task is disrupted: Phases 2–4 (transformer, pretrained model,
  text generation CLI) proceed exactly as planned in C++. The CLI in Phase 4
  stays C++ (it exercises the core directly); the first Rust code arrives
  with Phase 5's runtime work.
- ADR 0002–0006 are unaffected. The FFI view metadata mirrors §6's op
  convention; it does not alter it.
- Python's role is unchanged.

## 10. Companion work proposed (new rows, none blocking current)

- **R-1 (walter):** DONE this round — the R-1 note lands as its own PR
  alongside these folds; headline: all four precedents separate
  scheduling/serving from numerics and cross coarsely, none pays Forge's
  specific in-process hybrid cost, and the <1% measured budget (not analogy)
  is the real gate.
- **R-2 (bob):** `forge_ffi.h` sketch + bindgen pin + the three handle
  wrappers (model/session/view), as a proof PR before Phase 5 (compiles,
  tests, no runtime code). Absorbs the §7b testable consequences: the
  stale-loan integration test and view-lifetime scoping.
- **R-3 (hugo):** DONE in this PR — §7b carries the decode-loop lifetime
  design verbatim.
- **R-4 (tessa):** confirm the vector-harness Rust-runner story and the
  "boundary adds no tolerance concept" property.
- **R-5 (greg):** corrosion `v0.6.1` + CI leg wiring (I-6 bundled), the
  `FORGE_CORE_LIB_DIR` linkage mechanism, and the ASan-over-FFI proof.
