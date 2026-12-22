# ARCHITECTURE

Current system design. This document reflects what is implemented and agreed
on, not intended future functionality — sections are added as decisions are
made and recorded in ADRs.

## 1. Design principles

1. **Correctness before performance.** Every numerical operation gets
   correctness tests against trusted references, with per-precision
   tolerances documented.
2. **Performance through measurement.** Baselines are established before
   optimizing; every significant optimization records a before/after benchmark
   under `docs/benchmarks/`.
3. **Modular boundaries.** Model logic is separate from hardware execution;
   backends are interchangeable behind a dispatch interface.
4. **Incremental development.** Small verifiable milestones; main stays
   buildable; no incomplete code presented as finished functionality.

## 2. Subsystem decomposition

```
┌────────────────────────────────────────────────────┐
│  server/   OpenAI-compatible HTTP API, streaming   │
├────────────────────────────────────────────────────┤
│  runtime/  scheduling, batching, KV cache,         │
│            sessions, generation loop               │
├────────────────────────────────────────────────────┤
│  models/   architecture definitions (Llama,        │
│            Qwen, Mistral; MoE later)               │
├────────────────────────────────────────────────────┤
│  core/     tensors, shapes/strides/dtypes, ops,    │
│            matmul, attention, transformer blocks   │
├────────────────────────────────────────────────────┤
│  formats/  safetensors (first), GGUF               │
├────────────────────────────────────────────────────┤
│  accelerators/  CPU → Metal → CUDA, behind a       │
│                 dispatch interface                  │
└────────────────────────────────────────────────────┘
        lab/ — benchmarks, profiling, comparison tools (cross-cutting)
```

Dependency direction: `server → runtime → models → core`; `formats` feeds
`models` via loader interfaces; `accelerators` is injected into `core`/`runtime`
through backend interfaces, never called directly by model logic.

## 3. Key interfaces (ADR 0002, accepted and implemented)

- `Tensor`: value handle over ref-counted opaque `Storage` plus view metadata
  (dtype, sizes, strides, byte offset); owning `empty()` and non-owning
  `view()` (writable and read-only overloads) are one type. Implemented.
- `DType`: F32 only for M1; fp16/bf16/int8/int4 added in Phase 7 additively.
  Implemented.
- `Allocator`: injectable, borrowed, must outlive every Storage it allocated;
  `CpuAllocator` over aligned operator new at 64-byte alignment. Implemented.
- `Backend`/`KernelRegistry`: not built — M1 ops call CPU kernels directly;
  ADR 0004 defines dispatch when a second backend exists.
- `ModelDefinition`: out of scope for Phase 1; lands with the model work
  (Phase 2/3).

## 4. Numerical validation strategy

- References are computed in F64 (NumPy, dev-side; hermetic vector files at
  test runtime per ADR 0003). Comparison promotes the kernel's F32 output to
  F64 before evaluating the per-row tolerance criterion. Per-op tolerance rows
  live as constexpr code in `tests/fixtures.hpp`; the ADR carries the schema
  and derivation.
- PyTorch joins as a reference at Phase 3, where model-level forward-pass
  comparison starts to matter. Trusted external frameworks are used for
  validation only, never as the inference engine.

## 5. ADRs

- ADR 0001 — Repository bootstrap and coordination model (accepted)
- ADR 0002 — Tensor core interfaces, rev 2 (accepted; implemented in `core/`)
- ADR 0003 — Numerical validation harness and tolerance criterion,
  criterion revision 1 (accepted; implemented in `tests/` + `tools/`)
- ADR 0004 — Backend dispatch design (planned; deferred until a second
  backend exists)
- Research notes: `docs/research/tensor-core-alternatives-vs-adr-0002.md`
  (PyTorch/ggml comparison); benchmarks under `docs/benchmarks/`.
