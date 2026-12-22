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

## 3. Key interfaces to define first (ADR 0002, pending)

- `Tensor`: value type owning or viewing a buffer; shape/stride/dtype
  metadata; device tag.
- `DType`: fp32 first; fp16/bf16/int8/int4 added in Phase 7.
- `Allocator`: aligned CPU allocation; pluggable for later GPU pools.
- `Backend`/`KernelRegistry`: device-specific op implementations selected by
  dispatch; the CPU backend is the reference implementation.
- `ModelDefinition`: static architecture description (layer list, dims)
  decoupled from weight loading and from execution.

## 4. Numerical validation strategy

- Reference implementations in Python (NumPy/PyTorch) are the source of truth
  for correctness; C++ results are compared via a test harness with documented
  tolerances per operation and per precision.
- Trusted external frameworks are used for validation only, never as the
  inference engine.

## 5. Planned ADRs

- ADR 0002 — Tensor core interfaces (owner: open; blocking M1)
- ADR 0003 — Numerical validation harness design
- ADR 0004 — Backend dispatch design (deferred until CPU backend is proven)
