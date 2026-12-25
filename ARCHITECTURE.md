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
│  cli/      the forge program: chat, one-shot       │
├────────────────────────────────────────────────────┤
│  server/   OpenAI-compatible HTTP API, streaming   │
├────────────────────────────────────────────────────┤
│  runtime/  scheduling, batching, KV cache,         │
│            sessions, generation loop               │
├────────────────────────────────────────────────────┤
│  models/   attention, transformer blocks;          │
│            architecture definitions (Llama,        │
│            Qwen, Mistral; MoE later)               │
├────────────────────────────────────────────────────┤
│  core/     tensors, shapes/strides/dtypes, ops,    │
│            matmul                                  │
├────────────────────────────────────────────────────┤
│  text/     tokenizer                               │
├────────────────────────────────────────────────────┤
│  formats/  safetensors (first), GGUF               │
├────────────────────────────────────────────────────┤
│  accelerators/  choice of backend; Metal decoder   │
│                 (CUDA later)                        │
└────────────────────────────────────────────────────┘
        lab/ — benchmarks, profiling, comparison tools (cross-cutting)
        ffi/ — C interface and Rust crate, between runtime/ and C++
```

Dependency direction: `server → runtime → models → core`; `formats` feeds
`models` via loader interfaces. `accelerators` depends on `models` and is used by
`cli` and `ffi`; `core` and `models` do not know it exists.

## 3. Key interfaces (ADR 0002, accepted and implemented)

- `Tensor`: value handle over ref-counted opaque `Storage` plus view metadata
  (dtype, sizes, strides, byte offset); owning `empty()` and non-owning
  `view()` (writable and read-only overloads) are one type. Implemented.
- `DType`: F32, and for weight matrices BF16, Q8 and Q4 (ADR 0018). Q8 and Q4 are
  blocks of 32 inputs by 64 outputs with one BF16 scale per output, in the same
  layout for the CPU and the GPU. Only the decoders' matmul and embedding read
  them; every op works on F32.
- `Allocator`: injectable, borrowed, must outlive every Storage it allocated;
  `CpuAllocator` over aligned operator new at 64-byte alignment. Implemented.
- Backends (ADR 0004): what is dispatched is a whole sequence,
  `models::SequenceRunner`, not an op. Ops always run on the CPU.
- CPU kernels (`core/src/cpu/`, ADR 0009): matmul, the exp-based ops, softmax and
  rmsnorm pick a kernel at run time from what the CPU supports. Matmul is
  bit-identical to `ops::matmul_naive` with the same rounding, at any thread
  count, except for a NaN's payload and sign. Large matmuls share one process-wide thread pool, set with
  `ops::set_num_threads`. This is a choice inside the CPU backend, not the
  backend dispatch of ADR 0004.
- `sampling::Sampler` (ADR 0013): turns one row of F32 logits into a token. F64
  arithmetic with its own exp and generator, preallocated for one vocabulary
  size. Callers choose the parameters and never compute on logits themselves
  (ADR 0007 §7).
- `ModelDefinition`: not built. One architecture is supported, so `load_model`
  maps Qwen2 tensors straight to `DecoderWeights` (ADR 0014).

### Models layer (`models/`, ADRs 0006 and 0008)

- `models::attention`: scaled dot-product attention over head-major
  `[H, S, d]` inputs, composed from core ops. K and V may have fewer heads than
  Q (grouped-query).
- `models::block`: one pre-norm transformer layer. Weights are read-only views
  with optional q/k/v biases and optional norm gains.
- `models::decoder_forward` (ADR 0010): token ids to the logits of the last n
  positions. `DecoderWorkspace` holds every buffer in one allocation. The token
  matrix is kept once, as `[d_model, vocab]`, for both the embedding and a tied
  output head. It recomputes the whole sequence and is the reference for the
  cached decoder.
- `models::KvCache` and `models::CachedDecoder` (ADR 0016): one sequence's keys
  and values in one allocation, and a decoder that appends ids to it in chunks.
  Logits have the bits `decoder_forward` gives, for any division into calls.
  The decoder works on raw pointers (`core/src/raw_ops.hpp`, shared with the ops)
  and allocates nothing after construction.
- `models::load_model` (ADR 0014): a model directory to `DecoderWeights`. The set
  of tensors must be exactly the expected one. Matrices are transposed and held
  as `WeightType` says: as stored, F32, BF16, INT8 or INT4 (ADR 0018); vectors are
  F32. The files are read and converted in pieces of at most a few MiB, never
  mapped, so a smaller type never needs the memory of the F32 weights.
- The caller owns every buffer (`AttentionScratch`, `BlockScratch`, `out`), and
  all checks run before the first write.

- `models::SequenceRunner`: append ids, get the last logits, truncate. The CPU's
  is `CachedDecoder` with its `KvCache`; the GPU's is `metal::Decoder`.

### Backends (`accelerators/`, ADR 0004)

- `open_engine(auto | cpu | metal)` gives an `Engine`: where weights are
  allocated and how a `SequenceRunner` is made. An explicit choice fails if it
  cannot be met; only `auto` falls back, and gives the reason.
- `metal::Decoder` runs the whole step on the GPU: embedding, layers, KV cache,
  final norm, logits. One command buffer per chunk of ids; the CPU reads only the
  logits. The sequence advances only after a command buffer completed.
- `metal::Context::allocator()` makes shared `MTLBuffer`s, so the loader writes
  the weights where the GPU reads them: one copy.
- Kernels are compiled at run time from source embedded in the library, with safe
  math. They need the Apple7 GPU family and macOS 14. On other systems the same interface
  builds and says that Metal is unavailable.
- GPU results are held to F64 references by tolerance rows of their own; they do
  not have the CPU's bits.

### Model files (`formats/`, ADR 0011)

- `parse_json`, `load_model_config`, `load_generation_config`,
  `SafetensorsFile`, `TensorFiles` (one file, or shards with an index): every file is untrusted. Sizes, offsets and depth are
  checked before use, and any defect is a `ParseError`.
- `SafetensorsFile` reads the header when opened and tensor bytes on request; the
  file is never mapped. `convert_to_f32` and `transpose_to_f32` make F32 of them.
- A config setting that changes the math and is not implemented is an error, not
  a warning.
- `printable` escapes file text before it reaches a message or a terminal.

### Tokenizer (`text/`, ADR 0012)

- `text::Tokenizer`: immutable and shareable between threads. `encode` runs added
  tokens, NFC, the split pattern and byte-level BPE; `StreamDecoder` returns text
  as tokens arrive and never part of a character.
- A `tokenizer.json` that asks for anything not implemented is refused.
- `encode(text, false)` never yields a special token, whatever the file says. This
  is the boundary that keeps user text from forging chat turns.
- `text::ChatTemplate` (ADR 0015) renders the one chat template FORGE knows and
  refuses a model directory with any other.

### Command-line program (`cli/`, ADR 0015)

- Prompt, `ChatTemplate`, `Tokenizer::encode`, generation loop over a
  `LogitsSource`, `Sampler`, `StreamDecoder`, standard output.
- `DecoderSource` runs the engine's `SequenceRunner` and keeps the longest prefix
  the cache already holds, so a chat turn computes only what is new.
  `UncachedDecoderSource` (`--no-cache`) runs `decoder_forward` over the whole
  sequence for every token, for comparison.

### C interface and Rust crate (`ffi/`, ADRs 0007 and 0017)

- `ffi/include/forge_ffi.h`: a small C interface with opaque handles, status
  codes and per-step loans. No C++ exception or type crosses it. Token ids and
  logits cross, text does not.
- A model is loaded for a backend. A session owns a `SequenceRunner`, a `Sampler`
  and its ids, and
  shares the model, which lives until its last session is gone. A session
  allocates only when it is created.
- A loan is a value checked against the session's counters. Cancellation is a
  handle of its own, so a thread that cancels never touches a session.
- `ffi/rust/forge-ffi`: safe wrappers `Model`, `Session`, `Logits` and
  `CancelToken`. The scheduler and server that will use them do not exist yet.

## 4. Numerical validation strategy

- References are computed in F64 (NumPy, dev-side; hermetic vector files at
  test runtime per ADR 0003). Comparison promotes the kernel's F32 output to
  F64 before evaluating the per-row tolerance criterion. Per-op tolerance rows
  live as constexpr code in `tests/fixtures.hpp`; the ADR carries the schema
  and derivation.
- The real model is compared with an F64 reference written for FORGE
  (`tools/reference_qwen2.py`), and that reference with transformers (ADR 0014).
  Trusted external frameworks are used for
  validation only, never as the inference engine.

## 5. ADRs

- ADR 0001 — Repository bootstrap and coordination model (accepted)
- ADR 0002 — Tensor core interfaces, rev 2 (its header still says "proposed";
  implemented in `core/`)
- ADR 0003 — Numerical validation harness and tolerance criterion,
  criterion revision 1 (accepted; implemented in `tests/` + `tools/`)
- ADR 0004 — Backend dispatch and the Metal backend (accepted; implemented in
  `accelerators/`)
- ADR 0005 — RoPE layout, boundary and table contract (accepted; implemented as
  `ops::rope`)
- ADR 0006 — Attention composition (accepted; implemented in `models/`)
- ADR 0007 — Rust integration and the C interface (its header still says
  "proposed"; the C interface, Rust crate and CI parts are implemented, the
  scheduler and server are not)
- ADR 0008 — Block interface for grouped-query attention and q/k/v biases
  (accepted; implemented in `models/`)
- ADR 0009 — CPU kernels and threading (accepted; implemented in
  `core/src/cpu/`)
- ADR 0010 — Decoder composition, norm gains and workspace (accepted;
  implemented in `models/`)
- ADR 0011 — Model file formats and trust model (accepted; implemented in
  `formats/`)
- ADR 0012 — Tokenizer (accepted; implemented in `text/`)
- ADR 0013 — Sampling (accepted; implemented in `core/src/sampling.cpp`)
- ADR 0014 — Model loading and validation (accepted; implemented in `models/` and
  `tools/`)
- ADR 0015 — Chat template, generation loop and command-line program (accepted;
  implemented in `text/` and `cli/`)
- ADR 0016 — KV cache and cached decoder (accepted; implemented in `models/`)
- ADR 0017 — Runtime surface of the C interface, amends ADR 0007 (accepted;
  implemented in `ffi/`)
- ADR 0018 — Weight types and quantization (accepted; implemented in `core/`,
  `models/` and `accelerators/`)
- Research notes: `docs/research/tensor-core-alternatives-vs-adr-0002.md`
  (PyTorch/ggml comparison), `docs/research/rust-cpp-boundary-ecosystem.md`
  (language splits in other engines); benchmarks under `docs/benchmarks/`.
