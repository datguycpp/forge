# FORGE

A custom, modular, cross-platform LLM inference engine. FORGE executes existing
open-weight language models on consumer hardware using its own tensor
computation and transformer execution engine — no third-party inference engine
(llama.cpp, vLLM, MLX, Ollama) is used to perform inference.

## Status

Phase 1 is complete (2026-12-22). Phase 2, the transformer implementation, is in
progress. FORGE cannot load or run a pretrained model yet.

What works today:

- **`core/`**: tensors, shapes, strides, an injectable allocator, and the ops
  add, mul, scale, sigmoid, silu, swiglu, matmul, softmax, rmsnorm, embed and
  rope. Matmul, the exp-based ops, softmax and rmsnorm have vectorized CPU
  kernels chosen at run time (ADR 0009); measurements are in
  [docs/benchmarks/](docs/benchmarks/).
- **`models/`**: attention and a pre-norm transformer block, with grouped-query
  attention and optional q/k/v biases, the attention layout Qwen2.5 uses.
- **`ffi/`**: a C interface and a Rust crate that uses it. This is a proof of
  the boundary against a stub backend, not a runtime.
- **Validation**: every op and every stage of the block is compared with F64
  references (ADR 0003).
- **CI**: Linux and macOS builds, address, undefined-behaviour and thread
  sanitizers, Rust tests and format checks.

Still missing from Phase 2: the assembled decoder (embedding, a stack of
blocks, final norm, logits) and its validation. See [ROADMAP.md](ROADMAP.md) for
milestones and [TASKS.md](TASKS.md) for the current task board.

## Repository layout (target)

| Directory | Responsibility |
|-----------|----------------|
| `core/` | Tensor abstractions, shapes/strides/dtypes, memory, numerical ops, graph execution |
| `models/` | Attention and transformer blocks, model architecture definitions (Llama/Qwen/Mistral families, later MoE) |
| `ffi/` | C interface and the Rust crate that uses it |
| `formats/` | Weight loading: Safetensors first, then GGUF |
| `runtime/` | Inference lifecycle, KV cache, scheduling, continuous batching, sessions |
| `accelerators/` | CPU (first), Metal, CUDA backends |
| `server/` | HTTP API, OpenAI-compatible endpoints, streaming |
| `lab/` | Benchmarks, profiling, numerical comparison tools |
| `tools/` | Weight conversion, model inspection (Python) |
| `tests/` | Unit, numerical, integration and regression tests |
| `docs/` | ADRs, benchmark reports, research notes |

These directories do not all exist yet; they are created as code lands.

## Build

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build
```

### Rust FFI crate (R-5, ADR 0007 §6)

The Rust side (`ffi/rust/forge-ffi`) builds standalone with cargo against the
C++ archives built by CMake, located through `FORGE_CORE_LIB_DIR` (see the
crate's `build.rs`). The toolchain is pinned in `rust-toolchain.toml` (rustup
honors it; CI uses the same pin).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel --target forge_ffi
FORGE_CORE_LIB_DIR=$PWD/build cargo test --locked \
  --manifest-path ffi/rust/forge-ffi/Cargo.toml
```

## Development environment

Initial target: Apple Silicon Mac (24 GB unified memory). Portable by design;
the CPU backend comes first so nothing waits on GPU work.

## Docs

- [ROADMAP.md](ROADMAP.md) — milestones and progress
- [TASKS.md](TASKS.md) — active task board
- [ARCHITECTURE.md](ARCHITECTURE.md) — system design
- [CONTRIBUTING.md](CONTRIBUTING.md) — engineering standards and team coordination rules
- [CHANGELOG.md](CHANGELOG.md)
- [docs/design-decisions/](docs/design-decisions/) — architecture decision records
