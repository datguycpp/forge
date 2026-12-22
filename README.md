# FORGE

A custom, modular, cross-platform LLM inference engine. FORGE executes existing
open-weight language models on consumer hardware using its own tensor
computation and transformer execution engine — no third-party inference engine
(llama.cpp, vLLM, MLX, Ollama) is used to perform inference.

## Status

Phase 1 complete (2026-12-22). The repository contains a working tensor
computation core (`core/`: tensor/shape/stride/dtype, injectable allocator,
seven M1 ops — add, mul, sigmoid, silu, matmul, softmax, rmsnorm — all with
contract tests), the ADR 0003 numerical validation harness (hermetic vector
files, criterion, drift sentinel, 25-case vector batch), an M1 performance
baseline (`lab/`, `docs/benchmarks/`), and CI on ubuntu/macos/sanitizers/format
(100 tests green). Next: Phase 2 — the transformer implementation. See
[ROADMAP.md](ROADMAP.md) for milestones and [TASKS.md](TASKS.md) for the
current task board.

## Repository layout (target)

| Directory | Responsibility |
|-----------|----------------|
| `core/` | Tensor abstractions, shapes/strides/dtypes, memory, numerical ops, transformer blocks, graph execution |
| `models/` | Model architecture definitions (Llama/Qwen/Mistral families, later MoE) |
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
