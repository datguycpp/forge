# FORGE

A custom, modular, cross-platform LLM inference engine. FORGE executes existing
open-weight language models on consumer hardware using its own tensor
computation and transformer execution engine — no third-party inference engine
(llama.cpp, vLLM, MLX, Ollama) is used to perform inference.

## Status

Bootstrap. The repository currently contains project documentation, the
roadmap, the task board, and the build/CI skeleton. No inference code yet.
See [ROADMAP.md](ROADMAP.md) for milestones and [TASKS.md](TASKS.md) for the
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
