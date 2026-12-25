# FORGE

A custom, modular, cross-platform LLM inference engine. FORGE executes existing
open-weight language models on consumer hardware using its own tensor
computation and transformer execution engine — no third-party inference engine
(llama.cpp, vLLM, MLX, Ollama) is used to perform inference.

## Status

Phases 1 to 7 are complete: the tensor library, the transformer, loading a
pretrained model, generating text, cached inference, the Apple GPU, and
quantization. FORGE runs Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct on the CPU
or on the GPU of an Apple silicon Mac, from the command line or from Rust, with
weights in F32, BF16, INT8 or INT4.

What works today:

- **`core/`**: tensors, shapes, strides, an injectable allocator, and the ops
  add, mul, scale, sigmoid, silu, swiglu, matmul, softmax, rmsnorm, embed and
  rope. Matmul, the exp-based ops, softmax and rmsnorm have vectorized CPU
  kernels chosen at run time (ADR 0009); measurements are in
  [docs/benchmarks/](docs/benchmarks/).
- **`core/` sampling**: greedy, temperature, top-k, top-p and repetition penalty,
  reproducible from a seed (ADR 0013).
- **`models/`**: a decoder from token ids to logits, with the structure Qwen2.5
  uses: grouped-query attention, q/k/v biases, norm gains, tied embeddings (ADR
  0010), the same decoder with a KV cache and identical output (ADR 0016), and a
  loader for the published model files (ADR 0014).
- **`formats/`**: readers for JSON, `config.json` and Safetensors files, one file or
  shards, with conversion between BF16 and F32 (ADR 0011).
- **`text/`**: the Qwen2.5 tokenizer, read from the model's `tokenizer.json`, with
  the same ids as the reference (ADR 0012).
- **`accelerators/`**: the choice of backend, and the whole decoder in Metal
  compute kernels on one shared copy of the weights (ADR 0004).
  [CPU and GPU compared](docs/benchmarks/2026-12-25-metal.md).
- **Weight types**: BF16, INT8 and INT4 matrices on the CPU and the GPU, converted
  while loading (ADR 0018).
  [What each costs and saves](docs/benchmarks/2026-12-26-quantization.md).
- **`cli/`**: the `forge` program, for single prompts and chat (ADR 0015).
- **`ffi/`**: a C interface and a Rust crate that load a model and run sessions
  on it (ADR 0017). It works on token ids; there is no scheduler or server yet.
- **Validation**: every op and every stage of the decoder is compared with F64
  references (ADR 0003).
- **CI**: Linux and macOS builds, address, undefined-behaviour and thread
  sanitizers, Rust tests and format checks.

See [ROADMAP.md](ROADMAP.md) for milestones and [TASKS.md](TASKS.md) for the
current task board.

## Repository layout (target)

| Directory | Responsibility |
|-----------|----------------|
| `core/` | Tensor abstractions, shapes/strides/dtypes, memory, numerical ops, graph execution |
| `models/` | Attention and transformer blocks, model architecture definitions (Llama/Qwen/Mistral families, later MoE) |
| `ffi/` | C interface and the Rust crate that uses it |
| `formats/` | Weight loading: Safetensors first, then GGUF |
| `text/` | Tokenizer and chat template |
| `cli/` | The `forge` command-line program |
| `runtime/` | Inference lifecycle, KV cache, scheduling, continuous batching, sessions |
| `accelerators/` | Choice of backend; Metal (CUDA later) |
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

Tests that need the real Qwen2.5-0.5B-Instruct files are skipped unless
`FORGE_MODEL_DIR` names a directory that holds them:

```sh
FORGE_MODEL_DIR=/path/to/qwen2.5-0.5b-instruct ctest --test-dir build
```

The per-layer check of the real model also needs `FORGE_REFERENCE_DIR`, an F64
reference of about 4.3 GB made by `tools/reference_qwen2.py` (ADR 0014).

On a Mac the GPU tests run by themselves; elsewhere they skip. `FORGE_REQUIRE_METAL=1`
makes a missing GPU a failure. With both directories set, the real model is also
checked on the GPU, which takes about two minutes.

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

A whole generation from Rust, on token ids (`forge --print-ids` shows a prompt's):

```sh
FORGE_CORE_LIB_DIR=$PWD/build cargo run --release --locked \
  --manifest-path ffi/rust/forge-ffi/Cargo.toml --example generate -- \
  /path/to/qwen2.5-0.5b-instruct --ids 9707,11,1879 --greedy --max-new 32
```

## Run

`forge` needs the published files of Qwen2.5-0.5B-Instruct or
Qwen2.5-1.5B-Instruct in one directory: `config.json`, `generation_config.json`,
`tokenizer.json`, `tokenizer_config.json` and `model.safetensors`, or its shards
with `model.safetensors.index.json`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target forge_cli
build/forge --model /path/to/qwen2.5-0.5b-instruct --prompt "What is the capital of France?"
build/forge --model /path/to/qwen2.5-0.5b-instruct    # chat: /reset, /exit
```

The program uses the Apple GPU when there is one (macOS 14 or later). `--backend
cpu` or `--backend metal` chooses; `--stats` shows what ran. `build/forge --help`
lists the options.

`--weights` chooses how the weights are held. The default keeps the BF16 of the
published files and changes nothing in the output. For Qwen2.5-0.5B on an Apple M4:

| `--weights` | weights | tokens/s, CPU / GPU | perplexity (WikiText-2), CPU / GPU |
|---|---|---|---|
| `f32` | 1,884 MiB | 43 / 45 | 16.24 / 16.24 |
| `bf16` (default) | 942 MiB | 68 / 68 | 16.24 / 16.24 |
| `int8` | 500 MiB | 137 / 136 | 16.27 / 16.23 |
| `int4` | 381 MiB | 155 / 160 | 17.31 / 17.26 |

`int8` changes the output slightly, `int4` clearly. Long prompts are not read faster
with them. The 1.5B model, prompt lengths and sample answers are in the
[report](docs/benchmarks/2026-12-26-quantization.md).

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
