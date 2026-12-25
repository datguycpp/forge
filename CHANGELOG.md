# Changelog

All meaningful changes to FORGE are documented here. Format based on
[Keep a Changelog](https://keepachangelog.com/); version 0.x until the first
inference-capable release.

## [Unreleased]

### Added
- Ops: `scale` (F-11), `swiglu` (F-12), `embed` (F-9) and `rope` (F-10, ADR
  0005).
- Models layer: `models::attention` (F-11, ADR 0006) and `models::block`
  (F-13), with grouped-query K/V heads and optional q/k/v biases (ADR 0008).
- Vector cases for the new ops, the attention pipeline and the two-layer block.
- C interface `forge_ffi.h` and a Rust crate over it (R-2, R-5, ADR 0007). It
  loads a model and runs sessions: prefill, decode, sampling, logits by loan, and
  cancellation from another thread (R-6, ADR 0017). The crate's `generate` example
  runs a whole generation.
- Matmul reference and thread controls: `ops::matmul_naive`,
  `ops::matmul_rounding`, `ops::set_num_threads` and `ops::num_threads` (F-15,
  ADR 0009).
- Build options `FORGE_ENABLE_SME2`, `FORGE_ENABLE_TSAN` and
  `FORGE_BENCH_ACCELERATE`, and accuracy tools in `lab/` (F-15).
- CI: Rust tests, clippy and rustfmt on Linux, Rust tests on macOS, the C
  interface under ASan/UBSan, the C++ tests under ThreadSanitizer, and an
  automatic re-run when no macOS runner is available (I-6).
- Assembled decoder, `models::decoder_forward`: token ids to logits over a
  caller-owned `DecoderWorkspace`, with tied or separate output weights (F-16,
  ADR 0010), and the learned RMSNorm gains that Qwen2 needs (F-14).
- Sampling in the core, `forge::sampling::Sampler`: greedy, temperature, top-k,
  top-p, repetition penalty and a seeded draw (F-20, ADR 0013). The same logits,
  seed and history give the same token on every platform.
- Formats library `forge::formats`: a strict JSON parser, model and generation
  config, a read-only Safetensors reader, and BF16 to F32 conversion with an
  optional transpose (F-17, ADR 0011). Files are treated as untrusted input.
- Text library `forge::text`: the byte-level BPE tokenizer of Qwen2.5, read from
  the model's `tokenizer.json`, with streaming decode (F-18, ADR 0012).
  `tools/compare_tokenizer.py` compares it with the reference tokenizers.
- Model loading, `models::load_model`: a Qwen2 model directory to F32
  `DecoderWeights` (F-19, ADR 0014), with tools that make an F64 reference and
  compare it, two tiny models for CI, and the rows `model_hidden` and
  `model_logits`.
- The `forge` command-line program: one-shot prompts and interactive chat with
  Qwen2.5-0.5B-Instruct, streamed, with sampling options and statistics (F-21,
  ADR 0015). `tools/compare_generation.py` compares it with transformers.
- KV cache and `models::CachedDecoder` with separate `prefill` and `decode`
  (F-22, ADR 0016). Their logits have the same bits as the uncached decoder's.
  Nothing is allocated after construction, and a call can be cancelled between
  layers.
- Metal backend (F-23, F-24, ADR 0004): the whole decoder with its KV cache on the
  Apple GPU, on one copy of the weights in shared memory. `forge --backend
  auto|cpu|metal`, Rust `Model::load_on`, and statistics from completed command
  buffers. The tolerance row `metal_model_logits` and `forge_metal_info`.
- Weight matrices in BF16, INT8 or INT4 on the CPU and the GPU (F-28, F-30, F-31,
  ADR 0018): `forge --weights auto|f32|bf16|int8|int4`, Rust `Model::load_with`.
  INT8 and INT4 change the output and are only used when asked for.
- Models split over several Safetensors files (F-29).
- Lab program `forge_quality`: divergence, agreement and perplexity of a weight
  type, and a report on what each costs and saves on two models (F-32,
  `docs/benchmarks/2026-12-26-quantization.md`).
- Lab program `forge_layout_copies` with a report on what the block's layout
  copies cost (I-5), and a research note on backend dispatch (P-2).

### Changed
- Weights stored as BF16 stay BF16 in memory: half the memory, and on the CPU the
  same bits as before (F-30). `--weights f32` gives the old behaviour.
- The Metal backend needs macOS 14 (F-31).
- `forge_model_load` takes the backend and the weight type, `forge_model_info_t`
  has new fields and `forge_session_stats` is new (F-24, F-30).
- The `forge` program uses the KV cache, and a chat turn only computes what is new
  in it (F-22). `--no-cache` recomputes everything on the CPU, with the same output
  as `--backend cpu`.
- A `generation_config.json` whose temperature, top-p or repetition penalty is so
  small that it becomes zero as a float is refused (R-6).
- An undefined-behaviour report now fails the sanitizer build's tests (F-22).
- CI uses `actions/checkout` v7 (I-7), and runs the sanitized C++ tests four at a
  time (F-18).
- F-15: `matmul` uses blocked kernels for SME2, NEON, AVX2+FMA, SSE2 or portable
  C++, chosen at run time. On an Apple M4, one Qwen2.5-0.5B-sized block went
  from 12.8 ms to 0.71 ms at sequence length 1, and from 6.32 s to 15.5 ms at 512
  (`docs/benchmarks/2026-12-25-cpu-kernels.md`).
- F-15: matmul rounding is now defined: fused on arm64 and on x86-64 with
  AVX2+FMA, multiply then add elsewhere. It used to depend on the compiler, so
  low-order bits can differ from before.
- F-15: `sigmoid`, `silu`, `swiglu` and `softmax` use FORGE's own exp instead of
  the C library's. `softmax` and `rmsnorm` sum in a fixed 16-lane order. Results
  can differ in the low-order bits; no tolerance changed.
- F-15: `forge_core` now links the platform's thread library.

### Fixed
- A model file that another process shortens while it is loading gives an error
  instead of killing the process: the loader reads the weights and no longer maps
  the file (F-27). Peak memory while loading Qwen2.5-0.5B falls from 3.01 GB to
  2.04 GB.
- R-5: the Rust crate links on macOS. `build.rs` now picks the C++ runtime from
  the target platform instead of always using `stdc++`.
- R-2: `forge_loan_take` now checks strided views against the buffer size. It
  used to accept strides that reach past the end of the buffer.
- R-2: no exception can cross the C interface, and a failed `forge_loan_take`
  leaves the previous loan usable.
- F-10: `rope` rejects scratch buffers that overlap its inputs, its output or
  each other. Some overlaps used to corrupt an input or the output silently.
- F-7: the test vector reader returns aligned data.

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

## Bootstrap (before 0.1.0)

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
