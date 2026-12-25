# ROADMAP

Direction, not a schedule. A milestone is complete only when its exit criteria
are verified by tests or measurements — never merely because code was written.

## Phase 1: Foundations — DONE (2026-12-22, main `df42a29`, 100 tests)

Build a reliable tensor computation library.

- [x] Repository established, docs scaffolded, build/CI skeleton
- [x] Tensor abstraction: shape, stride, dtype system (F-2, ADR 0002)
- [x] Memory allocation strategy (F-3, injectable `Allocator` seam)
- [x] Basic tensor operations (element-wise, softmax, RMSNorm primitives — F-4, F-6)
- [x] Matrix multiplication (F-5, naive i-j-k reference)
- [x] Numerical validation harness (C++ results vs F64 NumPy references;
  hermetic vector files per ADR 0003 — PyTorch comparison arrives at Phase 3
  for model-level forward passes)
- [x] Automated tests in CI (ubuntu/macos/sanitizers/format; 100 tests green)

Exit criteria verified per the Phase 1 exit checklist
(`docs/phase-1-exit-checklist.md`): tensor computation library with numerical
tests against F64 references, running in CI, plus the I-4 benchmark baseline
(`docs/benchmarks/2026-12-22-m1-baseline.md`).

**Exit criteria:** ~~A reliable tensor computation library with numerical tests
against trusted references, running in CI.~~ Met.

## Phase 2: Transformer implementation — DONE (2026-12-25)

Embeddings, RMSNorm, RoPE, attention, SwiGLU, transformer blocks. Validated
forward pass with intermediate outputs checked against reference.

- [x] Embeddings (F-9)
- [x] RoPE (F-10, ADR 0005)
- [x] Attention (F-11, ADR 0006)
- [x] SwiGLU (F-12)
- [x] Transformer block with grouped-query attention and q/k/v biases, every
  stage checked against F64 references over two layers (F-13, ADR 0008)
- [x] RMSNorm reuse audit (F-14): the learned gains of Qwen2's norms were
  missing and are now applied
- [x] Assembled decoder: embedding, a stack of blocks, final norm and logits,
  with validated intermediate outputs (F-16, ADR 0010)

**Exit criteria:** ~~A working decoder-only transformer with validated
intermediate outputs.~~ Met: every stage of two decoder cases is scored against
F64 references by its own row, the wiring is checked bit for bit, and the
logits are compared end to end (`forge_models_tests`). The weights are random;
the pretrained model is Phase 3.

## Phase 3: Pretrained model support — DONE (2026-12-25)

Config parsing, Safetensors loading, tokenizer integration, weight mapping.
Initial target: **Qwen2.5-0.5B-Instruct**. Validate against a trusted
reference implementation.

- [x] JSON, config and Safetensors readers, BF16 to F32 at load (F-17, ADR 0011)
- [x] Tokenizer with ids equal to the reference's (F-18, ADR 0012)
- [x] Weight mapping and validation of the real model (F-19, ADR 0014)

**Exit criteria:** ~~Load and execute a real pretrained model.~~ Met:
Qwen2.5-0.5B-Instruct loads from its published files. Hidden states after every
layer and logits match an F64 reference within their rows over 9 prompts of 1 to
2048 tokens, and the most likely token is the same at all 3317 positions. The
reference agrees with transformers 5.27.1 in float64. Measured on an Apple M4;
CI repeats the check on two tiny models, not on the real one.

## Phase 4: Text generation — DONE (2026-12-25)

Autoregressive decoding, greedy/temperature/top-k/top-p sampling, EOS
handling, chat templates, local CLI.

- [x] Sampling (F-20, ADR 0013)
- [x] Chat template, generation loop and the `forge` program (F-21, ADR 0015)

**Exit criteria:** ~~Generate text from a pretrained model using only FORGE.~~
Met: `forge` answers prompts and holds a chat with Qwen2.5-0.5B-Instruct. With
greedy decoding its token ids equal those of transformers 5.27.1 for 26 prompts
at two repetition penalties, up to 64 new tokens each (Apple M4). Every token
still recomputes the whole sequence; the KV cache is Phase 5.

## Phase 5: Runtime optimization — DONE (2026-12-25)

KV caching, prefill/decode separation, memory optimization, reusable buffers.

- [x] KV cache, prefill and decode, bit-identical to the uncached decoder (F-22,
  ADR 0016)
- [x] C interface and Rust wrappers over it, and the measurements (R-6, ADR 0017)

Runtime language: Rust (ADR 0007). Blood was checked again at the start of the
phase and is not ready. See "Runtime language" in [TASKS.md](TASKS.md).

**Exit criteria:** ~~Correct cached inference with measured improvements.~~ Met:
cached logits have the same bits as uncached ones, and greedy ids equal those of
transformers 5.27.1 in 16 long runs (up to 320 new tokens, prompts up to 3519
tokens, two repetition penalties), from the CLI and from Rust. On an Apple M4,
decoding after a 901-token prompt went from 1.1 to 37 tokens per second
([report](docs/benchmarks/2026-12-25-kv-cache.md)). Prefill is as fast as before.
Scheduling, batching and serving are later phases.

## Phase 6: Hardware acceleration — DONE (2026-12-25)

CPU optimization (SIMD, Accelerate), Metal compute kernels, GPU memory
management, backend dispatch.

The CPU part was brought forward at the user's request (F-15, ADR 0009,
2026-12-25): SME2, NEON, AVX2 and SSE2 kernels with a thread pool. Accelerate
was measured and is not used, because its summation order is undocumented.

- [x] Metal device layer and first kernels (F-23, ADR 0004)
- [x] The decoder with its KV cache on the GPU, choice of backend (F-24)
- [x] CPU and GPU compared, default chosen (F-25,
  [report](docs/benchmarks/2026-12-25-metal.md))

**Exit criteria:** ~~Correct inference using the Apple GPU.~~ Met on an Apple M4
with Qwen2.5-0.5B-Instruct: at 3317 positions, each computed in a prompt and as a
single step, the GPU's logits are within their row of the F64 reference and the
most likely token is the same. Greedy ids equal those of transformers 5.27.1 in
68 runs (16 of up to 320 new tokens, prompts up to 3519 tokens, two repetition
penalties). The first token of a 901-token prompt comes after 0.44 s instead of
0.79 s; decoding is limited by memory bandwidth and about as fast as on the CPU.
CI runs the kernels and small models on a virtual GPU, not the real model.

## Phase 7: Quantization — DONE (2026-12-26)

FP16/BF16, INT8, INT4, quantized matmul, accuracy/performance comparisons.

- [x] Weight types, quantizer, BF16, Q8 and Q4 matmul on the CPU (F-28, ADR 0018)
- [x] Models split over several files (F-29)
- [x] Conversion while loading, choice of weight type (F-30)
- [x] BF16, Q8 and Q4 on the GPU (F-31)
- [x] Quality and speed measured on two models, default chosen (F-32,
  [report](docs/benchmarks/2026-12-26-quantization.md))

FP16 was left out: it is as large as BF16 and changes weights that are stored as
BF16.

**Exit criteria:** ~~Quantized models with measured memory and quality
trade-offs.~~ Met with Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct on an Apple
M4, on the CPU and the GPU. BF16 has the same output as F32 in half the memory and
is the default. INT8 takes 27 % of the memory of F32 and raises perplexity by at
most 0.4 %; INT4 takes 19 to 20 % and raises it by 5 to 7 %. Both write about three
to four times as many tokens per second as F32, but do not read long prompts faster
on the CPU.

## Phase 8: Inference serving — PLANNED

HTTP server, OpenAI-compatible API, streaming, multiple sessions, cancellation.

**Exit criteria:** Other applications can use FORGE as a local inference service.

## Phase 9: Advanced inference — RESEARCH

Continuous batching, paged KV cache, FlashAttention-style algorithms,
speculative decoding, operator fusion, graph optimization.

**Exit criteria:** Demonstrable, measured improvements over earlier FORGE.

## Phase 10: Distributed inference — RESEARCH

Tensor parallelism, model partitioning, multi-device execution. Explicitly
non-goal until single-device execution works end to end.

**Exit criteria:** Inference across multiple devices.

## Experiment: Apple Neural Engine — PLANNED

After the phases above, not before. Run one transformer block on the Apple
Neural Engine (ANE) through a public Apple framework: Core ML, or its successor
Core AI, which is in the macOS 27.3 SDK. Compare speed, power and accuracy with
the Metal and CPU backends.

- **Go or no-go:** it becomes an optional backend only if it clearly saves power
  at acceptable speed and accuracy. It is never the default.
- **To check then:** there is no public interface for programming the ANE
  directly; the framework decides where work runs; fixed shapes suit it best;
  16-bit arithmetic needs tolerance rows of its own. How much control Core AI
  gives has not been checked.
- **Own-engine rule:** the maths would run in Apple's framework instead of FORGE's
  kernels. An ADR on how that fits comes first.
- Private Apple interfaces are not used in the product.
