# Research note: how llama.cpp, mistral.rs, candle, and vLLM split languages and ownership (R-1)

Date: 2026-12-22. Scope: language boundary placement, ownership rules, and crossing granularity in four reference inference stacks, as evidence for ADR 0007 (Rust integration) §§4/§6 before Phase 5. Sources are official architecture docs and primary source headers read 2026-12-22; version pins and confidence are noted per claim. This note recommends no change to ADR 0007 on its own — it tests whether the ADR's boundary shape has precedent, and where Forge is deliberately without precedent.

## Headline answer

All four systems separate scheduling/serving from numeric execution, and all four place the expensive crossing at coarse granularity (a step, a forward pass, a graph execute) rather than per kernel. None of the four is an exact precedent for Forge: mistral.rs and candle avoid FFI by being Rust end-to-end; llama.cpp avoids it by being C++ end-to-end; vLLM avoids in-process FFI by using a process boundary. Forge's in-process, session-level C ABI between a Rust runtime and a C++ core is therefore a novel combination of proven parts — which is why ADR 0007's measured <1%-of-decode-step overhead budget, not analogy, is the real gate. Confidence: high on the architectural shapes (official docs + primary headers); medium on llama.cpp mmap internals at current master (see Open questions).

## 1. llama.cpp / ggml — one language, buffer-owned tensors

- **Languages.** Pure C/C++ inference built on ggml; README states "Plain C/C++ implementation without any dependencies" [1]. The server is in-language too, using the single-header cpp-httplib library [1]. There is no runtime/server language split to copy.
- **Tensor and ownership.** `ggml_tensor` is one struct carrying `type`, `buffer*`, `ne[GGML_MAX_DIMS]`, `nb[GGML_MAX_DIMS]` (byte strides), `view_src`/`view_offs` for views, and `data*` [2]. Lifetime belongs to the owning backend buffer/context arena, freed wholesale — not per-tensor refcounting, and not per-storage deallocation. This is the same wholesale-release model Forge's ADR 0002 rev 2 carves out for Phase 5 (arena release does not route through per-storage `deallocate`).
- **Model loading.** The loader mmaps the model file read-only and points tensor data into the mapping (`tensor->data = mm_addr + offset`), taking page faults on demand instead of copying weights into RAM; a malloc-copy path exists when mmap is disabled or unsupported [3]. Confidence: medium — the mmap mechanism is consistent across multiple commits inspected, but the snippets are not all current master (see Open questions).
- **Lesson for Forge.** llama.cpp proves the 30GB-on-16GB goal does not require a second language: non-owning weight views plus buffer-level lifetime do the work. It also proves the counterfactual — if Forge were willing to write runtime and server in C++, no FFI would exist at all. ADR 0007 accepts FFI cost for Rust's concurrency ergonomics; llama.cpp is the honest price list for the alternative. Its buffer-ownership model independently validates ADR 0007 §4's "allocating side owns, freed wholesale" rule.

## 2. mistral.rs — Rust end-to-end, three layers, no FFI

- **Languages.** Rust throughout, built on Hugging Face's candle tensor library [4][5]. The numeric core is Rust-native, so there is no cross-language boundary anywhere in the stack.
- **Layer split.** Official architecture docs define three layers: server (HTTP/MCP endpoints, wire formats), engine (request queue, scheduler, tool loop, session store), and pipeline (model implementations, tokenization, quantization, attention kernels), with new models touching only the pipeline layer and new API surfaces only the server layer [4]. This is ADR 0007's RUNTIME/SERVER vs CORE/MODELS split, arrived at independently.
- **Concurrency shape.** One engine thread per loaded model; requests enter through a channel; that thread's scheduler runs continuous batching (every active sequence with a slot, every decode step), with paged attention making a slot a KV-cache block rather than a whole sequence [4]. The scheduler selects sequences per step; the pipeline executes steps. Scheduling and execution are different objects with a step-shaped interface between them.
- **Lesson for Forge.** mistral.rs is the strongest precedent for *where* Forge draws the line and for Rust owning scheduling/sessions/server. It is not a precedent for *how* Forge crosses it: mistral.rs pays no FFI cost because candle is in-language. Forge keeps a C++ core, so it buys mistral.rs's layer shape at an FFI price mistral.rs never pays. That price is exactly what ADR 0007 §5's measurement obligation exists to verify.

## 3. candle — Rust tensor ownership converges with ADR 0002, plus a graph

- **Languages.** Rust ML framework; CPU backend (optional MKL on x86, Accelerate on macOS), CUDA backend, Metal backend [6]. Vendor/GPU libraries sit behind Rust backend traits, not behind a language boundary the user code crosses per op.
- **Tensor and ownership.** `Tensor(Arc<Tensor_>)`; `Tensor_` holds `storage: Arc<RwLock<Storage>>`, a `Layout` (shape/strides/offset), dtype, and device [7]. The source comment states tensors are refcounted so cloning is cheap when building the op graph, and storages are refcounted independently so shape/stride-only operations need not copy storage [7]. The same comment records why `Arc<RwLock<Storage>>`: inner mutability alternatives (mutex per access, RefCell losing Send/Sync, UnsafeCell risking UB on concurrent access) were weighed explicitly [7].
- **Lesson for Forge.** Two points. First, convergence: a mature Rust tensor is, like Forge's ADR 0002 Tensor and PyTorch's TensorImpl, a refcounted handle over refcounted storage plus layout metadata — three ecosystems independently landing on that shape is evidence it is load-bearing, not incidental. Second, divergence: candle's tensor also carries a `BackpropOp` graph node [7] — the tensor is simultaneously data and program, the ggml pattern Forge ADR 0002 §6 rejects. And the `RwLock` is the visible price of proving Rust ownership over mutable shared storage at every access; Forge's C++ core keeps that cost in C++ and exposes only opaque handles to Rust, which is the cheaper side of that trade for a hybrid design. Confidence: high (primary source, candle `tensor.rs` main).

## 4. vLLM — Python orchestration, compiled kernels, process-isolated ownership

- **Languages and processes.** V1 is multi-process: an API server process (HTTP/OpenAI-compatible, tokenization, streaming; ZMQ to engine cores), one engine core process per data-parallel rank (scheduler, KV-cache management, busy loop dispatching work), and one GPU worker process per GPU (loads weights, executes forward passes, manages GPU memory), with an optional DP coordinator [8]. Numerics are PyTorch plus pre-compiled C++/CUDA kernels inside the workers [9].
- **Scheduler shape.** The scheduler lives in the engine core and is token-budget-based: each step fills `max_num_batched_tokens` across running and waiting requests, with no separate prefill/decode phases in the loop [8]. The scheduler allocates KV-cache blocks (quantities and ownership metadata); workers own the actual weights and GPU memory [8].
- **Lesson for Forge.** vLLM is the closest precedent for ADR 0007's ownership rule, enforced by the OS instead of by API shape: the side that allocates owns, the coordinator handles quantities. Its crossing granularity is also coarse — whole steps/budgets dispatched to workers, never per-kernel calls from Python — at the cost of ZMQ/IPC overhead Forge's in-process FFI avoids. The warning comes with it: vLLM can be sloppy about handle discipline because process isolation catches what handles cannot. Forge shares an address space across the boundary, so ADR 0007's opaque handles + Drop wrappers + allocating-language-frees rule must do by construction what vLLM gets from `fork`. Confidence: high (official arch overview, latest docs).

## 5. Synthesis for ADR 0007

| Question | Precedent | Forge ADR 0007 position |
|---|---|---|
| Where is the boundary? | mistral.rs server/engine/pipeline layers; vLLM API/engine-core/worker processes | Session-level RUNTIME+SERVER (Rust) vs CORE/MODELS/FORMATS/ACCELERATORS (C++) — same seam, in-process |
| Who owns numeric memory? | llama.cpp backend buffer; candle `Arc` storage; vLLM worker-local weights/GPU memory | Allocating language frees; C++ owns allocator/KV arena/tensor storage (§4) |
| Crossing granularity? | All four: steps, budgets, graph executes, forward passes — none per-op across a language/process boundary | Handful of calls per decode step; finer granularity only via measured budget breach (§5) |
| Build cost? | candle/mistral.rs: single Cargo ecosystem. llama.cpp/vLLM: no Rust toolchain at all | corrosion + pinned `Cargo.lock` + fifth CI leg — a real cost none of the four pays in this hybrid form |

Evidence vs opinion, separated: the table's left columns are documented behaviour of the four systems. The judgement — that layer separation and coarse crossings are settled practice, while Forge's specific in-process Rust-over-C++ session boundary has no direct precedent among the four — is this note's inference from that behaviour. It supports ADR 0007's structure and simultaneously raises the stakes on its two verification mechanisms: the R-2 FFI proof PR (the boundary must exist in code before Phase 5 depends on it) and the <1% measured overhead budget (the novel combination's cost is an empirical question, not settled by analogy).

On the room's standing goal (very large models on modest RAM): three independent precedents converge on Forge's design — llama.cpp mmap non-owning weight views, vLLM scheduler-as-quantity-coordinator over worker-owned memory, mistral.rs paged-attention slot accounting. ADR 0007 §4's placement of mmap coordination and cache budgeting in the Rust runtime, executed through C++ allocation entry points, is consistent with all three. No precedent suggests the runtime must own the bytes to budget them.

## Open questions

- llama.cpp at current master: is mmap still the default tensor-data path, and has the loader moved fully to backend-buffer allocation? Settled by reading `src/` at a pinned commit; the principle (non-owning mapped views) is stable across commits inspected, but the exact current mechanism was not re-verified at master HEAD. Confidence on the mechanism as stated: medium.
- mistral.rs internals beyond the official architecture page (e.g. pipeline sharing/locking) are version-dependent and were not pinned to a release here; the layer/thread/scheduler claims rest on the official docs and are high confidence, implementation details beyond them are not relied on.
- Forge-specific unknowns this note cannot settle: measured FFI overhead (needs R-2 + the §5 benchmark), corrosion behaviour on the macOS CI leg (R-5), and whether session granularity survives mid-step cancellation requirements (R-3 view-lifetime design). Each has an owner row in ADR 0007 §10.

## References

- [1] llama.cpp README (master): https://github.com/ggml-org/llama.cpp/blob/master/README.md — "Plain C/C++ implementation without any dependencies"; cpp-httplib acknowledgement.
- [2] ggml `include/ggml.h` (master): https://github.com/ggml-org/ggml/blob/master/include/ggml.h — `struct ggml_tensor` fields.
- [3] llama.cpp model loader (mmap paths, multiple commits): https://github.com/ggml-org/llama.cpp — `llama_mmap`, `tensor->data = mm_addr + offset`, malloc fallback.
- [4] mistral.rs Architecture (official docs): https://docs.mistralrs.dev/developer/architecture/ — three layers, engine threads, scheduling.
- [5] mistral.rs on candle: https://docs.rs/mistralrs-core/ — `MistralRs` multi-engine routing over mpsc channels; candle_core device use.
- [6] candle README (main): https://github.com/huggingface/candle/blob/main/README.md — backends (CPU/MKL/Accelerate, CUDA, Metal), crate structure.
- [7] candle `candle-core/src/tensor.rs` (main): https://github.com/huggingface/candle/blob/main/candle-core/src/tensor.rs — `Tensor(Arc<Tensor_>)`, `Arc<RwLock<Storage>>`, inner-mutability rationale, `BackpropOp`.
- [8] vLLM Architecture Overview (latest docs): https://docs.vllm.ai/en/latest/design/arch_overview/ — V1 process architecture, scheduler token budgets, worker-owned weights/memory.
- [9] vLLM GPU install/architecture notes: https://docs.vllm.ai/en/latest/getting_started/installation/gpu/ — pre-compiled C++/CUDA binaries.
- Forge ADR 0007 (`docs/design-decisions/0007-rust-integration.md`, merged): §§2–10 as folded and merged 2026-12-22.
