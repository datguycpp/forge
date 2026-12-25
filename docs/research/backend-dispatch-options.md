# Backend dispatch: direct calls, runtime interface, compile-time (P-2)

Input for ADR 0004, which is to be written in Phase 6. Nothing here is a
decision. "Read" marks what was read in this repository or in the linked
sources on 2026-12-25 (external links follow each project's main branch);
"Opinion" marks judgement. Nothing was measured for this note.

## What FORGE does today (read)

**Model code calls ops directly.** `models::block()` and `models::attention()`
call free functions in `forge::ops` with `Tensor` arguments and caller-owned
scratch. At the Qwen2.5-0.5B geometry (14 heads, 2 KV heads), one `block()`
makes 194 op calls:

| Part | Op calls |
|---|---|
| block itself: 2 `rmsnorm`, 7 `matmul`, 2 `add`, 1 `swiglu` | 12 |
| 16 `rope` calls, each composed of 4 `mul`, 1 `scale`, 2 `add` | 112 |
| attention, per head: `scale`, `matmul`, `add`, `softmax`, `matmul` | 70 |

With 24 layers that is about 4,700 calls per forward pass. Between the calls,
`block.cpp`, `attention.cpp` and `rope.cpp` also read and write tensor memory
with their own loops (head split and merge, `k^T`, rope halves, bias add).

**Kernel choice is inside the CPU backend** (ADR 0009). `matmul_kernels()`
builds a list once from per-architecture factories: compile-time `#if` decides
what is in the binary, run-time feature detection what is in the list.
`MatmulKernel` is a struct with a function pointer and blocking constants;
`matmul_dispatch` picks one per call by shape. The exp-based ops, softmax and
rmsnorm use a second list of the same kind (`vec_kernels()`).
`ops::matmul_rounding()` exposes a property of the chosen kernels.

## What Metal needs that a per-op virtual call does not give

A `virtual void matmul(const Tensor&, const Tensor&, Tensor&)` swaps the
implementation and nothing else.

1. **Batching.** Metal work is encoded into a command buffer, committed, and
   waited for ([MTLCommandBuffer](https://developer.apple.com/documentation/metal/mtlcommandbuffer),
   read). An interface that returns a finished result per call forces a commit
   and wait per op. The backend needs a begin/submit scope, or a whole graph.
   Opinion: at thousands of mostly small ops per pass this dominates the design.
2. **Buffers, not pointers.** A compute encoder binds `MTLBuffer` plus offset.
   `Tensor::data()` gives a host pointer, and storage comes from `Allocator`,
   which returns `void*`. Either the allocator hands out memory that is already
   an `MTLBuffer` and storage can report (buffer, offset), or the backend wraps
   host memory
   ([makeBuffer(bytesNoCopy:…)](https://developer.apple.com/documentation/metal/mtldevice/makebuffer(bytesnocopy:length:options:deallocator:))).
   That call needs a page-aligned pointer and region (read); FORGE's buffers are
   aligned to 64 bytes. ggml rounds a host pointer down to its page and binds
   with the offset
   ([ggml-metal-device.m](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-device.m),
   read).
3. **What `data()` means.** In
   [shared storage](https://developer.apple.com/documentation/metal/mtlresourceoptions/storagemodeshared)
   CPU and GPU see the same memory, and the caller is responsible for letting
   one side's scheduled writes finish before the other accesses it (read). So
   `data()` stays a valid pointer, but it may be read too early: it needs a
   documented synchronize-before-access rule, or an accessor that waits.
4. **Host loops between ops.** The copies and the bias add above run on the CPU
   in the middle of the block. Under batching each one is a sync point. They
   would have to become ops (copy, transpose, row add).
5. **Scratch ownership and lifetime.** Scratch is caller-allocated, checked for
   overlap with `data()` pointers, and reused at once: `rope` writes the same
   five buffers 16 times. With deferred execution the buffers must stay alive
   until the command buffer completes, and reuse within one buffer needs
   ordering (barriers, or a serial encoder). Scratch also has to come from the
   backend's allocator.
6. **Numerics.** ADR 0009 promises bit-identity between CPU kernels with the
   same rounding. Opinion: a GPU backend should be held to ADR 0003 tolerance
   rows instead; `matmul_rounding()` then needs a per-backend meaning.

## How others do it (read)

**llama.cpp / ggml: graph handed to a backend.** Model code builds a
`ggml_cgraph`; a backend is a table of function pointers with `graph_compute`,
`synchronize` and events, next to separate buffer-type and device interfaces
([ggml-backend-impl.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-backend-impl.h)).
Devices answer `supports_op`, and a scheduler assigns nodes and copies tensors
between backends
([ggml-backend.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-backend.h)).
The Metal backend encodes many nodes per command buffer, can use extra threads
and buffers, and waits in `ggml_metal_synchronize`
([ggml-metal-context.m](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-context.m)).
Indirect calls happen per graph, not per op.

**MLX: lazy arrays.** Ops record a graph and nothing runs until `eval`
([lazy evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html)).
Each node is a `Primitive` with virtual `eval_cpu` and `eval_gpu`
([primitives.h](https://github.com/ml-explore/mlx/blob/main/mlx/primitives.h)).
On the GPU a `CommandEncoder` collects dispatches, inserts barriers and keeps
inputs alive until the command buffer completes
([device.h](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/device.h)).
Arrays live in unified memory and the device is chosen per op
([unified memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html));
the allocator uses shared-storage buffers
([allocator.cpp](https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/allocator.cpp)).

**PyTorch: per-op runtime dispatch.** Each operator has kernels registered per
dispatch key, chosen at call time from the tensors and thread-local state
([dispatcher tutorial](https://docs.pytorch.org/tutorials/advanced/dispatcher.html),
marked deprecated as a how-to). Eager per-op calls are still batched on MPS:
a stream holds a command encoder and commits or waits on request
([MPSStream.h](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/mps/MPSStream.h)).

## The three options

| | Direct calls with a device branch | Runtime interface | Compile-time (template or build option) |
|---|---|---|---|
| Change to model code | none | takes a context or records a graph | templated on the backend, or none |
| CPU and Metal in one binary | yes | yes | build option: no; templates: yes |
| Batching | hidden state in the ops | explicit scope or graph | explicit, per instantiation |
| Testing CPU against Metal | by switching a global | two objects side by side | two builds, or two instantiations |
| Cost | a branch per op | an indirect call per op or per graph | none at run time; code in headers, more build time |

Opinion: what matters is not how the function is selected but what the unit of
submission is. The selection overhead of any column is small next to a matmul,
and the kernel lists already call through function pointers.

## Recommendation (opinion)

A **runtime interface whose unit is a submission scope, not a single op**:

- Ops take an execution context (CPU or Metal) explicitly. Each context has its
  own allocator, `submit()` and `synchronize()`.
- The CPU context runs each op at once, so its behaviour and results do not
  change. The Metal context encodes into a command buffer in call order and
  runs on submit. No graph IR, scheduler or lazy arrays at first.
- Keep the kernel lists as they are, inside the CPU context.
- Before that: turn the host loops in the models layer into ops.

This follows PyTorch's MPS stream more than ggml's graph. A graph would be
worth its cost for fusion, memory planning or splitting work across devices;
none is a Phase 6 need I know of. Eager encoding can be replaced by a recorded
graph behind the same context if that changes. Compile-time dispatch is not
recommended: the gain is negligible and it gets in the way of side-by-side
comparison.

## Open questions for ADR 0004

1. One submission per forward pass, per layer, or adaptive? Needs a measurement
   of commit and wait cost on the target machine.
2. Does `Tensor::data()` wait, or is `synchronize()` the caller's duty? How are
   misuses caught in tests?
3. Does the allocator become the source of truth for `MTLBuffer`s (a `Storage`
   that can report buffer and offset), and what happens to
   `Tensor::view` over caller memory, including mapped weights?
4. Is falling back to CPU for a missing Metal op allowed, or an error?
5. Which ops get fused (SDPA, rmsnorm plus projection)? Fusion changes what the
   op surface and the validation vectors are.
6. How does the C ABI (ADR 0007) select a context?
