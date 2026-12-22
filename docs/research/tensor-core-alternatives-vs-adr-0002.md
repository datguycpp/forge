# Research note: tensor-core alternatives vs ADR 0002

Date: 2026-12-22. Scope: the six decisions ADR 0002 (rev 2, merged) had to settle before any M1 op code — owning vs view, layout/strides, dtype scope, allocator ownership, error/threading model, and dispatch. This note records how PyTorch and ggml answer the same questions, where Forge deliberately diverges from both, and what each divergence costs or saves later. It changes no decision; it is the comparison ADR 0002's §1 placeholder was cut to avoid gating the merge on.

## 1. The comparison, decision by decision

### 1.1 One tensor type: owning and view as the same handle

- **PyTorch** — `TensorImpl` is, in its own header comment, "the low-level representation of a tensor, which contains a pointer to a storage (which contains the actual data) and metadata (e.g., sizes and strides) describing this particular view of the data as a tensor." The class is intrusively refcounted; multiple `TensorImpl`s alias one `StorageImpl` and differ only in sizes/strides/offset. `Tensor` (the user-facing handle) wraps `TensorImpl*`. Owning and view are one type.
- **ggml** — one C struct, `ggml_tensor`: `type`, `buffer*`, `ne[GGML_MAX_DIMS]`, `nb[GGML_MAX_DIMS]`, `data*`, plus `view_src`/`view_offs` marking a tensor as a view of another. Lifetime is external: tensors live in a `ggml_context` arena / backend buffer, not a refcount. A "view" is a second struct pointing into the first's allocation.
- **Forge (ADR 0002 §1)** — one `Tensor` type, a value handle over refcounted opaque `Storage` plus view metadata (dtype, sizes, strides, byte offset). `Tensor::empty` (owning) and `Tensor::view` (non-owning, including the rev-2 read-only overload) are the same type; copy bumps the refcount. This is the PyTorch ownership model without PyTorch's `Tensor`/`TensorImpl` split, and without ggml's arena lifetime.

### 1.2 Strides in metadata vs strides in kernels

- **PyTorch** — strides are first-class metadata (`sizes_and_strides_` plus `storage_offset_`), and kernels are expected to handle arbitrary strides (dispatch selects layout-specialised kernels). Strided views are cheap and common.
- **ggml** — strides are first-class and *structural*: `nb[i]` is the byte stride, `nb[0]` is the element size, and the tensor is row-major by construction (`nb[i] = nb[i-1] * ne[i-1]` for contiguous). Kernels read `nb` directly; transposes are views with permuted `ne`/`nb` pairs. The whole compute graph assumes this metadata.
- **Forge (ADR 0002 §2)** — strides always live in the metadata, but M1 kernels require contiguous inputs and throw `std::invalid_argument` otherwise; the caller calls `.contiguous()` explicitly, ops never copy implicitly. Broadcasting is out of scope. This is deliberately neither: Forge pays ggml's "strides are always there" insurance without paying either system's stride-aware-kernel cost in Phase 1. It is a Phase 1 simplification with a named revisit point (backend dispatch, ADR 0004), not a permanent contract — see §2 below.

### 1.3 Dtype scope

- **PyTorch** — `ScalarType` is an open enum from day one (float, half, bfloat16, int, bool…); the type system, dispatch keys, and `numel_` caching all assume many dtypes exist before any given kernel supports them.
- **ggml** — `enum ggml_type` likewise enumerates F32/F16/BF16/F64/integers and a long tail of block-quantised types, with a per-type traits table (block size, type size, quantise/dequantise functions). The type list is load-bearing infrastructure.
- **Forge (ADR 0002 §3)** — `enum class DType { F32 }` only; no enum values before implementations exist. Phase 7 adds enum values, kernel support, and ADR 0003 tolerance rows additively. The deliberate bet: an open dtype enum in Phase 1 buys nothing but untested surface.

### 1.4 Allocator ownership

- **PyTorch** — `StorageImpl` holds `data_ptr_` (a `DataPtr` carrying its own deleter context), `size_bytes_`, and a raw `Allocator* allocator_`. The header states the invariant plainly: "storage is supposed to uniquely own a data pointer; e.g., two non-null data pointers alias if and only if they are from the same storage." Deallocation goes through the `DataPtr` deleter, so the allocator pointer is largely bookkeeping.
- **ggml** — no per-tensor allocator at all: the owning `ggml_backend_buffer*` frees wholesale; tensors are offsets into arena/buffer storage within a context. There is no per-storage `deallocate` to get wrong, because there is no per-storage free.
- **Forge (ADR 0002 §4, rev 2)** — injectable `Allocator` passed at creation, *borrowed* and required by documented caller contract to outlive every `Storage` it allocated; `default_cpu_allocator()` is a function-local static satisfying this trivially; deallocate (with the exact allocation arguments — pinned by test since PR #3) fires on last refcount drop; `view()` never allocates. Phase 5 arena-style wholesale release explicitly does **not** route through per-storage `deallocate` and gets its own ADR. A `shared_ptr`-held allocator was rejected on the record: it would make every copy pay an atomic on the allocator too, to defend against a caller error the contract can simply forbid. Forge is closest to PyTorch here, with the lifetime obligation made explicit instead of implicit in the `DataPtr`.

### 1.5 Errors and thread-safety

- **PyTorch** — errors via `TORCH_CHECK` exceptions; tensors are freely shared across threads with refcount atomics, and mutation safety is the caller's problem layered with version counters for autograd.
- **ggml** — C API: `GGML_ASSERT` aborts on contract violation in debug (`__builtin_unreachable` in release); thread-safety is the caller's via explicit threadpool/graph execution, not the tensor's concern.
- **Forge (ADR 0002 §5)** — exceptions (`std::invalid_argument`, `std::bad_alloc`), validated *before* any output write (the throw-leaves-out-unchanged promise, now test-pinned); metadata immutable after construction; reads safe to share across threads; writes caller-synchronised; no locks in core. Closer to PyTorch's exception model, minus the version-counter machinery that only exists to serve autograd.

### 1.6 No dispatch, no autograd, explicit op convention

- **PyTorch** — `TensorImpl` carries a `DispatchKeySet key_set_`, `AutogradMeta`, version counter, and symbolic-shape state; every op call goes through the dispatcher. This is the overhead ADR 0002 §6 excludes by name.
- **ggml** — dispatch by construction: a tensor *is* a graph node (`op`, `op_params[16]`, `src[GGML_MAX_SRC]`), and a separate graph executor walks it. The tensor struct is simultaneously storage descriptor and computation node.
- **Forge (ADR 0002 §6)** — ops are free functions `forge::ops::name(const Tensor&…, Tensor& out)` calling `core/src/cpu/` kernels directly; outputs preallocated by the caller, no hidden allocations, aliasing of `out` with any input forbidden by byte-range check. Backend dispatch is deferred to its own ADR (0004) when a second backend exists to dispatch to. Forge rejects ggml's graph-node tensor outright: in Forge a tensor is data, never a program.

## 2. The deliberate divergence (the part worth keeping)

Forge's one genuinely original choice among the three is §2 combined with §6: **strides are always in the metadata, M1 kernels are contiguous-only, and the call to `.contiguous()` is explicit.** PyTorch never makes the caller ask — kernels handle strides. ggml never makes the caller ask — the graph works on whatever `nb` says. Forge makes the caller ask, once, at the boundary, and in exchange every M1 kernel is written against a flat contiguous array with no stride arithmetic and no silent copies. The failure mode this prevents (a kernel silently reading a transposed view as if it were contiguous) is exactly the class ADR 0003's out-contract tests police.

The cost is real and should be stated: M2 attention will want transposed/sliced views constantly, and at that point either `.contiguous()` copies proliferate or stride-aware kernels arrive via ADR 0004. ADR 0002 accepted that cost consciously; this note records that it is a *deferral*, with the metadata already in place so the deferral is not a breaking change. If Phase 2 profiling shows the copies dominating, the revisit trigger is met and §2 should be amended then — with the ADR 0003 kernel-order re-measure rule (merged `94ae5cf`) applying to any kernel whose formulation changes as a result.

Secondary divergences, in descending order of consequence: (a) F32-only enum vs both systems' open type lists — Forge adds types additively in Phase 7; (b) borrowed-allocator outlives contract vs PyTorch's deleter-carrying `DataPtr` — simpler, but the obligation is on the caller and is only as good as its documentation and tests; (c) `numel()` computed from sizes rather than cached (PyTorch caches `numel_`) — negligible at M1 scale, worth re-measuring if `numel()` ever lands in a hot loop; (d) no autograd meta, no version counter, no symbolic shapes — pure subtraction, nothing to defend.

## 3. Bottom line

Forge's tensor is PyTorch's ownership model (one refcounted-storage-backed handle, views as metadata) with ggml's discipline about what a tensor struct contains (shape, stride, type, data — and nothing else), minus both systems' dispatch machinery. The bet ADR 0002 placed, and which this comparison supports, is that a single-backend inference engine needs the first two properties from day one and the third not at all. Phase 2's attention work is the first real test of that bet: if it holds there, ADR 0004 (dispatch) can stay minimal; if stride handling starts to hurt, §2 is the seam that was always meant to move.

## References

- PyTorch, `c10/core/TensorImpl.h` (main): https://github.com/pytorch/pytorch/blob/main/c10/core/TensorImpl.h — "low-level representation of a tensor" doc comment; `sizes_and_strides_`, `storage_offset_`, `numel_`, `key_set_`; intrusive refcounting.
- PyTorch, `c10/core/StorageImpl.h` (main): https://github.com/pytorch/pytorch/blob/main/c10/core/StorageImpl.h — unique-ownership invariant; `data_ptr_`, `size_bytes_`, `Allocator* allocator_`.
- ggml, `include/ggml.h` (master): https://github.com/ggml-org/ggml/blob/master/include/ggml.h — `struct ggml_tensor` (`type`, `buffer`, `ne[4]`, `nb[4]`, `op`, `src[]`, `view_src`/`view_offs`, `data`); `enum ggml_type`.
- Forge ADR 0002 rev 2 (`docs/design-decisions/0002-tensor-core-interfaces.md`, merged fb-block): §§1–6 as amended on PR #1. Forge ADR 0003 §2 kernel-order re-measure rule.
