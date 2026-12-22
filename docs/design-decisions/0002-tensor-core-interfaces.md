# ADR 0002 — Tensor core interfaces (tensor, shape/stride, dtype, allocator)

- Status: proposed (rev 2 — review amendments: allocator lifetime, read-only
  views, aliasing rule, non-finite policy)
- Date: 2026-12-22
- Deciders: forge team (drafted by greg; alternatives appendix: walter)

## Context

F-1 blocks every M1 task. This ADR fixes the types that all ops, models and
later the runtime build on: `Tensor`, shape/stride representation, the `DType`
enum, and the `Allocator`/storage seam. It also fixes the op calling
convention, because F-4..F-6 cannot be written without it.

Constraints that shape the decisions:

- Correctness first; the CPU implementation is the reference.
- Portable C++20 + stdlib only. Dev hosts are Linux x86; CI runs
  ubuntu + macos; the deployment target is an Apple Silicon Mac (24 GB) with
  Metal arriving in Phase 6 behind a backend boundary.
- Views over existing memory are needed later (attention/KV cache in M2/Phase
  5; zero-copy safetensors in Phase 3). The contract should not force a
  breaking change when they arrive.
- No autograd, no computation graph, no operator overloading (M1 and beyond).
- No premature performance machinery: contiguous fp32 kernels first.

## Decisions

### 1. One `Tensor` type: metadata handle over reference-counted storage

`Tensor` is a value type: a shared handle to a `Storage` buffer plus view
metadata (dtype, sizes, strides, byte offset). Copying a `Tensor` is shallow
(refcount bump) and never copies data. A tensor that owns its allocation and a
tensor that views someone else's memory are the same type.

- Owning creation: `Tensor::empty(sizes, dtype, allocator)`.
- Non-owning creation: `Tensor::view(data, sizes, dtype, strides?, device?)`.
- Later view constructors (`slice`, `transpose`, `reshape`) return the same
  type sharing storage; they are added by the first consumer (M2 attention /
  Phase 5 KV cache) and need no contract change.

Alternative rejected: separate `TensorView` and `OwnedTensor` types. Every op
would need duplicate signatures or templates, and converting at subsystem
boundaries (weights → model → runtime) adds friction for no gain in M1.

```cpp
namespace forge {

enum class Device : std::uint8_t { CPU };

class Tensor {
 public:
  // Allocates; uses the default CPU allocator when `allocator` is nullptr.
  static Tensor empty(std::vector<Dim> sizes, DType dtype,
                      Allocator* allocator = nullptr);

  // Non-owning views over caller-managed memory. Caller guarantees lifetime.
  // The void* overload yields a writable tensor; the const void* overload
  // yields a read-only tensor.
  static Tensor view(void* data, std::vector<Dim> sizes, DType dtype,
                     std::vector<Dim> strides = {},
                     Device device = Device::CPU);
  static Tensor view(const void* data, std::vector<Dim> sizes, DType dtype,
                     std::vector<Dim> strides = {},
                     Device device = Device::CPU);

  DType dtype() const;
  Device device() const;
  std::span<const Dim> sizes() const;
  std::span<const Dim> strides() const;
  Dim numel() const;
  bool is_contiguous() const;
  bool is_read_only() const;

  void* data();              // throws std::invalid_argument if read-only
  const void* data() const;  // base pointer + byte offset applied

  // Copy to a contiguous owning (writable) tensor; returns *this (sharing
  // storage) if already contiguous. Allocates from the default allocator
  // unless one is passed.
  Tensor contiguous(Allocator* allocator = nullptr) const;
};

}  // namespace forge
```

`Storage` stays opaque to callers: reference-counted, carries the device tag,
the read-only flag and the size in bytes, and destroys through the allocator
it was created with (see §4). Its header is internal to `core`; `Tensor`
exposes everything a caller needs.

**Read-only tensors.** `Tensor::empty()` and `view(void*)` produce writable
tensors; `view(const void*)` produces a read-only tensor — the Phase 3
zero-copy safetensors mmap path, so downstream code never needs a
`const_cast` or a second tensor type. `is_read_only()` reports the flag;
`data()` on a read-only tensor throws `std::invalid_argument`, `data() const`
always works. Ops reject a read-only `out` (§6). `contiguous()` on a read-only
tensor copies into a writable owning tensor.

### 2. Shape and stride representation

- `using Dim = std::int64_t;` Sizes and strides are `std::vector<Dim>`, rank is
  arbitrary, rank 0 is a scalar. (A small-vector optimisation is a later perf
  task behind the accessors, not a contract change.)
- Strides are in **elements**, always populated, for every tensor — owning
  `empty()` gets row-major strides, `view()` defaults to row-major strides.
- Constructing a tensor with a negative size or a shape/stride combination
  whose span exceeds the storage throws `std::invalid_argument`. Bounds are
  computed in elements with overflow checking before any memory is touched.
- **Layout contract (M1):** metadata supports arbitrary strides from day one,
  but **M1 ops require contiguous inputs and throw `std::invalid_argument`
  otherwise**. Ops never make implicit copies; the caller calls
  `.contiguous()` when it has a non-contiguous tensor.
- `is_contiguous()`: `strides[i] == prod(sizes[i+1:])` for every dim with
  `sizes[i] > 1` (size-1 dims are don't-care, matching PyTorch); empty tensors
  are contiguous.
- Broadcasting is out of scope for M1 (same-shape elementwise ops only).

Rationale: fixing general-stride metadata now avoids a breaking change when
transposes and slices appear in M2; contiguous-only kernels keep the first
implementations small, correct and fast.

### 3. DType scope for M1: F32 only

```cpp
enum class DType : std::uint8_t { F32 };
std::size_t dtype_size(DType dtype);  // bytes per element
```

M1 implements fp32 storage and fp32 compute only. F16/BF16/I8/I4 enum values
and their kernels arrive in Phases 6–7 and are additive. We do not add enum
values before their implementations exist. Consequently the F-7 validation
harness only needs fp32 rows for M1; ADR 0003 keys its table by (op, dtype,
reduction-depth class) and compares in F64, so later dtype rows are additive.
The tolerances and criterion live in ADR 0003.

### 4. Allocation and the `Allocator` seam

```cpp
class Allocator {
 public:
  virtual ~Allocator() = default;

  // Returns storage aligned to `alignment` (power of two, >= 64 bytes).
  // Throws std::bad_alloc on failure.
  virtual void* allocate(std::size_t bytes, std::size_t alignment) = 0;

  virtual void deallocate(void* ptr, std::size_t bytes,
                          std::size_t alignment) noexcept = 0;
};
```

- Every tensor allocation goes through an `Allocator`. The allocator is chosen
  at creation (`empty(..., allocator)`) and is **borrowed, not owned**: the
  caller must keep it alive for longer than every `Storage` it allocated —
  the last `Tensor` sharing a storage runs its destructor, which calls
  `deallocate`, so an allocator that dies first is a dangling-pointer bug.
  This is a documented caller contract, not something core can detect.
  `default_cpu_allocator()` is a function-local static and trivially satisfies
  it. Alternative rejected: storage holding a `std::shared_ptr<Allocator>` —
  an extra control block per allocation, and it still cannot express
  wholesale arena release.
- This contract covers per-allocation lifetime only. Phase 5's runtime memory
  manager may want arena-style wholesale release, which does not route
  through per-storage `deallocate` at all; that design gets its own Phase 5
  ADR (and may amend this section) rather than forcing an arena into an
  `Allocator` implementation now.
- When `allocator == nullptr`, `Tensor::empty` uses
  `default_cpu_allocator()` (a function-local static `CpuAllocator`; no
  dynamic-initialisation-order problems).
- Default alignment for tensor buffers is 64 bytes. `CpuAllocator` (F-3)
  implements `allocate`/`deallocate` over aligned `operator new`; `Tensor` and
  `Storage` never call allocation functions directly.
- `Tensor::view` does not own memory and never calls the allocator. This path
  is also the later hook for zero-copy mmap-backed safetensors: a storage
  backed by an external pointer with a custom release function can be added
  without changing `Tensor`.

### 5. Error model and thread-safety

- **Exceptions, not status returns**, in core. `std::invalid_argument` for
  caller contract violations (the §6 out contract: shape/dtype/device
  mismatch, non-contiguous input where unsupported, read-only or aliased
  `out`; plus out-of-bounds views and wrong rank); `std::bad_alloc`
  for allocation failure. No silent failures, no swallowed exceptions.
- Validation happens at the op boundary, before any output is written, so a
  throwing call leaves `out` untouched.
- **Thread-safety:** tensor metadata is immutable after construction. A
  `Tensor` handle may be copied across threads freely; concurrent reads of the
  same tensor need no synchronisation. If any thread writes a buffer while
  another reads or writes it, the caller synchronises externally — core adds
  no locks on the data path. `ops::` functions are pure functions of their
  inputs (no global state) and may run concurrently on distinct outputs.
  Reference counts in the storage handle are atomic (`std::shared_ptr`
  control block).

### 6. Op calling convention (applies to F-4, F-5, F-6)

Free functions in `namespace forge::ops`, with an explicit preallocated output
tensor. Ops never allocate hidden temporaries and never need to reach an
allocator:

```cpp
namespace forge::ops {

// Examples of the convention; exact op list/semantics belongs to F-4..F-6.
void add(const Tensor& a, const Tensor& b, Tensor& out);     // same shape, F32
void matmul(const Tensor& a, const Tensor& b, Tensor& out);  // 2-D MxK @ KxN

}  // namespace forge::ops
```

Contract for every op, validated before any output is written:

- **Inputs:** `const Tensor&`, F32, CPU, contiguous, shapes per the op's
  definition.
- **Output:** `out` is a writable (non-read-only) F32 contiguous tensor on
  CPU with exactly the expected shape.
- **No aliasing (M1):** the byte range of `out` must not overlap any input's
  byte range. `ops::add(x, x, out)` is a contract violation, not a supported
  in-place form. Overlap is detected by comparing `[data(), data() + bytes)`
  ranges, which is cheap for contiguous tensors. (In-place updates, if a
  later phase wants them, arrive as explicitly named separate ops; this rule
  is not relaxed.)
- Any violation throws `std::invalid_argument`.

Callers (tests, later the runtime) create `out` with `Tensor::empty(...)` and
can pool or reuse it.

**Non-finite values:** each op's definition (F-4..F-6) states its NaN/±Inf
policy explicitly (e.g. softmax over `-inf` mask entries); "garbage in,
garbage out" is not a specification. ADR 0003 defines how validation treats
non-finite reference and output values.

Rationale: an inference engine must not allocate per-op temporaries; explicit
outputs keep the allocator out of op code and make later buffer reuse trivial.
Return-value convenience wrappers can be added by whoever needs one; there
are none in M1.

In M1, `forge::ops::*` calls into CPU kernel implementations under
`core/src/cpu/` directly. There is no virtual dispatch, no kernel registry and
no backend lookup — ADR 0004 defines that boundary when a second backend
exists.

### 7. Non-goals (explicit)

- No autograd, no computation graph, no operator overloading.
- No backend dispatch / kernel registry (ADR 0004).
- No broadcasting, no attention-specific layouts in M1.
- No Python bindings in M1.
- `ModelDefinition` is out of scope here; it lands with the model work
  (Phase 2/3).

### 8. Repository layout and build targets (for F-2..F-8)

```
core/include/forge/dtype.hpp       DType, dtype_size
core/include/forge/shape.hpp       Dim, numel(), row_major_strides()
core/include/forge/allocator.hpp   Allocator
core/include/forge/tensor.hpp      Tensor (+ Storage forward decl)
core/src/tensor.cpp
core/src/cpu/allocator.cpp         CpuAllocator (F-3)
tests/core/*_test.cpp              GoogleTest targets (I-2)
```

- Public headers are included as `<forge/...>`; `core/include` is the only
  public include directory.
- CMake target `forge_core` (static library), alias `forge::core`. Tests link
  `forge::core` plus GoogleTest (I-2 wires the fetch).
- Naming: Google C++ style — `PascalCase` types, `snake_case` functions and
  members, trailing `_` on private data members, `.hpp`/`.cpp`. clang-format
  config is F-8.

## Alternatives considered

*(research appendix — walter: compare how PyTorch-style TensorImpl and
ggml-style tensor abstractions differ on the six review questions, and what
each choice costs in later phases)*

## Consequences

- F-2 (shape/stride/dtype + tensor), F-3 (CpuAllocator), F-4/F-5/F-6 (ops),
  F-7 (validation harness) are unblocked once this is accepted.
- M1 ops taking contiguous inputs only is a precondition that can be relaxed
  later without breaking callers.
- Per-op numerical tolerances and the comparison criterion are deferred to
  ADR 0003 (F-7), which inherits the §6 out-contract test class:
  wrong shape, non-contiguous, read-only, aliased out, and
  throw-leaves-out-unchanged.
- Platform: no code in M1 assumes a specific OS or CPU; Metal stays behind the
  Phase 6 backend boundary.
