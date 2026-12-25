# ADR 0004: Backend dispatch and the Metal backend (Phase 6)

Status: accepted; implementation in steps F-23 to F-26. Input:
`docs/research/backend-dispatch-options.md`.

Sources, read 2026-12-25:

- **MSL**: Metal Shading Language Specification 4.1, 2026-06-04
  (<https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf>).
- **FST**: Metal Feature Set Tables
  (<https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf>).
- **API**: the headers of the macOS 27.3 SDK and
  <https://developer.apple.com/documentation/metal>.

## 1. What is dispatched: a sequence, not an op

The unit of dispatch is one sequence of a model: append ids, get the logits of
the last one, truncate. A backend implements that interface as a whole. There is
no per-op virtual call and no execution context passed to ops.

The research note recommended ops that take a context. Three facts decided
against it:

- One composition exists (the decoder). A CPU decoder step is about 4,700 small
  op calls, a Metal step about 400 dispatches of fused kernels with their own KV
  layout. Sharing the composition would mean writing it for the lowest common
  denominator, and the CPU's bit-identity (ADR 0016) would be at stake for no
  gain.
- Every per-op question of the note (what `Tensor::data()` means before a
  submit, host loops between ops, scratch lifetime) disappears: nothing outside
  the backend sees an unfinished result.
- The kernels are still tested one by one, against F64, through the backend's
  internal interface (`accelerators/metal/commands.hpp`).

The price: a second architecture has to be composed once per backend. When that
happens, a shared description of the layer is worth its cost; today it is not.

`models` and `core` do not know that Metal exists. `accelerators/` depends on
`models`; the CLI and the C interface ask `accelerators/` for a backend.

## 2. Choice and fallback

`cpu` and `metal` are explicit: a request that cannot be met is an error that
says why. Only `auto` may choose, and the program says what it chose and, after
a fallback, why. Nothing falls back in the middle of a sequence.

## 3. Memory

- Apple GPUs share system memory with the CPU (API, "Choosing a resource storage
  mode for Apple GPUs"). Everything is in `MTLStorageModeShared` buffers.
- `metal::Context::allocator()` is an ordinary `forge::Allocator` that makes one
  `MTLBuffer` per allocation. `load_model` already takes an allocator, so the F32
  weights are converted straight into memory the GPU reads. There is **one copy**
  of the weights, in the `[in, out]` layout the CPU uses; both backends can run
  on it. Weights that come from other memory are copied, and the statistics say
  how many bytes were shared and how many copied.
- `newBufferWithBytesNoCopy` was not chosen: it needs page-aligned regions, and
  the allocator above gives the same result with one owner.
- Buffer offsets: 4 bytes suffice on Apple GPUs (FST, "Minimum constant buffer
  offset alignment").
- Threadgroup memory is limited to 32 KB per threadgroup from the Apple4 family
  on, in multiples of 16 bytes (FST).

## 4. Synchronization

- One command buffer per chunk of positions; one token of a generation is one
  command buffer. One serial compute encoder (`MTLDispatchTypeSerial`): a
  dispatch sees everything the earlier ones wrote. A concurrent encoder with
  barriers is an optimization for later, if a measurement asks for it.
- Resources keep Metal's default hazard tracking, so command buffers on the one
  queue are ordered as well (API, `MTLHazardTrackingMode`; buffers made from a
  device are tracked by default).
- The CPU writes inputs before `commit` and reads results after
  `waitUntilCompleted`. The sampler needs the logits of every step (ADR 0007
  §7), so there is nothing to overlap with. A commit and wait of an empty command
  buffer takes 16 us on the M4.
- Not used: Metal 4 queues (`MTL4CommandQueue`), where hazard tracking has no
  effect (API, "Resource synchronization"), untracked resources, fences, events.

## 5. Errors

- `waitUntilCompleted` returns on failure as well. After it, `status` and
  `error` are read; anything but `MTLCommandBufferStatusCompleted` throws
  `DeviceError` with domain, code and text. Command buffers are made with
  `MTLCommandBufferErrorOptionEncoderExecutionStatus`.
- The cache length advances only after a completed command buffer, so a failed or
  cancelled chunk leaves the sequence as it was.
- `newBufferWithLength:` returning nil is `std::bad_alloc`.
- A command buffer that has been committed cannot be recalled: cancellation is
  looked at before each one.

## 6. Arithmetic

Only the Command Line Tools are needed: the kernels' source is embedded in the
library and compiled at run time (0.04 to 0.17 s on the M4).

- **`mathMode = safe`, precise functions.** With the default, `fast`, the
  compiler may assume that no NaN or infinity occurs, may reassociate and may use
  reciprocals (MSL 1.6.3), and `exp` is only promised to `3 + floor(|2x|)` ulp
  (MSL table 8.2): 23 ulp at x = -10, where the softmax lives. Precise `exp` is
  within 4 ulp, and `+ - * /`, `fma` and `sqrt` are correctly rounded (MSL table
  8.1). `safe` still contracts within a statement (MSL 1.6.3), so the kernels
  write `fma` where they mean it. On the M4, `safe` and `relaxed` ran at the same
  speed.
- **Subnormals may be flushed to zero** (MSL 8.1). The CPU keeps them. No
  tolerance row can see this: such values are below 1e-38.
- `simdgroup_multiply_accumulate` has no stated accuracy, so the matmul's error
  is measured, not derived from the specification.
- Sums are split over SIMD-groups and lanes in a fixed way: the same call gives
  the same bits, but another division of a prompt into chunks may not. The CPU's
  bit-identity (ADR 0016) is **not** promised on the GPU. Results are held to F64
  references by rows of their own.

## 7. Kernels

Needed: SIMD-group reductions and SIMD-group matrices, both from the Apple7
family on (FST), which every Apple silicon Mac has. A device without them is
`Unavailable`.

Measured on the M4 (10 GPU cores) with F32 weights in the `[in, out]` layout,
best of six; the CPU's memory bandwidth limit is 120 GB/s:

| Shape (in x out) | One row, threads own columns | One row, input also split over SIMD-groups | 128 rows, 16 x 32 tile |
|---|---|---|---|
| 896 x 4864 | 61 GB/s | 98 to 103 GB/s | 2,420 GFLOP/s |
| 4864 x 896 | 12 GB/s | 87 GB/s | 2,120 GFLOP/s |
| 896 x 896 | 13 GB/s | 81 GB/s | 2,130 GFLOP/s |
| 896 x 151936 | 91 to 108 GB/s | 92 to 99 GB/s | not run |

So the shared layout costs little, if the one-row kernel divides the input
dimension as well. The same tiles without SIMD-group matrices reach 720 to 950
GFLOP/s.

## 8. CI

GitHub's macOS runners are virtual machines. `forge_metal_info` printed there
(2026-12-25): "Apple Paravirtual device", Apple families 1 to 5, 32 KiB of
threadgroup memory, largest buffer 3.5 GiB. The backend refuses it, because the
feature table promises SIMD-group matrices and reductions from Apple7 on only.
The kernels nevertheless compile there and the two matmul checks pass, so CI runs
`forge_metal_tests` a second time with `FORGE_TEST_METAL_ANY_FAMILY=1`, a switch
of the tests and not of the library.

Everywhere else GPU tests skip with the reason where the backend is unavailable;
`FORGE_REQUIRE_METAL=1` turns the skip into a failure, for machines that are
supposed to have it. CI cannot show that `--backend metal` works, nor any speed:
those results come from a named machine.
