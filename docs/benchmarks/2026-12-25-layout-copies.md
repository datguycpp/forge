# Cost of the explicit layout copies in `models::block()` (I-5)

## Question

I-5 asked how often ops see non-contiguous tensors and what
`Tensor::contiguous()` costs. No production code calls `contiguous()`: its
definition is in `core/src/tensor.cpp` and its only callers are tests. The ops
reject non-contiguous inputs, and the models layer and `rope` make explicit
copies into preallocated buffers instead. This report measures those copies:

| Copy | Where | Per `block()` call at this geometry |
|---|---|---|
| q/k/v head split, `[S, H*d]` to `[H, S, d]` | `block.cpp` | q, k, v once each |
| rope halves out and back | `rope.cpp` | 14 query heads + 2 KV heads, 4 copies each |
| attention `k^T` | `attention.cpp` | once per KV head (2) |
| head merge | `block.cpp` | once |

Geometry: Qwen2.5-0.5B, `d_model` 896, 14 heads, 2 KV heads, `d_head` 64,
`ffn` 4864.

## Method

`lab/layout_copies.cpp` replicates the copy loops and times them on buffers of
the block's shapes; the library is not instrumented. Each repetition times
`block()`, then one pass of all the copies, then the average of further passes
back to back, then each kind of copy by itself (also back to back). "One pass"
starts with the buffers where `block()` and the previous repetition left them;
"in cache" repeats over the same buffers. Neither is the cache state inside
`block()`, so read the two as estimates, not bounds. Repetitions: 301, 201,
101, 41 for `S` = 1, 16, 128, 512.

## Reproduce

```sh
cmake -S . -B $BUILD -DCMAKE_BUILD_TYPE=Release
cmake --build $BUILD --parallel 3 --target forge_layout_copies
$BUILD/forge_layout_copies      # library default: 8 matmul threads here
$BUILD/forge_layout_copies 1    # one matmul thread
```

## Conditions

- Apple M4, 10 cores, macOS (Darwin 27.3.0 arm64). AppleClang 21.0.0, Release
  (`-O3 -DNDEBUG`). Code of commit 973d7ef.
- **The machine was shared**: other work was building on it (load average 3.6
  after the runs). Timings are noisy; minimum and median are both given.
- The timer steps in roughly 42 ns on this hardware, which is coarse for the
  single pass at `S` = 1.

## Results

Times in microseconds, min / median. Share is copies over `block()`, min over
min and median over median.

8 matmul threads (default), first run:

| S | `block()` | copies, one pass | share | copies, in cache | share |
|---|---|---|---|---|---|
| 1 | 716 / 812 | 0.71 / 1.12 | 0.10% / 0.14% | 0.30 / 0.32 | 0.04% / 0.04% |
| 16 | 870 / 910 | 9.62 / 11.71 | 1.11% / 1.29% | 5.03 / 5.16 | 0.58% / 0.57% |
| 128 | 3527 / 3589 | 61.9 / 70.1 | 1.76% / 1.95% | 51.7 / 52.3 | 1.46% / 1.46% |
| 512 | 15577 / 16215 | 255 / 277 | 1.64% / 1.71% | 254 / 319 | 1.63% / 1.97% |

8 matmul threads, second run:

| S | `block()` | copies, one pass | share | copies, in cache | share |
|---|---|---|---|---|---|
| 1 | 786 / 912 | 0.83 / 1.33 | 0.11% / 0.15% | 0.32 / 0.32 | 0.04% / 0.04% |
| 16 | 961 / 1188 | 9.50 / 11.50 | 0.99% / 0.97% | 5.16 / 5.31 | 0.54% / 0.45% |
| 128 | 4268 / 5057 | 70.8 / 78.2 | 1.66% / 1.55% | 53.4 / 58.5 | 1.25% / 1.16% |
| 512 | 18056 / 21074 | 274 / 313 | 1.51% / 1.49% | 243 / 333 | 1.34% / 1.58% |

1 matmul thread:

| S | `block()` | copies, one pass | share | copies, in cache | share |
|---|---|---|---|---|---|
| 1 | 959 / 1108 | 0.46 / 0.67 | 0.05% / 0.06% | 0.32 / 0.32 | 0.03% / 0.03% |
| 16 | 1378 / 1501 | 9.54 / 11.00 | 0.69% / 0.73% | 5.20 / 5.31 | 0.38% / 0.35% |
| 128 | 5423 / 5974 | 65.5 / 74.9 | 1.21% / 1.25% | 53.6 / 58.1 | 0.99% / 0.97% |
| 512 | 20302 / 22315 | 273 / 293 | 1.34% / 1.31% | 254 / 324 | 1.25% / 1.45% |

By kind, in cache, first run:

| S | head split | rope halves | `k^T` | head merge |
|---|---|---|---|---|
| 1 | 0.059 / 0.061 | 0.202 / 0.208 | 0.009 / 0.009 | 0.039 / 0.040 |
| 16 | 0.99 / 1.00 | 1.91 / 1.99 | 0.56 / 0.56 | 0.60 / 0.77 |
| 128 | 21.0 / 21.5 | 15.7 / 16.2 | 4.33 / 4.33 | 7.12 / 7.29 |
| 512 | 68.3 / 74.8 | 70.5 / 72.3 | 28.2 / 54.4 | 30.6 / 32.0 |

The `k^T` median at `S` = 512 is about twice its minimum in all three runs; I
did not investigate why.

## What this means for "contiguous-only" (ADR 0002 §2)

- In these runs the copies were under 2% of `block()` at every `S` measured.
  Removing all of them, at no cost elsewhere, would gain about that much.
- Removing them needs ops and kernels that take strides. That is more code in
  every kernel, and a strided read may be slower than a contiguous one; neither
  cost was measured.
- Opinion: keep the contiguous-only contract. The measurement gives no
  performance reason to reopen it for the block as written. The threshold
  decision itself stays with whoever owns the "Contiguous-only revisit" entry
  in TASKS.md.
- Not covered: decoding with a KV cache (one query row against a long `k`),
  where the mix of copy and matmul time differs, and any machine other than
  this one. Re-run this when the decoder has a cache.
