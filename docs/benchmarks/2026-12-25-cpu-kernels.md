# CPU kernels on Apple M4 (F-15)

- Host: Apple M4 (4 performance + 6 efficiency cores), 24 GB, macOS (Darwin
  27.3.0 arm64), on AC power.
- Compiler: AppleClang 21.0.0 · build type Release · flags `-O3 -DNDEBUG`.
- Different host from the M1 baseline report (a Linux x86 box); the two sets of
  numbers are not comparable.

## Reproduce

```sh
cmake -S . -B $BUILD -DCMAKE_BUILD_TYPE=Release
cmake --build $BUILD --parallel --target forge_bench
$BUILD/forge_bench --benchmark_repetitions=5 \
  --benchmark_enable_random_interleaving=true --benchmark_min_time=0.1s
```

Every number below is the median and minimum of 5 repetitions with random
interleaving, wall time, with the coefficient of variation (cv). Nothing else
was building or benchmarking; a desktop session was open (load average 2.2 to
3.0 around the runs). GFLOP/s is `2*M*K*N / median`.

## Baseline: the naive kernels (commit 854258e)

Block and attention use Qwen2.5-0.5B dimensions (ADR 0008 §4): `S x 896`,
14 query heads over 2 KV heads, `d_head` 64, `ffn` 4864, q/k/v biases.
`MatmulShape/M/K/N` are the matmul shapes the block uses.

| Case | median | min | cv | GFLOP/s |
|---|---|---|---|---|
| Add | 104 us | 103 us | 0.8% | - |
| Mul | 105 us | 103 us | 0.7% | - |
| Scale | 69.2 us | 68.9 us | 1.0% | - |
| Sigmoid | 1.12 ms | 1.11 ms | 0.4% | - |
| Silu | 1.12 ms | 1.12 ms | 0.2% | - |
| Softmax | 1.75 ms | 1.75 ms | 0.1% | - |
| Rmsnorm | 598 us | 571 us | 3.0% | - |
| Swiglu/1 | 5.15 us | 5.15 us | 0.1% | - |
| Swiglu/128 | 680 us | 668 us | 0.9% | - |
| Embed/1 | 52.3 ns | 52.2 ns | 0.2% | - |
| Embed/128 | 6.67 us | 6.43 us | 3.1% | - |
| Rope/1 | 398 ns | 396 ns | 1.7% | - |
| Rope/128 | 3.67 us | 3.65 us | 0.9% | - |
| Rope/512 | 16.3 us | 16.3 us | 1.4% | - |
| Attention/1 | 4.36 us | 4.33 us | 0.6% | - |
| Attention/16 | 164 us | 159 us | 1.8% | - |
| Attention/128 | 13.4 ms | 13.2 ms | 0.8% | - |
| Attention/512 | 261 ms | 249 ms | 2.2% | - |
| Block/1 | 12.8 ms | 12.7 ms | 0.8% | - |
| Block/16 | 192 ms | 192 ms | 0.3% | - |
| Block/128 | 1.53 s | 1.51 s | 0.7% | - |
| Block/512 | 6.32 s | 6.3 s | 0.2% | - |
| Matmul/64 | 99.1 us | 93 us | 3.2% | 5.29 |
| Matmul/128 | 1.08 ms | 1.07 ms | 0.6% | 3.9 |
| Matmul/256 | 10.4 ms | 10.4 ms | 0.3% | 3.24 |
| Matmul/512 | 96.1 ms | 95.8 ms | 0.2% | 2.79 |
| MatmulShape/1/1/64 | 39.9 ns | 39.5 ns | 2.3% | 3.21 |
| MatmulShape/1/64/1 | 32.3 ns | 32.2 ns | 0.3% | 3.96 |
| MatmulShape/1/896/128 | 87.3 us | 87.2 us | 0.2% | 2.63 |
| MatmulShape/1/896/896 | 612 us | 589 us | 1.9% | 2.62 |
| MatmulShape/1/896/4864 | 3.39 ms | 3.38 ms | 0.4% | 2.57 |
| MatmulShape/1/4864/896 | 3.66 ms | 3.59 ms | 1.7% | 2.38 |
| MatmulShape/16/16/64 | 4.77 us | 4.65 us | 2.4% | 6.87 |
| MatmulShape/16/64/16 | 6.26 us | 5.81 us | 4.3% | 5.23 |
| MatmulShape/16/896/128 | 1.39 ms | 1.39 ms | 0.6% | 2.63 |
| MatmulShape/16/896/896 | 9.8 ms | 9.7 ms | 0.6% | 2.62 |
| MatmulShape/16/896/4864 | 54.5 ms | 54.2 ms | 1.6% | 2.56 |
| MatmulShape/16/4864/896 | 58.7 ms | 58.5 ms | 0.5% | 2.37 |
| MatmulShape/128/64/128 | 371 us | 368 us | 3.5% | 5.66 |
| MatmulShape/128/128/64 | 535 us | 527 us | 1.0% | 3.92 |
| MatmulShape/128/896/128 | 11.2 ms | 11.1 ms | 0.7% | 2.62 |
| MatmulShape/128/896/896 | 78.4 ms | 78.3 ms | 0.2% | 2.62 |
| MatmulShape/128/896/4864 | 436 ms | 433 ms | 0.5% | 2.56 |
| MatmulShape/128/4864/896 | 470 ms | 469 ms | 0.2% | 2.37 |
| MatmulShape/512/64/512 | 6.3 ms | 6.23 ms | 0.7% | 5.32 |
| MatmulShape/512/512/64 | 11.6 ms | 11.5 ms | 0.6% | 2.9 |
| MatmulShape/512/896/128 | 44.7 ms | 43.2 ms | 1.8% | 2.63 |
| MatmulShape/512/896/896 | 314 ms | 305 ms | 1.3% | 2.62 |
| MatmulShape/512/896/4864 | 1.74 s | 1.73 s | 0.1% | 2.57 |
| MatmulShape/512/4864/896 | 1.87 s | 1.85 s | 0.6% | 2.38 |

### Where the block's time goes

`sample` on `BM_Block/1` and `BM_Block/128`: `ops::matmul` is the only symbol
with 5 or more top-of-stack samples (3848 and 4636 samples). Every other
function is below that reporting threshold. The standalone benches agree at
S=128: the seven projection and MLP matmuls add up to 1521 ms of the 1530 ms
block, attention (itself mostly matmul) is 13.4 ms, SwiGLU 0.68 ms, and rope,
RMSNorm and the adds are under 0.2 ms together. **Matmul dominates: over 99%.**

### What arithmetic the baseline actually used

The kernel is written as `acc += a * b`, so contraction is the compiler's
choice. With AppleClang 21 on arm64 (checked by disassembly and by a bitwise
comparison against `std::fma` and multiply-then-add loops):

- `N > 1`: fused (`fmadd`), bit-identical to the `std::fma` loop.
- `N == 1`: a vectorized body multiplies four elements (`fmul.4s`) and adds
  them one by one (`fadd`), unfused; the `K % 4` remainder is fused. One call,
  even one output element, mixes both.

## After: blocked kernels (F-15, ADR 0009)

Same host, protocol and benchmark cases as the baseline, run on the final
kernel code. Load average was 2.5 to 3.2 around the run. A second, shorter run
of three cases afterwards (without interleaving) agreed with it within 1%.
`ops::matmul` picks SME2 or NEON by shape, with up to 4 threads for NEON.

The shape and per-kernel cases need the current `lab/ops_bench.cpp`; the
Accelerate column needs `-DFORGE_BENCH_ACCELERATE=ON` (macOS, default OFF).

### Block, attention and matmul, before and after

| Case | before (median) | after median | min | cv | speedup | GFLOP/s |
|---|---|---|---|---|---|---|
| Block/1 | 12.8 ms | 887 us | 885 us | 1.5% | 14.5x | - |
| Block/16 | 192 ms | 1.31 ms | 1.3 ms | 0.7% | 147x | - |
| Block/128 | 1.53 s | 5.72 ms | 5.7 ms | 0.7% | 267x | - |
| Block/512 | 6.32 s | 24.3 ms | 24.1 ms | 1.5% | 260x | - |
| Attention/1 | 4.36 us | 4.63 us | 4.56 us | 4.5% | 0.942x | - |
| Attention/16 | 164 us | 25.8 us | 25.7 us | 0.8% | 6.35x | - |
| Attention/128 | 13.4 ms | 580 us | 578 us | 0.5% | 23.1x | - |
| Attention/512 | 261 ms | 7.62 ms | 7.6 ms | 0.4% | 34.3x | - |
| Matmul/64 | 99.1 us | 700 ns | 691 ns | 4.6% | 142x | 749 |
| Matmul/128 | 1.08 ms | 3.89 us | 3.88 us | 1.1% | 277x | 1.08e+03 |
| Matmul/256 | 10.4 ms | 24.9 us | 24.7 us | 0.5% | 417x | 1.35e+03 |
| Matmul/512 | 96.1 ms | 183 us | 171 us | 5.6% | 525x | 1.47e+03 |
| MatmulShape/1/1/64 | 39.9 ns | 31.6 ns | 31.3 ns | 0.8% | 1.26x | 4.05 |
| MatmulShape/1/64/1 | 32.3 ns | 61.4 ns | 61.1 ns | 4.1% | 0.526x | 2.09 |
| MatmulShape/1/896/128 | 87.3 us | 1.03 us | 949 ns | 4.8% | 85.2x | 224 |
| MatmulShape/1/896/896 | 612 us | 7.8 us | 7.79 us | 0.3% | 78.6x | 206 |
| MatmulShape/1/896/4864 | 3.39 ms | 160 us | 139 us | 6.5% | 21.2x | 54.5 |
| MatmulShape/1/4864/896 | 3.66 ms | 150 us | 142 us | 4.7% | 24.4x | 58 |
| MatmulShape/16/16/64 | 4.77 us | 86.4 ns | 84.8 ns | 1.4% | 55.2x | 379 |
| MatmulShape/16/64/16 | 6.26 us | 299 ns | 297 ns | 4.6% | 21x | 110 |
| MatmulShape/16/896/128 | 1.39 ms | 3.14 us | 3.07 us | 1.1% | 445x | 1.17e+03 |
| MatmulShape/16/896/896 | 9.8 ms | 14.7 us | 14.4 us | 7.7% | 666x | 1.75e+03 |
| MatmulShape/16/896/4864 | 54.5 ms | 198 us | 191 us | 13.1% | 276x | 705 |
| MatmulShape/16/4864/896 | 58.7 ms | 200 us | 192 us | 3.1% | 293x | 696 |
| MatmulShape/128/64/128 | 371 us | 1.99 us | 1.96 us | 3.6% | 186x | 1.05e+03 |
| MatmulShape/128/128/64 | 535 us | 2.8 us | 2.77 us | 4.8% | 191x | 749 |
| MatmulShape/128/896/128 | 11.2 ms | 28.7 us | 28.6 us | 0.2% | 390x | 1.02e+03 |
| MatmulShape/128/896/896 | 78.4 ms | 123 us | 119 us | 5.6% | 638x | 1.67e+03 |
| MatmulShape/128/896/4864 | 436 ms | 1.12 ms | 1.01 ms | 4.7% | 389x | 996 |
| MatmulShape/128/4864/896 | 470 ms | 850 us | 845 us | 0.5% | 553x | 1.31e+03 |
| MatmulShape/512/64/512 | 6.3 ms | 26.4 us | 25.9 us | 1.9% | 239x | 1.27e+03 |
| MatmulShape/512/512/64 | 11.6 ms | 47.4 us | 47 us | 3.7% | 244x | 708 |
| MatmulShape/512/896/128 | 44.7 ms | 115 us | 114 us | 0.5% | 389x | 1.02e+03 |
| MatmulShape/512/896/896 | 314 ms | 491 us | 478 us | 2.9% | 639x | 1.67e+03 |
| MatmulShape/512/896/4864 | 1.74 s | 3.87 ms | 3.84 ms | 3.2% | 449x | 1.15e+03 |
| MatmulShape/512/4864/896 | 1.87 s | 3.02 ms | 2.97 ms | 0.8% | 621x | 1.48e+03 |

### Each kernel alone, and Accelerate

Median of 5 (cv in brackets). `tN` is the thread count. All kernels are
bit-identical to `matmul_naive` with their rounding; Accelerate is not.

| M x K x N | portable t1 | portable t4 | neon t1 | neon t4 | sme2 | Accelerate |
|---|---|---|---|---|---|---|
| 1 x 896 x 4864 | 208 us (4.3%) | 95.9 us (3.6%) | 202 us (1.0%) | 93.8 us (10.3%) | 149 us (11.3%) | 145 us (3.1%) |
| 16 x 896 x 896 | 1 ms (0.3%) | 284 us (1.9%) | 225 us (2.8%) | 81.9 us (2.9%) | 14.6 us (7.9%) | 14 us (9.3%) |
| 64 x 64 x 64 | 17.4 us (0.1%) | 17.4 us (0.6%) | 4.35 us (6.3%) | 4.35 us (3.2%) | 679 ns (1.3%) | 489 ns (0.2%) |
| 128 x 64 x 128 | 65.5 us (5.4%) | 65.7 us (1.8%) | 17.7 us (4.9%) | 17.4 us (0.2%) | 1.96 us (4.5%) | 1.44 us (3.3%) |
| 128 x 896 x 896 | 5.26 ms (3.7%) | 2.16 ms (1.4%) | 1.75 ms (2.6%) | 627 us (2.0%) | 120 us (3.0%) | 117 us (3.7%) |
| 128 x 896 x 4864 | 30.1 ms (2.8%) | 12 ms (2.0%) | 11 ms (2.2%) | 3.65 ms (7.3%) | 1.11 ms (8.6%) | 809 us (4.6%) |
| 128 x 4864 x 896 | 27.6 ms (0.5%) | 12.2 ms (1.1%) | 10.3 ms (1.6%) | 3.44 ms (2.3%) | 864 us (4.9%) | 840 us (3.7%) |
| 512 x 896 x 4864 | 111 ms (1.4%) | 35.7 ms (1.2%) | 41.7 ms (2.2%) | 14.1 ms (3.6%) | 3.92 ms (2.0%) | 2.33 ms (4.5%) |

Readings:

- Two cases got slower: `MatmulShape/1/64/1` (about 30 ns more per call) and,
  slightly and near its noise, `Attention/1`. Both are tiny products, where the
  cost of choosing a kernel is visible.
- One row times a wide matrix (the decode step's `1 x 896 x 4864`) is bound by
  memory. NEON on 4 threads was faster there than the single-threaded SME2 row
  path. Measured inside a whole block it was not (see "Later changes").
- Accelerate is faster than our SME2 kernel at some shapes (up to about 1.7x at
  `512 x 896 x 4864`, 1.4x at `128 x 896 x 4864`, 1.4x at `64 x 64 x 64`) and
  level at others. It stays benchmark-only: its accumulation order is not
  documented, so it cannot meet the bit-exact definition (ADR 0009).

### Where the block's time goes now

Measured with a scratch build of `block.cpp` and `attention.cpp` with a timer
around every call, linked against the unchanged library. Its totals are within
3% of the benchmarks. (An earlier sampled table here overstated matmul; it did
not agree with the standalone timings.)

| Case | matmul | softmax | swiglu | rmsnorm | rope | add | other |
|---|---|---|---|---|---|---|---|
| Block/1 | 96.5% | 0.1% | 0.6% | 0.1% | 0.9% | 0.1% | 1.7% |
| Block/16 | 88.4% | 0.7% | 6.6% | 1.2% | 1.0% | 0.3% | 1.8% |
| Block/128 | 74.2% | 8.3% | 11.9% | 2.2% | 1.2% | 0.9% | 1.3% |
| Block/512 | 57.6% | 25.1% | 11.2% | 2.1% | 1.2% | 1.9% | 0.9% |
| Attention/128 | 17.8% | 73.5% | - | - | - | 4.7% | 4.0% |
| Attention/512 | 14.7% | 79.7% | - | - | - | 4.8% | 0.8% |

Matmul still dominates short sequences. Softmax and SwiGLU, both bound by
`exp`, are next, and softmax is most of attention.

### `matmul_nt` (ADR 0006): not built

The `k^T` copy is 0.9% of `Attention/128` and 0.4% of `Attention/512`. A matmul
that reads `b` transposed would not be worth another kernel family now.

## Later changes: the decode step, exp ops and reductions

The tables above predate these. The numbers here are interleaved old/new runs
on the same host, so drift affects both sides alike.

### Decode step: SME2 across threads

Block wall time walking several layers' own weights in turn, seven interleaved
rounds against single-threaded SME2, medians. What changed is in ADR 0009 §4.

| S | layers | before | after |
|---|---|---|---|
| 1 | 1 | 906 us | 720 us |
| 1 | 8 | 917 us | 745 us |
| 16 | 8 | 1.35 ms | 979 us |
| 128 | 4 | 5.78 ms | 4.45 ms |
| 512 | 2 | 24.2 ms | 21.6 ms |

Tried and not kept: NEON on the pool instead (slower inside the block, though
faster in isolation), splitting from `k × n ≥ 2^19` (worse and noisier than
2^21), and workers spinning 50 or 200 us before sleeping.

### Exp ops, softmax and RMSNorm

"Before" is the tree after the decode-step change. Seven interleaved runs of
`forge_bench` with `--benchmark_min_time=0.3s`, median and range.

| Case | before | after | speedup |
|---|---|---|---|
| Sigmoid | 1.12 ms (1.12–1.14) | 485 us (485–485) | 2.3x |
| Silu | 1.12 ms (1.11–1.12) | 485 us (485–487) | 2.3x |
| Swiglu/1 | 5.2 us | 2.4 us | 2.1x |
| Swiglu/128 | 679 us (677–682) | 309 us (309–310) | 2.2x |
| Softmax | 1.75 ms (1.75–1.75) | 609 us (609–611) | 2.9x |
| Rmsnorm | 608 us (570–623) | 115 us (115–115) | 5.3x |
| Attention/1 | 4.7 us (4.6–5.1) | 4.8 us (4.7–5.1) | 0.99x |
| Attention/16 | 25.7 us (25.6–26.2) | 22.1 us (22.0–22.9) | 1.16x |
| Attention/128 | 579 us (576–582) | 303 us (301–305) | 1.9x |
| Attention/512 | 7.61 ms (7.60–7.61) | 3.70 ms (3.68–3.72) | 2.1x |
| Block/1 | 716 us (715–719) | 709 us (707–716) | 1.01x |
| Block/16 | 951 us (949–959) | 887 us (884–896) | 1.07x |
| Block/128 | 4.39 ms (4.38–4.42) | 3.59 ms (3.59–3.61) | 1.22x |
| Block/512 | 21.5 ms (21.4–21.7) | 15.5 ms (15.5–15.6) | 1.39x |

The block over several layers, decode-step change and these together (against
the first F-15 matmul kernels, seven interleaved rounds, medians): S=16 1.34 ms
to 913 us, S=128 5.77 ms to 3.64 ms, S=512 24.2 ms to 15.6 ms. At S=1 single
rounds ranged from 0.69 to 1.39 ms on both builds in the last runs, too noisy to
quote again.

Accuracy: ADR 0003 §2 (row errors) and ADR 0009 §9 (exhaustive ulp figures),
from `forge_op_margin` and `forge_exp_accuracy`.

### The profile after these changes

Timer build as above, one layer. "matmul" includes the pool's time.

| Case | matmul | softmax | swiglu | add | rope | rmsnorm | other |
|---|---|---|---|---|---|---|---|
| Block/1 | 95.8% | 0.1% | 0.4% | 0.1% | 1.1% | 0.1% | 2.4% |
| Block/16 | 89.7% | 0.5% | 4.7% | 0.5% | 1.2% | 0.5% | 2.9% |
| Block/128 | 80.4% | 4.5% | 8.7% | 1.6% | 1.9% | 0.7% | 2.2% |
| Block/512 | 71.1% | 13.5% | 8.0% | 3.1% | 1.9% | 0.6% | 1.8% |
| Attention/128 | 30.2% | 52.4% | - | 9.7% | - | - | 7.7% |
| Attention/512 | 30.8% | 57.3% | - | 10.1% | - | - | 1.8% |

Left as they are:

- `add`, `mul` and `scale` run at memory bandwidth already (about 120 GB/s on
  1M elements), so intrinsics would not help.
- `rope` is under 2% of the block. A single fused loop would be faster, but ADR
  0005 defines it as composed ops.
- The `k^T` copy and the head scatter are together under 1% of the block and
  about 1% of attention, so no blocked copy.
- Per-call checks: at S=1 everything that is not a timed call is about 2% of the
  block. A lone `attention` call at S=1 is mostly that overhead, but it takes
  under 5 us.

## Crossovers and constants

Chosen from a scratch timer (single runs, not the protocol above).

| Constant | Value |
|---|---|
| SME2 tile | `2V x 2V`; `V x 4V` when at most `V` rows and more than `2V` columns are left |
| SME2 packed panel | 16384 floats (64 KiB), so the k block is `8192 / V` |
| SME2 row path | 1 row, or 2 rows with `n <= (2V)^2` |
| SME2 used at all | `n >= 2V` and `m*k*n >= 4096`, otherwise NEON |
| NEON | 4 x 16 tile, k block 128, row path for 1 row, `b` never packed |
| AVX2+FMA | 6 x 16 tile, k block 256 (not tuned natively) |
| SSE2 | 4 x 8 tile, k block 256 (not tuned natively) |
| Portable | 4 x 4 tile, k block 256 |
| Threading starts | `m*k*n >= 2^21` (non-SME kernels) |
| SME2 split across threads | `k*n >= 2^21`, as well as the line above |
| Default threads | performance cores, or all physical cores on macOS with SME2; at most 8 |

`V` is the streaming vector length in floats (16 on this M4).

## Tried and not kept

- NEON: 6-row and 8-row tiles, a k block of 256, a narrower 2-vector tile, and
  packing `b` were all slower or no faster than the kept settings.
- SME2: a packed panel of 8192 floats was slightly slower and one of 32768 much
  slower at wide shapes. The row path for 3 rows lost to the wide tile.
- Threads below the crossover made products slower, not faster.

## Not measured

- x86-64 speed: only run under Rosetta here (the AVX2 kernel only with
  `ROSETTA_ADVERTISE_AVX=1`), which says nothing about real hardware. The x86 blocking constants are unverified.
- Linux and GCC, and any machine with a different SME vector length.
