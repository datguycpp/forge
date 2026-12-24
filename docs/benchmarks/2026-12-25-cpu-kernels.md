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
