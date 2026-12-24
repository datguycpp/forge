# 0009 — CPU matmul kernels and threading

Status: accepted (F-15). Extends ADR 0002 §5 (thread-safety) and ADR 0003 §2
(matmul row derivation). ADR 0004 stays reserved for backend dispatch: what is
chosen here is a kernel inside the CPU backend, not a backend.

## Context

The naive i-j-k matmul took over 99% of a transformer block at Qwen2.5-0.5B
dimensions. Numbers, before and after, are in
`docs/benchmarks/2026-12-25-cpu-kernels.md`.

## 1. The definition is unchanged, and now explicit

Each output element is one F32 accumulator that starts at +0 and takes the K
terms in ascending k. A step is either fused or a rounded multiply then a
rounded add:

- **Fused:** arm64, and x86-64 with AVX2 and FMA.
- **Multiply then add:** x86-64 without them, and every other target.

The mode is fixed for the life of the process (`ops::matmul_rounding()`).
`ops::matmul_naive(a, b, out, rounding)` is the public reference and names its
mode instead of leaving it to the compiler. The files that could contract are
built with `-ffp-contract=off`. The old kernel cannot be matched as a whole:
AppleClang on arm64 fused it for N > 1 but mixed both modes for N = 1.

Every kernel matches the reference bit for bit. The exception is which NaN is
produced: position is the contract, payload and sign are not. Blocking keeps
this by parking the accumulator in the output between k blocks and continuing
from it. No kernel skips a zero multiplicand (0 × Inf is NaN).

## 2. Kernels and dispatch

`core/src/cpu` holds five kernels; an internal list
(`cpu::matmul_kernels()`) lets tests and benchmarks run each one.

| Kernel | Compiled for | Selected at run time when | Mode |
|---|---|---|---|
| SME2 | arm64, compiler passes the SME2 check | `FEAT_SME2` (macOS sysctl, Linux `HWCAP2_SME2`) | fused |
| NEON | arm64 | always | fused |
| AVX2+FMA | x86-64 | CPUID reports both and XCR0 has the YMM state | fused |
| SSE2 | x86-64 | no AVX2+FMA | mul, add |
| Portable | everything | no other kernel | mul, add |

- ISA extensions are enabled per function with target attributes, not per file
  with `-m` flags, so no AVX copy of a shared inline function can reach a
  baseline CPU.
- `FORGE_ENABLE_SME2=OFF` leaves SME2 out, as does a compiler that cannot build
  it. **SME2 is Clang only for now:** the CMake check and the kernel use Clang's
  `target("sme2")`, GCC spells it `target("+sme2")`, so a GCC arm64 build gets
  NEON. CMake prints whether SME2 is built.
- On an SME2 machine, `ops::matmul` uses NEON for products narrower than one
  SME2 column tile or with `M*K*N < 4096`. When it splits an SME2 product
  across threads is in §4.
- SME2 reads the streaming vector length at run time and assumes no value.

### SME2 and ZA

The kernels switch ZA on and off themselves and are declared
`__arm_inout("za")`. `__arm_new("za")` would need `__arm_tpidr2_save` from
compiler-rt, which a `-nodefaultlibs` link does not provide; the Rust crate
links the static archive that way and failed to link. The case that routine
serves, a caller with a lazy ZA save pending (`TPIDR2_EL0 != 0`), runs the NEON
kernel instead. That branch has no test: it needs a caller that holds live ZA
state.

## 3. Workspace

No heap allocation and no tensor allocation (ADR 0002 §6). The only buffers are
on the stack of the thread that runs the kernel, the caller or a worker:

- SME2: the transposed panel of `a`, 64 KiB. A split SME2 product (§4) uses
  64 KiB on each participating worker's stack as well as on the caller's.
- x86-64 and portable: the packed strip of `b`, `k block × tile width` floats
  (at most 16 KiB).
- NEON: none; `b` is read in place.

## 4. Threading

Kernels split the output into rectangles, each computed over the whole of k, so
the split cannot change a bit.

**SME2 is split only when `k × n ≥ 2^21`** (b is 8 MiB or more). The M4 has one
SME unit per core cluster, so threads sharing a unit get in each other's way:
on products whose b stays in cache, splitting was up to 2× slower. A large b
makes the product memory-bound, and then the efficiency cluster's own unit and
memory path help. This covers the decode step, whose one-row products over the
weights are the slowest part of the block. Measured on the whole block with
several layers' weights walked in turn (seven interleaved rounds against
single-threaded SME2, medians):

| S | 1 | 16 | 128 | 512 |
|---|---|---|---|---|
| block time saved | 19–21% | 27% | 23% | 11% |

Splitting NEON instead of SME2 was slower inside the block, although it was
faster in an isolated benchmark of one wide row. Because the gain needs the
efficiency cores, the default thread count on a macOS machine with SME2 is all
physical cores (at most 8). Workers do not spin before sleeping: spinning for
50 or 200 µs gained nothing and often lost.

- One persistent pool, created on first use, with detached workers. It is
  never destroyed, so no worker can touch a dead object during process exit.
- One job at a time. A concurrent or nested caller finds the pool busy and
  runs on its own thread.
- A forked child has no workers; it detects this by process id and runs
  serially.
- Workers copy the caller's floating-point environment.
- Workers run only `noexcept` kernels. If a thread cannot be created, the job
  runs with those that exist.
- Products below `M*K*N = 2^21` stay on the caller: threading them was slower.
- `ops::set_num_threads(n)`: 1 never touches the pool, 0 restores the default
  (performance cores, or all physical cores on macOS with SME2; at most 8), at
  most 64. Where the OS gives no core count (Linux, for one), the usable
  logical CPUs are counted instead, and that count is halved on x86-64.

**Relation to ADR 0002 §5.** That section says `ops::` functions use no global
state and may run concurrently. The pool and the thread count are process-wide
state. Both change only speed: results do not depend on them, and concurrent
calls on distinct outputs stay safe. This is the exception, and it is limited
to that.

## 5. Accelerate: benchmark only

`cblas_sgemm` is faster than the SME2 kernel at some shapes (up to about 1.7×
in our measurements). It is not used: its accumulation order is not documented,
so it cannot meet §1, and results would depend on the OS version.
`FORGE_BENCH_ACCELERATE` (default OFF) adds it to `forge_bench`.

## 6. Accuracy

The ADR 0003 matmul row and its tolerances are unchanged. The margin was
measured again for every kernel with `forge_matmul_margin`; the table is in
ADR 0003 §2. At the validated limit K = 16384 the worst margin observed is
3.7× (independent NumPy loop, 8 seeds); the tool's own 8 seeds give 4.2×
(fused) and 4.5× (multiply then add).

FMOPA, FMLA to ZA, NEON and AVX2 FMA steps agree bit for bit with `std::fma` on
the inputs tested, subnormals included. Arm documents that ZA-targeting
instructions do not set the FPSR exception flags and produce default NaNs; do
not rely on FP exception flags after a matmul.

## 7. Testing

`tests/core/ops_matmul_kernels_test.cpp` compares every available kernel with
the reference bitwise:

- Shapes derived from each kernel's exported blocking constants (±1 around
  each), primes, tall, wide, empty and K = 0.
- Thread counts 1, 2, 3 and more than the cores, with the size threshold
  lowered so small shapes split too.
- Unaligned pointers, NaN, Inf, subnormal and signed-zero inputs, guard bytes
  around the output, concurrent callers and repeated runs.

A deliberately dropped k step at a block edge made five tests fail. The CI
`tsan` job (`FORGE_ENABLE_TSAN`) runs the suite under ThreadSanitizer.

## 8. Known gaps

- **CI may not run SME2.** GitHub's documentation lists the `macos-latest`
  runner as an M1, which has no SME. The SME2 path is verified on a developer
  M4 only.
- The x86-64 kernels were run under Rosetta only. Rosetta reports AVX2 and FMA
  only with `ROSETTA_ADVERTISE_AVX=1` set, so the AVX2 kernel is tested only in
  such a run. Speed and blocking constants are unverified on real hardware.
- The GCC and Linux build of these files was not run locally.
- Only one SME vector length (512 bits) was run.
- The SME2 split threshold and thread count were measured on a base M4 only.

## 9. The exp-based ops

`sigmoid`, `silu` and `swiglu` use one exp kernel
(`core/src/cpu/vecmath_body.hpp`), written once for portable, NEON, SSE2 and
AVX2, and selected at run time like the matmul kernels.

- `exp(x) = 2^n · exp(r)`, `|r| ≤ ln 2 / 2`, with a minimax polynomial derived
  by `lab/exp_coeffs.py`. The 2^n is applied in two steps, so results reach the
  subnormals and infinity, and overflow begins at the same input as libm.
- The input is clamped only where one of the two factors is exactly `+0` or
  `+Inf`, so `exp(-Inf)` is `+0`, `exp(+Inf)` is `+Inf` and the declared values
  at infinities, NaN and zeros hold in every rounding mode (a masked softmax
  position is exactly `+0`). The signed zero or 1 of a large finite input is a
  round-to-nearest property.
- There is no scalar path: a tail goes through a padded vector, so a value
  cannot depend on its position. NEON and AVX2 fuse the polynomial steps, SSE2
  and portable do not; kernels with the same rounding give the same bits.
- The formulas and their declared limits are those of `ops.hpp`, unchanged.

Worst error over all 2^32 inputs (`forge_exp_accuracy`, round-to-nearest, Apple
M4), in ulps. For `sigmoid` and `silu`, inputs where `exp(-x)` overflows F32 are
held to the declared signed zero instead.

| | exp | sigmoid | silu |
|---|---|---|---|
| libm (the earlier loops) | 0.51 | 2.48 | 2.38 |
| fused (NEON) | 1.01 | 2.48 | 2.44 |
| multiply then add (portable) | 0.98 | 2.48 | 2.44 |

On N(0,1) inputs the sigmoid, SiLU and SwiGLU errors that enter ADR 0003's rows
are the same as with libm to three digits (`forge_op_margin`). Accuracy under
other rounding modes was not measured.

`softmax` and `rmsnorm` run in the same kernels. Their sums use 16 lanes on
every architecture, so the result does not depend on the vector width, and the
lanes keep four NEON additions in flight where one accumulator has a single
serial chain. RMSNorm multiplies then adds on every kernel, so it gives the same
bits everywhere. Softmax and RMSNorm errors fell; the table is in ADR 0003 §2.
A very short row costs slightly more than the old scalar loop (attention at S=1
is about 3% slower; the block does not show it).

## References

- Arm C Language Extensions: <https://arm-software.github.io/acle/main/acle.html>
- Arm, FMOPA (non-widening):
  <https://support.arm.com/documentation/111108/2026-12/SME-Instructions/FMOPA--non-widening---Floating-point-outer-product--accumulating->
- Arm Architecture Reference Manual, floating-point behaviour of instructions
  targeting ZA (D22.6 and the SME supplement, B3.5).
- Apple, determining instruction set characteristics:
  <https://developer.apple.com/documentation/kernel/1387446-sysctlbyname/determining_instruction_set_characteristics>
- Linux arm64 ELF hwcaps: <https://docs.kernel.org/arch/arm64/elf_hwcaps.html>
- GitHub-hosted runners:
  <https://docs.github.com/en/actions/reference/runners/github-hosted-runners>
