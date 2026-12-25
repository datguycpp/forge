# ADR 0018: Weight types and quantization (Phase 7)

Status: accepted; implemented by F-28 to F-32. Extends ADR 0002 §3 (dtypes),
ADR 0009 (CPU matmul), ADR 0004 (Metal) and ADR 0014 (loading).

Sources, read 2026-12-26:

- **ACLE**: Arm C Language Extensions, main branch
  (<https://github.com/ARM-software/acle/blob/main/main/acle.md>, sha256
  `970b1f73…81e251`): SME2 intrinsics (LUTI4, `SMOPA`, multi-vector `SDOT`,
  `SCVTF` and `FMLA` on ZA groups), Neon dot product and `__ARM_FEATURE_*`.
- **ISA**: A64 instruction set, DDI 0602
  (<https://support.arm.com/documentation/ddi0602/>).
- **MSL**: Metal Shading Language Specification 4.1, 2026-06-04: §2.1 (`bfloat`,
  Metal 3.1), §2.4 (SIMD-group matrix types), §6.8 (their functions).

## Context

A decode step is limited by memory bandwidth: 43 tokens/s is 85 GB/s of F32
weights (ADR 0004). Fewer bytes per weight are the way to a faster step, and to
models that do not fit as F32.

## 1. Storage types and the compute type

Compute stays F32. `DType` gains three types that only a weight matrix can have:

| dtype | bytes per weight | value |
|---|---|---|
| BF16 | 2 | the stored BF16 number |
| Q8 | 1.0625 | int8 code x BF16 scale |
| Q4 | 0.5625 | 4-bit code x BF16 scale |

Norm gains and biases stay F32: 0.02% of the model. Every matrix has its own
dtype, so a model may mix them. The public ops keep refusing everything but F32;
the cached decoders read the other types through internal kernels. The uncached
reference decoder stays F32 only.

**FP16 is left out.** It has the size of BF16 and Qwen2.5's weights are BF16.
Converting them to FP16 changes 123,027 of the 494,032,768 weights of the 0.5B
model (0.025%) and 251,985 of 1,543,714,304 of the 1.5B model: values below
2^-14 become subnormal and lose bits, and 716 and 2,700 of them become 0. Nothing
overflows (largest magnitude 316). BF16 loses nothing and widens with a shift,
so on this hardware FP16 would be a worse BF16.

## 2. The block formats

`core/include/forge/quant.hpp` is the definition. In short: 32 consecutive
inputs of one output share a scale; blocks are laid out in panels of 64 outputs,
in groups of 4 inputs. One layout serves the CPU and the GPU, so the weights
exist once in shared memory.

Choices, and what they rest on (perplexity and mean KL divergence from F32 on
WikiText-2; a prototype in PyTorch, 12 windows of 1024 tokens, Qwen2.5-0.5B, F32
perplexity 16.295):

- **Blocks of 32 along the input.** A dot product then sums whole blocks in
  integers. 16 would be more accurate for Q4 (17.97 against 18.70) at 5 bits
  instead of 4.5.
- **Symmetric.** With a zero point per block Q4 improves from 18.70 to 18.49,
  which does not pay for a second table and a correction term in every kernel.
- **The Q4 scale comes from the signed extreme**, so that the largest weight is
  exactly -8 steps: better than -7 .. 7 (21.67 against 22.07, 6 windows). A
  search for the scale with the least squared error was no better (21.62) and
  loads several times slower.
- **BF16 scales, rounded away from zero.** 8 x 8 significant bits fit in F32, so
  a dequantized weight is exact and "the dequantized matrix" is well defined.
  Rounding up keeps the extreme inside the code range. It costs up to 0.8% of a
  step.
- **4 inputs x 64 outputs per group** is what `SDOT`, `SMOPA` and AVX2's
  `PMADDUBSW` take without shuffling, 64 outputs are four 512-bit vectors, and a
  GPU threadgroup owns one panel.
- Q8 leaves out -128: `PMADDUBSW` would saturate on 2 x 128 x 128.

Rounding, ties, subnormals, the error bound and padding are specified in the
header. NaN and infinity are refused, as the loader already does, and so are
magnitudes above 2^127, for which code x scale could overflow.

## 3. Which matrices

A weight type of a model is a policy over matrices, not a dtype
(`models::matrix_dtype`):

- `int8`: Q8 everywhere, the token matrix included.
- `int4`: Q4, but Q8 for the token matrix (or an untied head), `v_proj` and
  `down_proj`.

| Qwen2.5-0.5B | perplexity | KL | same top token |
|---|---|---|---|
| F32 | 16.295 | 0 | 100% |
| Q8 everywhere | 16.320 | 0.0026 | 96.8% |
| Q4 everywhere | 19.598 | 0.1918 | 76.8% |
| Q4, token matrix Q8 | 18.699 | 0.1489 | 80.1% |
| and `v_proj`, `down_proj` Q8 (`int4`) | 17.340 | 0.0740 | 85.4% |

On Qwen2.5-1.5B (3 windows, F32 9.762) the same four are 9.772, 11.160, 10.720
and 10.250. The mixture takes 400 MB instead of 346 MB on the 0.5B model and
halves the loss. These numbers chose the design; the ones to quote are those of
the finished implementation in `docs/benchmarks/`.

## 4. CPU arithmetic

**BF16** goes through the F32 kernels, widened at the load. The bits are those of
the F32 path.

**Q8 and Q4 use integer dot products**, so the input is quantized too, to int8
with one scale per 32 values, for each row anew. The alternative, widening the
codes and computing in F32, needs no input rounding but was measured at 14 to 22
ms for 0.47 G weights (one decode step of the 0.5B model, one thread, SME2)
against 6.9 ms (Q8) and 4.8 ms (Q4) with integers, and 25.8 ms for F32. The
input rounding moves the KL divergence of Q8 from 0.0010 to 0.0027 and that of Q4
by 1%.

`core/src/cpu/quant_kernels.hpp` defines the result exactly: integer sums over a
block, one product, one fused add, blocks in ascending order. The sums are exact
in any order, so **every kernel on every platform gives the same bits**, at any
thread count and for any division of a prompt into chunks. The machine without
fused multiply-add pays for it with a slow `fma`.

The error of a product has three parts, tested apart:

- weights: `|W - W'|` from the header's bound;
- input: at most `sx / 2` per value, `sx` = max/127 of its block of 32;
- arithmetic: at most `(blocks + 2) x 2^-24` of the sum of the magnitudes of the
  block terms.

| Kernel | Needs | One row | Up to 16 rows |
|---|---|---|---|
| SME2 | `FEAT_SME2` | `SDOT` into ZA, four vectors a step | `SMOPA` into ZA0-1, F32 accumulators in ZA2-3 |
| NEON | `FEAT_DotProd` | `SDOT` by element | the same, 4 rows x 16 outputs |
| AVX2 | AVX2 and FMA | `PMADDUBSW`, `PMADDWD` | 4 rows x 16 outputs |
| portable | nothing | plain C++ | plain C++ |

Q4 codes are expanded with `LUTI4` from ZT0 on SME2, with shifts elsewhere.
Keeping the F32 accumulators of the tile kernel in ZA matters: writing them to
memory after every block was 2.8 times slower. `FEAT_I8MM` (`SMMLA`) and
`FEAT_BF16` were not used: `SMMLA` pairs rows and wants another layout, and
`BFMMLA` rounds differently from F32 arithmetic, which would end the
bit-identity of BF16.

## 5. GPU arithmetic

The GPU has no fast integer dot product but plenty of F32 arithmetic for the
bandwidth it has, so the input stays F32 and weights are dequantized in the
kernel, exactly. A Q8 or Q4 product on the GPU is therefore the F32 product of
the dequantized matrix, held to the tolerance rows of ADR 0003 for the GPU
without new ones. Measured on the prototype, 0.47 G weights in one-row products:
18.0 ms F32, 9.2 ms BF16, 5.3 ms Q8, 3.1 ms Q4, all at 85 to 105 GB/s.

The two backends round the input differently for Q8 and Q4, so their greedy
output can differ where two tokens are nearly tied.

## 6. Files

**Quantized while loading**, a slice of a matrix at a time: per thread, only the
slice being converted (about 2^18 weights) exists in F32. There is no
quantized file format: converting while loading is faster than loading F32 (F-32,
[report](../benchmarks/2026-12-26-quantization.md)).

**Sharded models** are read through `formats::TensorFiles`. The index is as
untrusted as the shards: names cannot leave the directory, the index and the
shards must describe the same set of tensors exactly, and `total_size` must be
right when given.

**The memory check** compares the bytes of the chosen types with the physical
memory.

## 7. Selection

`auto` keeps what the files hold: BF16 for a model stored as BF16, F32
otherwise. It changes no result on the CPU and is the default of the command
line, the C interface and Rust. `LoadOptions` itself defaults to F32, which the
uncached reference decoder needs. `int8` and `int4` change the output and are
only ever used when asked for: `--weights` in the command line, a parameter of
`forge_model_load`, `Model::load_with` in Rust. The measurements behind this are in
the [report](../benchmarks/2026-12-26-quantization.md).

`forge_model_load` gets the parameter instead of a second function because the
interface is at its limit of 20 (ADR 0017); nothing outside this repository uses
it yet.
