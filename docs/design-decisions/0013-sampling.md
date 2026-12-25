# 0013 — Sampling

Status: accepted (F-20). Places the sampling family of ADR 0007 §7 in the C++
core: `core/include/forge/sampling.hpp`, `core/src/sampling.cpp`.

## Context

Sampling is arithmetic on logits, so ADR 0007 §7 puts it in the core. It runs
once per generated token over the whole vocabulary (151936 for
Qwen2.5-0.5B-Instruct, whose `generation_config.json` asks for temperature 0.7,
top-k 20, top-p 0.8 and repetition penalty 1.1). The behaviour follows
transformers 5.27.1 (`generation/logits_process.py`, `generation/utils.py`)
except where listed in §6.

## 1. Definition

Inputs: `V` F32 logits, the history (token ids, prompt included), the
parameters and the RNG state. Parameters are F32 and are widened to F64, so
"0.7" means `0.699999988079071`.

1. **Repetition penalty** `r`. For each *distinct* id in the history:
   `y = x / r` if `x > 0`, else `x * r`. Every other token has `y = x`.
2. **Rank.** One total order for the whole definition: larger `y` first, then
   lower id.
3. **Greedy** (`greedy`, or `temperature == 0`): the first token in that order.
   Nothing else below applies.
4. **Top-k** `k`: if `0 < k < V`, keep exactly the first `k` tokens.
5. **Temperature** `T`: each kept token gets the weight
   `w = exp((y - ymax) / T)`, and `w = 1` where `y == ymax`.
6. **Top-p** `p`: if `p < 1`, let `W` be the sum of the kept weights. Take
   tokens in rank order until their running sum reaches `p * W` (`>=`), at
   least one, and keep only those. Reaching `p` exactly is enough.
7. **Softmax.** Drop weights equal to 0; the probability of a kept token is
   `w / (sum of the kept w)`.
8. **Draw.** `u = next_double()`; walk the kept tokens in **ascending id**
   order, adding weights, and take the first with `u * sum < running sum`.
   There always is one: `u <= 1 - 2⁻⁵³` and `sum >= 1`, so `u * sum` rounds to
   less than `sum`, which the running sum reaches. The code keeps "else the
   last one" as an unreachable guard.

transformers orders its filters penalty, temperature, top-k, top-p. Dividing by
a positive `T` does not change the order of the values, so top-k selects the
same tokens before or after it. Here the order is defined on `y`, which keeps
it exact at any `T`.

## 2. Parameters and special values

| Parameter | Accepted | Off value |
|---|---|---|
| `temperature` | finite, `>= 0`; `0` is greedy | — |
| `top_k` | `>= 0` | `0` (also any `k >= V`) |
| `top_p` | `(0, 1]` | `1` |
| `repetition_penalty` | finite, `> 0` | `1` |

`temperature == 0` is accepted as an alias of greedy because it is the usual
command-line spelling and the limit of the distribution (up to ties, which the
rank order decides). transformers rejects it. Every parameter is checked even
when greedy would ignore it.

**Greedy still applies the repetition penalty**, as `generate()` does when
`generation_config` sets it: the penalty processor is added whether or not
`do_sample` is set.

- NaN in the logits: throws.
- `+Inf`: if any token has it, the `+Inf` tokens share the mass equally
  (`w = 1`, all others 0).
- `-Inf`: the token has weight 0 and cannot be drawn. All `-Inf`: throws.
- A history id outside `[0, V)`: throws.
- Weights can be subnormal; a weight that underflows to 0 drops the token.

All errors are `std::invalid_argument`. A call that throws has not advanced the
RNG or changed anything a later call can see.

## 3. Randomness

SplitMix64 (Steele, Lea, Flood, "Fast splittable pseudorandom number
generators", OOPSLA 2014; reference code by Vigna,
<https://prng.di.unimi.it/splitmix64.c>). `next_double` is the top 53 bits of
one output times 2⁻⁵³. A successful non-greedy `sample` takes exactly one
output, even when one token is left; greedy takes none. It is not a
cryptographic generator. Two seeds that differ by a small multiple of the
increment `0x9e3779b97f4a7c15` give shifted copies of one stream.

## 4. Reproducibility

The same logit bits, parameters, seed and history give the same probabilities
and the same token on every platform and compiler, assuming IEEE-754 F64 in the
default floating-point environment (round to nearest, no flush-to-zero):

- arithmetic on values is F64 `+ - * /` only;
- `exp` is our own (argument reduction by `ln 2` split in two, Taylor series to
  degree 13), because libm results differ between platforms. Against this
  machine's `std::exp`, 200000 arguments in `[-745, 0]` differed by at most
  1 ulp;
- `W` and the final sum run in ascending id order, the top-p prefix in rank
  order;
- the file is built with `-ffp-contract=off`;
- no `std::` distribution is used.

`tests/core/sampling_test.cpp` holds golden bits (probability bits, a hash of
the whole distribution and drawn tokens) that CI checks on Linux x86-64 and
macOS arm64. They were also reproduced by a separate pure-Python rendering of
§1 when they were committed.

**The limit:** this covers sampling only. The logits themselves differ between
arm64 (fused matmul) and x86-64 without AVX2+FMA (ADR 0009 §1), so a whole
generation is not promised to be the same across machine types.

## 5. Implementation

`Sampler` allocates its buffers for one vocabulary size in the constructor;
`sample` does not allocate. Top-k is a bounded heap (`O(V log k)`), followed by
a sort of the `k` ids, and `exp` runs for those `k` only. Top-p builds a heap
and pops until the mass is reached, so it orders only the prefix it keeps; on a
flat distribution that prefix is most of the vocabulary. With neither filter
nothing is sorted. No timing was measured.

`distribution()` returns the filtered (id, probability) pairs best first. It is
for tests and tools and allocates.

## 6. Differences from transformers

| Case | transformers | FORGE |
|---|---|---|
| Ties at the k-th place | keeps every token equal to the k-th | exactly `k`, lower ids first |
| Ties at the top-p cut | decided by an unstable ascending sort | lower ids kept first |
| `temperature = 0` | error | greedy |
| `+Inf` logit | softmax gives NaN | uniform over the `+Inf` tokens |
| History id `>= V` | ignored | error |
| Precision | `generate()` casts the scores to F32 | F64 |
| Parameters | F64 | F32 (the interface), widened to F64 |

**Parameters.** `0.7`, `0.8` and `1.1` reach transformers as doubles and FORGE
as the nearest floats, so the two filtered distributions differ by more than the
agreement in §7. Measured on F64 scores, 3024 random cases all using
temperature 0.7, top-k 20, top-p 0.8 and penalty 1.1
(`compare_sampling.py --double-params`): largest difference 2.01e-6 relative,
5.04e-7 absolute, no unexplained case. Comparing transformers with itself on the
same cases, doubles against their float roundings changed the token set in 5,
all with quantised (heavily tied) logits. This does not include `generate()`'s
F32 scores, which were not measured.

**Top-p boundary.** transformers sorts ascending, takes the cumulative softmax
and removes tokens with `cumulative <= 1 - p`, keeping at least the largest.
The token with mass `S` before it in descending order has ascending cumulative
`1 - S`, so it is removed exactly when `S >= p`: in exact arithmetic the same
set as §1.6, the boundary included. In floating point the two sides round
differently, so a mass within rounding of `p` can fall either way.

## 7. Validation

`tools/compare_sampling.py` runs transformers' processor classes on F64 scores
and compares with FORGE (through `forge_sampling_dump`). The reference gets the
parameters rounded to F32, as FORGE does, so this measures the arithmetic and
not the difference from `generate()` called with decimal parameters (§6).
Measured with
transformers 5.27.1, torch 2.16.0, numpy 2.5.5, seed 1: 3024 random cases,
vocabularies 1 to 151936 (24 of them at 151936), logit scales 0.01 to 1e4,
about a fifth quantised to force ties.

| Outcome | Cases | Differing tokens |
|---|---|---|
| Same set of tokens | 2897 | 0 |
| Tie at the top-p cut | 71 | 3086 |
| Tie at the k-th place | 56 | 574 |
| Unexplained | 0 | — |

For a tie at the k-th place the reference's top-p was recomputed with the tie
broken by id, after which the sets matched. Largest probability difference:
3.35e-12 relative (over probabilities above 1e-300), 2.22e-15 absolute. The
script fails above 1e-10 relative or on any unexplained case.

CI needs no transformers: `tests/data/sampling/transformers_cases.txt` holds 49
cases without a tie at a cut and their expected probabilities: 24 with the
target's parameters, one greedy case where the penalty decides the token, and 24
random ones. The test requires the same token set and
`|got - want| <= 1e-10 * want + 1e-300`.

Sources of the F64 differences: transformers computes `y / T - max(y / T)`,
FORGE `(y - ymax) / T`, and the two sum in different orders. The relative
difference of a weight grows with the size of its exponent.
