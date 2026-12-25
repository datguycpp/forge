# ADR 0016: KV cache and cached decoder (F-22)

Status: implemented in `models/` (`kv_cache.hpp`, `cached_decoder.hpp`) and
used by the CLI. The contracts are in the two headers.

## 1. The claim

Cached and uncached logits are **bit-identical**: for any division of the same
ids into prefill chunks and decode steps, at any thread count, the logits
`CachedDecoder` returns are those of `decoder_forward` for the last position.
The stored keys and values do not depend on the division. The comparison in
the tests is `memcmp`; there is no tolerance row.

Why it holds, position `i` of a sequence of `S`:

| Step | Why the other positions cannot change position `i`'s bits |
|---|---|
| Embedding, RMSNorm, gains, biases, RoPE, SwiGLU, residual adds | Work row by row. A vector kernel's result does not depend on where a value sits or how many follow (ADR 0009 §9). RoPE reads table row `i`, computed from `i` alone |
| Every matmul with weights, and Q @ K^T | Each output element is one accumulator over k, in ascending k, on every kernel and every split over threads (ADR 0009 §1) |
| softmax | Uncached: over `S` scores, those after `i` with `-inf` added. Cached: over the first `i+1`. `exp(-inf)` is `+0`, the maximum is the same, and the 16 lanes are chosen by index mod 16, so the lanes receive the same values plus zeros |
| P @ V | Uncached: `S` terms, those after `i` with weight `+0`. Cached: the chunk computes P over all cached positions plus the chunk, with zeros after `i`. Adding `0 * v` to an accumulator leaves it unchanged |

By induction over the layers, a stored key or value depends only on the ids up
to its position. This is also what makes it safe to keep any prefix of the
cache and continue with other ids (`truncate`, and the chat loop in §6).

### Where it does not hold

- **Non-finite values.** The uncached path computes position `i`'s scores
  against later keys too. A later key that gives a NaN or `+Inf` score makes
  `score + (-inf)` NaN, and a non-finite later value makes `0 * v` NaN: row
  `i` is then poisoned uncached and not cached. This needs an F32 overflow (or
  non-finite weights; the loader refuses those, a caller of the class can pass
  them). It can reach the logits, through the keys and values of row `i` in
  later layers. It cannot when every value of `decoder_forward` is finite.
- **Sign of zero.** An accumulator is `-0` only after a product underflowed to
  zero from below. A later `+0` term turns it into `+0`, so `attn_out` can
  differ in the sign of a zero. The following matmul starts its accumulator at
  `+0` and a `±0` term does not change a `+0` or non-zero sum, so reaching the
  logits would take further underflows to zero. It needs values near 1e-38.
- **Rounding mode.** Round-to-nearest. Rounding downward, `+0 + -0` is `-0`.
- **NaN payload and sign** are not specified (ADR 0009).
- **Across machines** with different matmul rounding, logits differ, cached or
  not.

## 2. Arithmetic on raw pointers

`core/src/raw_ops.hpp` is internal to `forge_core` and `forge_models`: matmul
with row strides, softmax, RMSNorm and SwiGLU rows, add, mul, scale and a RoPE
row. `ops::` runs through the same functions, so there is one implementation of
each; `ops::rope` now applies the row function to one row after another, with
the same staged rounding and the same scratch contents. `elementwise.cpp` and
`rope.cpp` are built with `-ffp-contract=off`.

`CachedDecoder` validates and allocates at construction and uses no `Tensor`
views afterwards, so `prefill` and `decode` do not allocate. Construction also
starts the pool's workers for the thread count of that moment.

Activations stay row-major [m, width] throughout: the heads of Q are strided
views of one matrix (`lda = d_model`), and each head's attention output is
written straight into its columns of the merged matrix (`ldc = d_model`).

## 3. Cache layout

One allocation; per layer and KV head, `K^T` as blocks of 256 positions, each
[d_head, 256], then `V` as [capacity, d_head]. `V` has to be one matrix: a
matmul cannot continue another's sum, so splitting P @ V would change bits.
`Q @ K^T` splits by columns without changing any.

The buffer is not cleared. Pages of positions never written stay untouched:
constructing the target's 768 MiB cache raised the peak resident size of a
process by 0.1 MiB (macOS, default allocator).

Measured for Q @ K^T alone, `d_head` 64, capacity 32768, 48 separate key
matrices walked in turn (one layer set of the target), median of 7 runs, Apple
M4, a machine shared with other work, ms:

| Query rows | Length | [d, capacity] | [d, capacity+16] | blocks of 64 | blocks of 256 | blocks of 1024 |
|---|---|---|---|---|---|---|
| 1 | 256 | 0.162 | 0.080 | 0.016 | 0.012 | 0.055 |
| 1 | 2048 | 0.91 | 0.70 | 0.62 | 0.65 | 1.28 |
| 1 | 8192 | 2.6 | 4.3 | 2.4 | 2.4 | 1.9 |
| 1 | 32768 | 21.9 | 18.2 | 12.4 | 11.0 | 9.9 |
| 64 | 256 | 0.97 | 0.68 | 0.46 | 0.23 | 0.34 |
| 64 | 2048 | 8.6 | 5.9 | 7.2 | 6.5 | 6.2 |
| 64 | 32768 | 91 | 83 | 96 | 90 | 92 |

These are choices between layouts, not published speeds. Blocks of 256 are
best or close to it everywhere. One [d, capacity] matrix also puts every row of
every head on its own page: the resident size of a short sequence would be at
least one page per row, 48 MiB of 16 KiB pages for the target at capacity
32768.

## 4. `max_chunk`

The default is 128 positions. Prefill of 1024 ids and 16 decode steps on the
target, capacity 2048, default threads, Apple M4 shared with other work (load
average about 7), two later runs of three (the first ran slower throughout):

| max_chunk | 1 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|
| prefill, s | 29.5 | 5.3 | 3.0 | 2.1 | 1.5 | 1.26 | 1.16 | 1.16 |
| scratch at capacity 32768, MiB | 8.9 | 10.3 | 11.9 | 15.0 | 21.4 | 34.1 | 59.5 | 110 |

Above 128 the gain is under a tenth and the scratch nearly doubles each step.
Decode does not depend on it (35 to 38 ms per token in those runs).

## 5. Memory

- Cache: `8 * layers * kv_heads * d_head` bytes per position. Qwen2.5-0.5B:
  24 576 bytes per position; 48 MiB at 2048 positions, 768 MiB at 32768.
- Scratch: one allocation, linear in `capacity` with `max_chunk` fixed:
  `(max_chunk + 1) * capacity` scores, `capacity * d_head` RoPE table values,
  `max_chunk` rows of the activations, one row of logits. There is no [S, S]
  mask and nothing quadratic in the sequence length. For the target with the
  default chunk, at capacity 32768: 34.1 MiB.

For comparison, the uncached workspace holds three [S, S] buffers: 12 GiB at
32768 positions.

## 6. The CLI

`cli::DecoderSource` keeps the ids its cache holds. For each call it keeps the
longest common prefix of those and the new ids (at most all but the last id,
whose logits it has to compute), truncates the cache to it and runs the rest:
one `decode` per generated token, and in chat only what the new turn adds. By
§1 a kept position is what a fresh run would have stored, however the ids were
obtained, so no check beyond equality of the ids is needed. The last token of
an answer is never fed back and so is not in the cache.

The cache is made for the whole context when the memory limit allows (only
touched pages are used), otherwise for the sequences planned; growing it then
starts from empty. `--stats` prints how many prompt tokens came from the cache.
`--no-cache` uses `decoder_forward` over the whole sequence at every step; the
tests and `tools/compare_generation.py greedy` compare the two.

On the target, `tools/compare_generation.py greedy` (transformers 5.27.1,
torch 2.16.0, macOS arm64; 52 runs of at most 64 new tokens, prompts up to 847
tokens) gave the same ids with the cache, with `--no-cache` and from
transformers with and without its cache. The opt-in test
`CachedDecoderRealModel` compares the logits bit for bit with
`decoder_forward` at lengths up to 1100.

## 7. Errors and cancel

- Every refusal (moved-from object, cache of another config, no ids, an id
  outside the vocabulary) is checked before anything changes.
- `length + ids > min(cache capacity, decoder capacity)` throws
  `KvCacheOverflow`, a `std::length_error`, before any work.
- The length advances only when a chunk is finished. A cancel (read before
  each layer and after the last) or an exception from the `after_layer` hook
  discards the current chunk; finished chunks stay, `cache.length()` says how
  many, and a cancelled call returns an empty span.
- A cache continued with other weights of the same config is not detected.

## 8. Not covered

Batching, sharing a prefix between sequences, eviction or a sliding window,
persisting a cache, a quantized cache, and a GPU layout (Phase 6; the layout is
private).
