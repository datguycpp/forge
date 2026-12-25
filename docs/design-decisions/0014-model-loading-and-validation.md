# 0014 — Model loading and validation against transformers

Status: accepted (F-19). Builds on ADR 0010 (decoder), ADR 0011 (formats) and ADR 0003 (tolerance criterion).

## 1. Loading

`models::load_model(dir, options)` reads `config.json`, `generation_config.json` (optional) and `model.safetensors`, and returns the decoder's config and weights.

- **Exact tensor set.** The Qwen2 names (`model.embed_tokens.weight`, `model.layers.N.…`, `model.norm.weight`, `lm_head.weight` when untied). A missing tensor, a tensor nothing asked for, a wrong shape or a dtype other than BF16 or F32 is an error that names the tensor. Every tensor is checked before the first one is allocated.
- **Tied head.** With `tie_word_embeddings`, a stored `lm_head.weight` is accepted only when its dtype, shape and bytes equal those of the embedding, and it is then ignored. Otherwise one of the two would be silently unused, so it is an error.
- **Sharded files** are refused by name. The target model is one file. (Read since F-29, ADR 0018.)
- **Non-finite weights** are refused, naming the tensor. The reference libraries load them; here a NaN in a weight means a damaged file, and it would otherwise surface as nonsense text.
- **`generation_config.json`** may be absent. One that exists but cannot be examined or parsed is an error, because its stop tokens take precedence over those in `config.json`.
- **Conversion.** (Matrices can be held in other types since ADR 0018.) Everything becomes F32 in memory the result owns. Matrices are transposed from the file's `[out, in]` to `[in, out]`, the embedding to `[d_model, vocab]`. Each task reads its rows with `pread()` into a reusable per-thread buffer and the file is closed before `load_model` returns, so no view into it escapes and shortening the file during or after loading gives `ParseError` rather than SIGBUS (ADR 0011 §4). The remaining risk is a file rewritten in place while it loads.
- **Threads.** Plain `std::thread`s (Apple's libc++ has no `std::jthread`), at most 8 by default, sharing a task list of about 256k elements each. The result does not depend on the count.
- **Memory.** A model whose F32 weights exceed physical memory is refused from the config alone, with a message. Free memory is not guessed at. The peak is the F32 weights plus a few MiB of conversion buffers (2.04 GB resident for the 0.5B model; [measurements](../benchmarks/2026-12-25-model-loading.md)).
- **Nothing partial.** Errors are exceptions; no `LoadedModel` exists until every tensor is converted and `validate_decoder_weights` has passed.

## 2. The reference

transformers is not an F64 reference even after `model.double()`: in 5.27.1, `modeling_qwen2.py` computes the rotary tables, the attention softmax and RMSNorm in float32. So `tools/reference_qwen2.py` has its own forward pass, written from the architecture in NumPy float64 (every operation, RoPE angles included), with its own Safetensors reader. It takes the config's decimal `rms_norm_eps` in F64, where FORGE takes the F32 value.

It was checked against transformers before FORGE was compared with it: on the real model, over 8 kinds of prompt and 3317 positions, against transformers in float64 with the three float32 places patched to F64 (`--mode f64-patched`), every layer's hidden states agree to ≤ 3.9e-14 (max|d| / max|ref|; ≤ 3.0e-13 with the largest channels left out) and logits to max|d| 1.3e-12. The committed references of the tiny models agree with it to about 1e-15.

Versions for every number here: Python 3.13.7, NumPy 2.5.5, torch 2.16.0, transformers 5.27.1, safetensors 0.8.0, attention implementation `eager`, CPU, on an Apple M4 (macOS 27.3). Weights are BF16 in the file, converted exactly.

## 3. FORGE against the reference

Prompts (token ids written by `reference_qwen2.py prompts`): short English (5 tokens), chat template (40), Chinese (22), Python code (69), numbers (77), emoji and mixed scripts (31), a single token (1), and the first 1024 and 2048 tokens of the model's licence file. 3317 positions.

Worst value over all prompts and positions. "max" is max|d| / max|ref| over one prompt's stage; "L2" is ‖d‖ / ‖ref‖ of one position; "trim" is max|d| / max|ref| of one position without its 16 largest |ref| channels. "tf32" is transformers in float32, "tf64" transformers after `model.double()` (float32 in the three places), all against the same F64 reference.

| stage | FORGE max | FORGE L2 | FORGE trim | tf32 max | tf32 L2 | tf32 trim | tf64 max | tf64 L2 | tf64 trim |
|---|---|---|---|---|---|---|---|---|---|
| embedding | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| layer 0 | 1.35e-05 | 1.12e-05 | 2.39e-05 | 1.68e-05 | 2.19e-05 | 7.72e-05 | 3.67e-06 | 1.26e-05 | 1.75e-05 |
| layer 1 | 4.71e-06 | 7.29e-06 | 2.28e-05 | 8.22e-06 | 2.19e-05 | 5.14e-05 | 3.41e-06 | 1.19e-05 | 3.14e-05 |
| layer 2 | 3.55e-06 | 8.75e-06 | 1.44e-05 | 2.85e-06 | 2.41e-05 | 3.78e-05 | 1.85e-07 | 1.55e-05 | 2.94e-05 |
| layer 3 | 1.88e-06 | 9.00e-06 | 1.39e-05 | 1.66e-06 | 2.62e-05 | 5.80e-05 | 1.09e-07 | 1.57e-05 | 3.27e-05 |
| layer 4 | 1.90e-06 | 7.72e-06 | 1.18e-05 | 1.69e-06 | 2.35e-05 | 3.58e-05 | 1.09e-07 | 1.68e-05 | 2.08e-05 |
| layer 5 | 1.86e-06 | 7.15e-06 | 1.02e-05 | 1.63e-06 | 2.39e-05 | 3.52e-05 | 1.09e-07 | 1.92e-05 | 3.21e-05 |
| layer 6 | 1.86e-06 | 8.16e-06 | 1.57e-05 | 1.62e-06 | 2.90e-05 | 4.69e-05 | 1.08e-07 | 2.89e-05 | 4.84e-05 |
| layer 7 | 1.86e-06 | 8.44e-06 | 1.32e-05 | 1.57e-06 | 2.63e-05 | 4.14e-05 | 1.09e-07 | 2.97e-05 | 4.30e-05 |
| layer 8 | 1.86e-06 | 7.75e-06 | 1.46e-05 | 1.63e-06 | 2.69e-05 | 5.36e-05 | 1.09e-07 | 2.65e-05 | 4.11e-05 |
| layer 9 | 1.82e-06 | 8.05e-06 | 2.32e-05 | 1.63e-06 | 2.62e-05 | 7.11e-05 | 1.09e-07 | 2.59e-05 | 5.99e-05 |
| layer 10 | 1.78e-06 | 7.80e-06 | 2.10e-05 | 1.64e-06 | 2.38e-05 | 4.78e-05 | 1.09e-07 | 2.57e-05 | 4.00e-05 |
| layer 11 | 1.81e-06 | 7.56e-06 | 1.47e-05 | 1.67e-06 | 2.48e-05 | 4.76e-05 | 1.08e-07 | 2.47e-05 | 4.89e-05 |
| layer 12 | 1.77e-06 | 7.46e-06 | 1.31e-05 | 1.68e-06 | 2.40e-05 | 4.39e-05 | 1.08e-07 | 2.43e-05 | 3.77e-05 |
| layer 13 | 1.76e-06 | 6.97e-06 | 2.01e-05 | 1.70e-06 | 2.24e-05 | 6.15e-05 | 1.08e-07 | 2.26e-05 | 4.20e-05 |
| layer 14 | 1.73e-06 | 6.93e-06 | 1.19e-05 | 1.69e-06 | 2.09e-05 | 3.94e-05 | 1.08e-07 | 2.13e-05 | 3.99e-05 |
| layer 15 | 1.72e-06 | 6.47e-06 | 2.52e-05 | 1.72e-06 | 1.81e-05 | 4.15e-05 | 1.08e-07 | 1.89e-05 | 4.11e-05 |
| layer 16 | 1.72e-06 | 6.82e-06 | 1.72e-05 | 1.71e-06 | 1.91e-05 | 4.71e-05 | 1.08e-07 | 1.88e-05 | 4.40e-05 |
| layer 17 | 1.71e-06 | 7.11e-06 | 1.74e-05 | 1.71e-06 | 2.01e-05 | 4.50e-05 | 1.08e-07 | 1.83e-05 | 4.62e-05 |
| layer 18 | 1.76e-06 | 7.22e-06 | 1.84e-05 | 1.76e-06 | 2.22e-05 | 4.61e-05 | 1.08e-07 | 1.96e-05 | 4.04e-05 |
| layer 19 | 1.75e-06 | 8.43e-06 | 1.86e-05 | 1.75e-06 | 2.96e-05 | 6.67e-05 | 1.33e-07 | 2.61e-05 | 6.50e-05 |
| layer 20 | 1.78e-06 | 9.32e-06 | 1.88e-05 | 1.78e-06 | 2.90e-05 | 6.47e-05 | 1.26e-07 | 2.54e-05 | 5.09e-05 |
| layer 21 | 1.36e-04 | 9.14e-05 | 1.25e-04 | 5.96e-05 | 4.95e-05 | 1.16e-04 | 6.61e-06 | 2.58e-05 | 5.64e-05 |
| layer 22 | 9.22e-05 | 4.89e-05 | 6.79e-05 | 2.38e-05 | 3.33e-05 | 6.17e-05 | 6.67e-06 | 2.92e-05 | 6.37e-05 |
| layer 23 | 4.99e-05 | 4.74e-05 | 1.18e-04 | 3.29e-05 | 4.18e-05 | 1.55e-04 | 1.71e-05 | 3.68e-05 | 1.86e-04 |
| final norm | 3.88e-05 | 4.36e-05 | 8.68e-05 | 1.94e-05 | 4.09e-05 | 1.21e-04 | 1.71e-05 | 3.66e-05 | 9.59e-05 |

| logits | FORGE | tf32 | tf64 |
|---|---|---|---|
| max\|d\| | 7.13e-04 | 1.13e-03 | 9.35e-04 |
| max\|d\| / max\|ref\| per position | 4.77e-05 | 5.51e-05 | 4.58e-05 |
| ‖d‖ / ‖ref‖ per position | 4.11e-05 | 2.93e-05 | 2.88e-05 |
| argmax agreement | 3317/3317 | 3317/3317 | 3317/3317 |

The smallest gap between the two largest reference logits at any position is 5.48e-03, 7.7 times FORGE's largest logit error.

**FORGE's error is of the size normal for F32**: close to transformers float32 at most stages, better in L2 through layer 20.

**Where it is larger** (layers 21 and 22, and the logits of the one-token prompt, 4.8e-05 against transformers' 1.7e-06): one channel of position 0. Channel 62 holds about 1667 up to layer 20 and about 42 after layer 21, a cancellation that turns a relative error of 1.6e-06 into 1.4e-04. FORGE's absolute error there is 2.7e-03 on the one-token prompt against 2.4e-04 for transformers; on the English prompt, the same position and channel, it is 1.4e-04 against 5.1e-04. So the rounding can fall either way. ADR 0009's single ascending accumulator per matmul output rounds differently from a BLAS; that it is the cause of the larger draw was not tested.

## 4. Criterion

Qwen has a few channels far larger than the rest (up to 15 above 20 times the median at one position; ratios up to 1200). A bound scaled by the largest value of a whole tensor lets large relative errors hide in everything else. So:

- **Per position**, not per tensor: each row of hidden states and each row of logits is checked against its own largest value, with the ADR 0003 criterion `|d| <= atol_scale * max|ref| + rtol * |ref|`.
- **Hidden states twice**: the whole vector (which covers the huge channels) and the vector without its 16 largest |ref| channels (whose scale is then set by ordinary ones).
- **Argmax** of every position's logits must equal the reference's. This is strict for the documented prompts, whose smallest top-two gap is 7.7 times FORGE's largest logit error. Another prompt can have a gap below that error (the review's set has one of 1.8e-4), where a difference would not be a bug; the failure message therefore gives the gap.
- **Embedding output** is compared under the `embed` row; it was bit-identical.

New rows (ADR 0003 §2 amendment), rtol 1e-5:

| row | atol_scale | largest atol_scale needed (FORGE) | margin | tf32 would need |
|---|---|---|---|---|
| model_hidden | 5e-4 | 1.26e-4 whole, 1.74e-4 trimmed | 2.9x | 0.77e-4 whole, 1.49e-4 trimmed |
| model_logits | 2e-4 | 4.32e-5 | 4.6x | 4.70e-5 |

"Needed" is the worst `(|d| - rtol*|ref|) / max|ref|` over every element of every position. The margin is for platforms not measured here (x86-64 kernels and libraries round differently) and for prompts outside the set.

On the nine prompts above, FORGE needs 1.20e-4 trimmed. The 1.74e-4 in the table comes from the review of this change, which used ten other prompts (2012 positions): it is a prompt of six ids that no token uses. The review found the most likely token equal at every one of its positions too. On 256 random ids it measured 4.99e-4 for transformers in float32, which is at the limit of the row; FORGE needed 0.65e-4 there. So the row is not wide, and text that no tokenizer produces is where it is tightest.

**What the rows can and cannot see**, by breaking the loader on the real model (atol_scale needed, to be compared with the rows above):

| change | hidden | trimmed | logits | argmax differs |
|---|---|---|---|---|
| none | 1.3e-4 | 1.2e-4 | 4.3e-5 | 0 |
| v bias of layer 12 dropped | 0.47 | 0.87 | 0.23 | 54 |
| k bias of layer 23 dropped | 17 | 27 | 0.54 | 56 |
| second norm gain of layer 23 replaced by ones | 10 | 15 | 1.25 | 593 |
| eps 1e-5 instead of 1e-6 | 0.24 | 0.63 | 0.11 | 9 |
| rope_theta x 0.9 | 0.73 | 1.7 | 0.086 | 22 |
| rope_theta x 0.999 | 1.1e-2 | 1.4e-2 | 2.0e-3 | 0 |

All fail. The trimmed view needs up to 2.6 times more than the whole one, which is what it is there for. Differences at the level of float32 rounding, such as RoPE tables computed in float32 (ADR 0005), are below these rows by construction; the decoder's bitwise tests are what pin them (ADR 0003 §2).

## 5. Tests

CI needs no download: `tests/data/tiny_model/` holds two models written by `tools/make_tiny_model.py` (tied BF16 with grouped queries and vocab 2000, so the F-18 tokenizer fixture's ids fit; untied F32, ungrouped, so q, k and v have one shape, with another norm epsilon and RoPE base) with F64 references for three prompts each and a 16-token greedy continuation. They are checked under the `decoder_e2e` row (random weights, its regime), with FORGE needing 2.0e-7 of its 2e-5.

Their matrices are too small to be cut into several conversion tasks, so one test generates a model with 50,003 rows and compares every element.

The real model is opt-in: `FORGE_MODEL_DIR` and `FORGE_REFERENCE_DIR`. With both unset, or with a model that loads and no reference, the test is skipped visibly; a variable that is set but wrong fails. The reference is 4.3 GB, so it is made locally:

```sh
python -I tools/reference_qwen2.py prompts   "$FORGE_MODEL_DIR" prompts.json
python -I tools/reference_qwen2.py reference "$FORGE_MODEL_DIR" prompts.json "$FORGE_REFERENCE_DIR"
FORGE_MODEL_DIR=... FORGE_REFERENCE_DIR=... build/forge_loader_tests
```

The per-layer table comes from `forge_model_dump` (lab) and `reference_qwen2.py transformers`, then `tools/compare_reference.py`:

```sh
build/forge_model_dump "$FORGE_MODEL_DIR" prompts.json out/forge
python -I tools/reference_qwen2.py transformers "$FORGE_MODEL_DIR" prompts.json out/tf32  --mode f32
python -I tools/reference_qwen2.py transformers "$FORGE_MODEL_DIR" prompts.json out/tf64  --mode f64
python -I tools/reference_qwen2.py transformers "$FORGE_MODEL_DIR" prompts.json out/tf64p --mode f64-patched
python -I tools/compare_reference.py "$FORGE_REFERENCE_DIR" out/tf64p out/tf64 out/tf32 out/forge --channels
```

## 6. Not covered

- x86-64 on the real model. CI runs the tiny models there only.
- Prompts longer than 2048 tokens.
- Sharded checkpoints (added by F-29).
