# Weight types compared: F32, BF16, INT8, INT4 (F-32)

What each weight type (ADR 0018) costs in quality and saves in memory and time, on
Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, on the CPU and the Apple GPU.

In short: BF16 halves the memory and changes nothing, so it is the default. INT8
takes a quarter of the memory of F32, writes about three times as many tokens per
second and changes the output a little. INT4 takes a fifth, writes
8 to 30 % faster than INT8, and is clearly worse.

## Summary

Weights and peak memory while writing 256 tokens (with GPU buffers on the GPU),
tokens per second in the same run, and the first token of a 901-token prompt.
Perplexity, KL divergence and agreement are over 65,536 positions of WikiText-2,
against F32 on the same backend.

### Qwen2.5-0.5B-Instruct

| weights | on | weights, MiB | peak, MiB | load, s | tokens/s | first token at 901, s | perplexity | KL | same top token |
|---|---|---|---|---|---|---|---|---|---|
| F32 | CPU | 1,884 | 1,954 | 0.50 | 42.5 | 0.73 | reference |  |  |
| F32 | GPU | 1,884 | 2,162 | 0.51 | 44.9 | 0.43 | reference |  |  |
| BF16 | CPU | 942 | 1,010 | 0.33 | 67.6 | 0.68 | 16.2437 | 0.000000 | 100.00 % |
| BF16 | GPU | 942 | 1,220 | 0.33 | 68.0 | 0.43 | 16.2437 | 0.000000 | 100.00 % |
| INT8 | CPU | 500 | 575 | 0.25 | 137.4 | 0.85 | 16.2675 | 0.002570 | 97.05 % |
| INT8 | GPU | 500 | 788 | 0.25 | 135.7 | 0.46 | 16.2332 | 0.000948 | 98.38 % |
| INT4 | CPU | 381 | 453 | 0.25 | 154.9 | 0.85 | 17.3064 | 0.075179 | 85.54 % |
| INT4 | GPU | 381 | 668 | 0.24 | 159.8 | 0.47 | 17.2640 | 0.073849 | 85.71 % |

### Qwen2.5-1.5B-Instruct

| weights | on | weights, MiB | peak, MiB | load, s | tokens/s | first token at 901, s | perplexity | KL | same top token |
|---|---|---|---|---|---|---|---|---|---|
| F32 | CPU | 5,888 | 5,982 | 1.39 | 14.3 | 2.09 | reference |  |  |
| F32 | GPU | 5,888 | 6,269 | 1.41 | 16.1 | 1.65 | reference |  |  |
| BF16 | CPU | 2,944 | 3,033 | 0.97 | 23.4 | 1.93 | 10.8417 | 0.000000 | 100.00 % |
| BF16 | GPU | 2,944 | 3,323 | 0.97 | 27.6 | 1.50 | 10.8417 | 0.000000 | 100.00 % |
| INT8 | CPU | 1,564 | 1,676 | 0.52 | 52.8 | 2.37 | 10.8789 | 0.002122 | 97.34 % |
| INT8 | GPU | 1,564 | 1,963 | 0.54 | 51.4 | 1.59 | 10.8562 | 0.000591 | 98.61 % |
| INT4 | CPU | 1,128 | 1,235 | 0.51 | 62.6 | 2.38 | 11.3599 | 0.051840 | 88.31 % |
| INT4 | GPU | 1,128 | 1,527 | 0.51 | 65.3 | 1.60 | 11.3404 | 0.050327 | 88.53 % |

## Default

`auto` stays: a model stored as BF16 is held as BF16. It has the bits of F32 on
the CPU and on the GPU at every position measured, in half the memory, and writes
tokens 1.4 to 1.7 times as fast.

`int8` and `int4` are opt-in, because they change the output:

- **`int8`** is a good choice for most uses. Perplexity rises by at most 0.4 %, and
  the top token is the same at 97 to 99 % of the WikiText positions. Long greedy
  answers still take another course at some point.
- **`int4`** is for models that do not fit otherwise. Perplexity rises by 6 to 7 %
  on the 0.5B model and by 5 % on the 1.5B model, and one top token in seven to nine
  differs. It saves another 24 to 28 % of the weight memory over INT8.

## Where a smaller type is not faster

- **Prompts on the CPU with INT8 and INT4.** From 226 tokens on, the first token
  comes 12 to 16 % later than with F32. Prompts of 10 tokens are faster.
- **Prompts on the GPU.** From 901 tokens on, INT8 and INT4 are 8 to 12 % slower
  than F32 on the 0.5B model and 1 to 4 % faster on the 1.5B model: the arithmetic
  is the limit there, not the memory, and unpacking costs time. BF16 is as fast as
  F32 on the 0.5B model and 8 to 9 % faster on the 1.5B model. With 10 and 226
  tokens every smaller type is faster than F32.
- **INT4 against INT8.** 8 to 30 % more tokens per second, not twice as many: the
  most sensitive matrices stay INT8, and the KV cache costs the same for every
  type.
- **Long sequences.** The gain shrinks as the cache grows: at 3,151 tokens the 0.5B
  model writes 2.3 to 2.4 times as many tokens per second with INT8 as with F32, at 10
  tokens 3.1 to 3.4 times.

## Kernels changed because of these measurements

- BF16 read prompts slower than F32 on the GPU: 0.77 s against 0.43 s for the first
  of 901 tokens (0.5B). An inner loop without edge checks brought it to 0.43 s.
- INT8 and INT4 on the CPU now use SME2 at any thread count, not only with one to
  three threads: 0.85 s instead of 0.96 s for the same prompt.

The outputs did not change.

## No quantized file format

Loading converts from the published BF16 file. It takes 0.25 s for the 0.5B model
and 0.5 s for the 1.5B model as INT8 or INT4, less than F32 (0.50 s and 1.4 s),
because less memory is written. The files were in the system's cache. A saved
quantized file could save only part of that, so there is none.

## Setup

| Field | Value |
|---|---|
| Program | Release; INT8 and INT4 on the GPU: commit 4c6dfc8, everything else: commit 982b395, which has the same code for it |
| Models | Qwen2.5-0.5B-Instruct; Qwen2.5-1.5B-Instruct, revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 |
| Machine | Apple M4, 4 performance and 6 efficiency cores, 10 GPU cores, 24 GiB |
| System, compiler | macOS 27.3, Apple clang 21.0.0 |
| Threads, chunk | default |

**Speed** was measured at night with a normal desktop session open and nothing
building or testing. Every block started with a load average below 2.6. Values are
medians of three runs; the largest spread between three runs was 18 % of the
median. The prompt is one sentence repeated, 32 new tokens, greedy, repetition
penalty 1.1.

INT8 and INT4 on the GPU were first measured with a faster loop without edge
checks. It computed wrong INT8 products on the virtual GPU of the CI runner and
right ones on this M4; the cause was not found, so it was removed and these rows
were measured again. The raw output has both; the tables use the second.

    python3 -I tools/compare_generation.py bench --model $MODEL \
        --forge $BUILD/forge --backend metal --weights int8 --repeats 1,25,100,350

**Quality** was measured with FORGE's own decoders, not on a quiet machine:

    $BUILD/forge_quality --model $MODEL --weights int8 --backend metal \
        --f64 $FORGE_REFERENCE_DIR --text wiki.test.raw --windows 64 \
        --prompts docs/benchmarks/2026-12-26-quantization-prompts.txt --tokens 200

- *Text*: the first 64 windows of 1,024 tokens of the raw WikiText-2 test set, each
  from an empty cache. License: Creative Commons Attribution-ShareAlike. Source:
  `wikitext-2-raw-v1.zip` in the Hugging Face dataset `ggml-org/ci`, sha256
  `ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11`; the file
  `wiki.test.raw` has
  `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`. It is not in
  this repository.
- *Reference positions*: the 3,317 positions the CPU and the GPU are checked at,
  against F64 logits for the 0.5B model (ADR 0014) and against F32 for the 1.5B
  model, which has no F64 reference.
- *Greedy*: 16 chat prompts, 200 new tokens, against F32 on the same backend.

## Speed

First token in seconds, then tokens per second after it.

### 0.5B

| prompt tokens | on | first token, F32 | first token, BF16 | first token, INT8 | first token, INT4 | tokens/s, F32 | tokens/s, BF16 | tokens/s, INT8 | tokens/s, INT4 |
|---|---|---|---|---|---|---|---|---|---|
| 10 | CPU | 0.031 | 0.024 | 0.018 | 0.018 | 43.2 | 69.5 | 144.8 | 164.2 |
| 10 | GPU | 0.075 | 0.052 | 0.045 | 0.046 | 45.6 | 69.6 | 140.4 | 170.1 |
| 226 | CPU | 0.171 | 0.156 | 0.196 | 0.196 | 42.1 | 66.9 | 134.3 | 151.1 |
| 226 | GPU | 0.140 | 0.124 | 0.121 | 0.128 | 44.6 | 67.5 | 134.8 | 157.8 |
| 901 | CPU | 0.728 | 0.675 | 0.847 | 0.848 | 40.5 | 62.3 | 118.0 | 131.6 |
| 901 | GPU | 0.427 | 0.426 | 0.463 | 0.467 | 41.5 | 63.2 | 117.2 | 134.9 |
| 3,151 | CPU | 3.570 | 3.402 | 4.022 | 4.024 | 35.3 | 50.9 | 83.3 | 89.7 |
| 3,151 | GPU | 1.822 | 1.864 | 2.017 | 2.043 | 37.7 | 52.7 | 85.5 | 94.6 |

### 1.5B

| prompt tokens | on | first token, F32 | first token, BF16 | first token, INT8 | first token, INT4 | tokens/s, F32 | tokens/s, BF16 | tokens/s, INT8 | tokens/s, INT4 |
|---|---|---|---|---|---|---|---|---|---|
| 10 | CPU | 0.095 | 0.063 | 0.047 | 0.045 | 14.4 | 23.6 | 54.2 | 65.5 |
| 10 | GPU | 0.172 | 0.113 | 0.090 | 0.087 | 16.2 | 28.0 | 52.9 | 68.8 |
| 226 | CPU | 0.521 | 0.477 | 0.582 | 0.584 | 14.2 | 23.3 | 52.1 | 62.0 |
| 226 | GPU | 0.614 | 0.385 | 0.396 | 0.402 | 16.0 | 27.4 | 50.9 | 65.1 |
| 901 | CPU | 2.094 | 1.928 | 2.373 | 2.375 | 14.0 | 22.4 | 48.0 | 56.4 |
| 901 | GPU | 1.653 | 1.498 | 1.590 | 1.605 | 15.4 | 25.8 | 45.8 | 56.8 |
| 3,151 | CPU | 8.350 | 8.247 | 9.552 | 9.564 | 13.0 | 20.1 | 38.5 | 43.6 |
| 3,151 | GPU | 7.466 | 6.899 | 7.295 | 7.416 | 14.0 | 22.1 | 34.8 | 41.1 |

## Quality at the reference positions, and greedy output

| model | weights | on | KL mean | KL median | same top token | logit rms | greedy the same for 200 tokens | median first difference | earliest |
|---|---|---|---|---|---|---|---|---|---|
| 0.5B | BF16 | CPU | 0.000000 | 0.000000 | 100.00 % | 0.00002 | 16 of 16 | — | — |
| 0.5B | BF16 | GPU | 0.000000 | 0.000000 | 100.00 % | 0.00002 | 16 of 16 | — | — |
| 0.5B | INT8 | CPU | 0.006015 | 0.000371 | 99.16 % | 0.20923 | 1 of 16 | 36 | 0 |
| 0.5B | INT8 | GPU | 0.002540 | 0.000139 | 99.31 % | 0.13397 | 3 of 16 | 41 | 23 |
| 0.5B | INT4 | CPU | 0.467907 | 0.028343 | 85.08 % | 1.31692 | 0 of 16 | 12 | 0 |
| 0.5B | INT4 | GPU | 0.466608 | 0.029254 | 85.26 % | 1.31124 | 0 of 16 | 12 | 0 |
| 1.5B | BF16 | CPU | 0.000000 | 0.000000 | 100.00 % | 0.00000 | 16 of 16 | — | — |
| 1.5B | BF16 | GPU | 0.000000 | 0.000000 | 100.00 % | 0.00000 | 16 of 16 | — | — |
| 1.5B | INT8 | CPU | 0.001329 | 0.000013 | 99.73 % | 0.19975 | 0 of 16 | 50 | 18 |
| 1.5B | INT8 | GPU | 0.000515 | 0.000005 | 99.94 % | 0.12144 | 2 of 16 | 138 | 23 |
| 1.5B | INT4 | CPU | 0.159245 | 0.001177 | 93.70 % | 1.32715 | 0 of 16 | 9 | 1 |
| 1.5B | INT4 | GPU | 0.155851 | 0.001108 | 93.94 % | 1.32070 | 0 of 16 | 9 | 1 |

3,072 of these positions are the first 1,024 and 2,048 tokens of the Apache
License, which the models know nearly by heart (perplexity 1.18 on the 1.5B model).
INT4 loses the thread at some of them, which is why its mean divergence is far
above its median and above the one on WikiText: exact recall suffers more than
ordinary text.

INT4 loses the same on the CPU, where the input of every product is quantized too,
as on the GPU, where it is not: the loss comes from the weights. For INT8 the
CPU's input quantization is the larger part, and still small.

**Quantized output is not the output of `transformers`.** Greedy text leaves
that of F32 after 36 to 138 tokens with INT8 and after 9 to 12 with INT4 (medians). BF16 and F32 do match: 52 runs
per model against transformers 5.27.1 in float32, on the CPU and on the GPU, with
the same ids (up to 64 new tokens, prompts up to 847 tokens, two repetition
penalties).

## Sample answers

Greedy, repetition penalty 1.1, on the GPU, cut at 160 tokens; all 36 answers in
full are in [2026-12-26-quantization-samples.txt](2026-12-26-quantization-samples.txt).
BF16 is what F32 says, mistakes included.

| Prompt | model | BF16 | INT8 | INT4 |
|---|---|---|---|---|
| Translate to French: "The library closes at six, but the garden stays open." | 0.5B | "Le bibliothèque ferme à six heures, mais le jardin reste ouvert." (wrong article) | the same sentence | "Le musée ferme à cinq heures, …": a museum, at five |
| | 1.5B | "La bibliothèque se ferme à six heures, mais le jardin reste ouvert." | the same | the same |
| What is 17 times 23? Show the steps. | 0.5B | 102, wrong | 102, wrong | 391, right, without steps |
| | 1.5B | 391, right | 391, right | 391, right |
| A train leaves at 14:35 and arrives at 17:10. How long is the journey? | 0.5B | cut off before a result | 14:35 is "905" minutes, wrong (875) | 14:35 is 875 minutes, right so far, cut off |
| | 1.5B | 875 minutes, right so far, cut off | "2 hours and 10 minutes", wrong (2:35) | a wrong first step, cut off |
| Name three rivers in Europe and the countries they flow through. | 0.5B | Danube, Rhine and, wrongly, the Bosphorus | the same three | Danube, Rhine and an invented "Bosnian River" |
| | 1.5B | Danube, Volga, Rhine; some countries wrong | word for word the same | the same rivers; Italy wrongly on the Rhine |

Six prompts are examples, not a measurement: the small model is wrong often with
every weight type, and once INT4 is right where F32 is not.

## Why not FP16

It is as large as BF16, and the models are stored as BF16: converting them changes
123,027 of the 0.5B model's 494,032,768 weights (716 become zero) and 251,985 of
the 1.5B model's 1,543,714,304. BF16 changes none.

## Not measured

- Models above 1.5B, and models that are not stored as BF16.
- Other quantization schemes: groups smaller than 32, zero points, calibrated or
  searched scales (ADR 0018 has what was tried).
- Energy use, other machines, and quality on tasks rather than on text.

## Raw output

### Speed, 0.5B, before the kernels were changed

```
Apple M4
25769803776
ProductName:		macOS
ProductVersion:		27.3
BuildVersion:		26C62
Sat 26 Dec 2026 03:49:33 +08
## f32 cpu (load { 2.57 6.08 7.00 })
| 1 | 10 | 1 | 2.6 | 0.499 | 0.031 | 42.993 | 0.752 | 1944 |
| 1 | 10 | 2 | 2.6 | 0.505 | 0.031 | 41.015 | 0.787 | 1944 |
| 1 | 10 | 3 | 3.0 | 0.508 | 0.032 | 42.985 | 0.753 | 1944 |
## f32 metal (load { 2.57 5.82 6.88 })
| 1 | 10 | 1 | 2.6 | 0.504 | 0.072 | 45.669 | 0.751 | 1945 |
| 1 | 10 | 2 | 2.6 | 0.490 | 0.077 | 45.399 | 0.760 | 1945 |
| 1 | 10 | 3 | 2.6 | 0.522 | 0.075 | 45.631 | 0.755 | 1946 |
## bf16 cpu (load { 2.35 5.52 6.74 })
| 1 | 10 | 1 | 2.4 | 0.324 | 0.024 | 69.602 | 0.469 | 1000 |
| 1 | 10 | 2 | 2.4 | 0.331 | 0.024 | 69.498 | 0.470 | 1000 |
| 1 | 10 | 3 | 2.4 | 0.329 | 0.023 | 69.409 | 0.470 | 1000 |
## bf16 metal (load { 2.35 5.52 6.74 })
| 1 | 10 | 1 | 2.4 | 0.331 | 0.088 | 69.345 | 0.535 | 1003 |
| 1 | 10 | 2 | 2.4 | 0.337 | 0.083 | 69.365 | 0.530 | 1003 |
| 1 | 10 | 3 | 2.2 | 0.335 | 0.088 | 69.612 | 0.533 | 1003 |
## int8 cpu (load { 2.25 5.44 6.71 })
| 1 | 10 | 1 | 2.2 | 0.251 | 0.020 | 144.357 | 0.235 | 565 |
| 1 | 10 | 2 | 2.2 | 0.252 | 0.020 | 144.286 | 0.235 | 565 |
| 1 | 10 | 3 | 2.2 | 0.253 | 0.020 | 129.629 | 0.259 | 565 |
## int8 metal (load { 2.25 5.44 6.71 })
| 1 | 10 | 1 | 2.2 | 0.254 | 0.048 | 142.658 | 0.265 | 572 |
| 1 | 10 | 2 | 2.2 | 0.252 | 0.052 | 142.935 | 0.269 | 571 |
| 1 | 10 | 3 | 2.2 | 0.253 | 0.053 | 141.561 | 0.272 | 571 |
## int4 cpu (load { 2.25 5.44 6.71 })
| 1 | 10 | 1 | 2.2 | 0.245 | 0.020 | 164.631 | 0.208 | 443 |
| 1 | 10 | 2 | 2.2 | 0.245 | 0.020 | 165.202 | 0.208 | 443 |
| 1 | 10 | 3 | 2.3 | 0.246 | 0.020 | 145.894 | 0.233 | 443 |
## int4 metal (load { 2.31 5.40 6.68 })
| 1 | 10 | 1 | 2.3 | 0.248 | 0.040 | 168.707 | 0.224 | 451 |
| 1 | 10 | 2 | 2.3 | 0.246 | 0.042 | 168.882 | 0.225 | 452 |
| 1 | 10 | 3 | 2.3 | 0.246 | 0.043 | 168.688 | 0.227 | 451 |
## f32 cpu (load { 2.31 5.40 6.68 })
| 25 | 226 | 1 | 2.3 | 0.505 | 0.171 | 42.201 | 0.906 | 1961 |
| 25 | 226 | 2 | 2.3 | 0.504 | 0.171 | 42.144 | 0.906 | 1961 |
| 25 | 226 | 3 | 2.7 | 0.505 | 0.171 | 42.064 | 0.908 | 1961 |
## f32 metal (load { 2.43 5.28 6.62 })
| 25 | 226 | 1 | 2.4 | 0.501 | 0.140 | 44.744 | 0.833 | 1945 |
| 25 | 226 | 2 | 2.4 | 0.499 | 0.139 | 44.872 | 0.830 | 1946 |
| 25 | 226 | 3 | 2.4 | 0.510 | 0.139 | 44.690 | 0.833 | 1946 |
## bf16 cpu (load { 2.59 5.19 6.56 })
| 25 | 226 | 1 | 2.6 | 0.327 | 0.156 | 66.584 | 0.621 | 1016 |
| 25 | 226 | 2 | 2.6 | 0.327 | 0.156 | 66.867 | 0.620 | 1016 |
| 25 | 226 | 3 | 2.6 | 0.329 | 0.156 | 66.832 | 0.620 | 1016 |
## bf16 metal (load { 2.59 5.19 6.56 })
| 25 | 226 | 1 | 2.6 | 0.337 | 0.210 | 67.909 | 0.667 | 1003 |
| 25 | 226 | 2 | 2.6 | 0.332 | 0.212 | 67.137 | 0.674 | 1003 |
| 25 | 226 | 3 | 2.5 | 0.340 | 0.214 | 67.687 | 0.672 | 1003 |
## int8 cpu (load { 2.54 5.13 6.53 })
| 25 | 226 | 1 | 2.5 | 0.252 | 0.221 | 114.312 | 0.492 | 582 |
| 25 | 226 | 2 | 2.5 | 0.252 | 0.220 | 110.816 | 0.500 | 582 |
| 25 | 226 | 3 | 2.5 | 0.253 | 0.220 | 112.195 | 0.496 | 582 |
## int8 metal (load { 2.54 5.13 6.53 })
| 25 | 226 | 1 | 2.5 | 0.252 | 0.123 | 134.180 | 0.354 | 571 |
| 25 | 226 | 2 | 2.3 | 0.252 | 0.122 | 134.309 | 0.353 | 571 |
| 25 | 226 | 3 | 2.3 | 0.254 | 0.131 | 134.616 | 0.361 | 572 |
## int4 cpu (load { 2.34 5.05 6.49 })
| 25 | 226 | 1 | 2.3 | 0.246 | 0.220 | 136.144 | 0.448 | 460 |
| 25 | 226 | 2 | 2.3 | 0.246 | 0.219 | 135.963 | 0.447 | 460 |
| 25 | 226 | 3 | 2.3 | 0.247 | 0.219 | 137.234 | 0.444 | 460 |
## int4 metal (load { 2.34 5.05 6.49 })
| 25 | 226 | 1 | 2.3 | 0.247 | 0.126 | 157.112 | 0.323 | 452 |
| 25 | 226 | 2 | 2.3 | 0.245 | 0.128 | 157.394 | 0.325 | 451 |
| 25 | 226 | 3 | 2.3 | 0.246 | 0.123 | 157.307 | 0.320 | 452 |
## f32 cpu (load { 2.36 4.93 6.43 })
| 100 | 901 | 1 | 2.4 | 0.500 | 0.730 | 40.324 | 1.498 | 1974 |
| 100 | 901 | 2 | 2.4 | 0.501 | 0.728 | 40.268 | 1.498 | 1974 |
| 100 | 901 | 3 | 2.4 | 0.502 | 0.726 | 40.374 | 1.494 | 1974 |
## f32 metal (load { 2.40 4.81 6.36 })
| 100 | 901 | 1 | 2.4 | 0.499 | 0.433 | 42.835 | 1.156 | 1946 |
| 100 | 901 | 2 | 2.4 | 0.505 | 0.432 | 42.733 | 1.157 | 1945 |
| 100 | 901 | 3 | 2.4 | 0.509 | 0.427 | 42.832 | 1.151 | 1945 |
## bf16 cpu (load { 2.56 4.74 6.31 })
| 100 | 901 | 1 | 2.6 | 0.323 | 0.675 | 62.438 | 1.172 | 1030 |
| 100 | 901 | 2 | 2.6 | 0.335 | 0.676 | 62.275 | 1.174 | 1030 |
| 100 | 901 | 3 | 2.6 | 0.330 | 0.677 | 62.481 | 1.173 | 1030 |
## bf16 metal (load { 2.48 4.31 6.01 })
| 100 | 901 | 1 | 2.5 | 0.322 | 0.769 | 63.364 | 1.259 | 1003 |
| 100 | 901 | 2 | 2.5 | 0.329 | 0.769 | 63.212 | 1.260 | 1003 |
| 100 | 901 | 3 | 2.5 | 0.331 | 0.765 | 63.304 | 1.255 | 1003 |
## int8 cpu (load { 2.28 4.24 5.98 })
| 100 | 901 | 1 | 2.3 | 0.250 | 0.957 | 91.369 | 1.296 | 596 |
| 100 | 901 | 2 | 2.3 | 0.251 | 0.958 | 92.556 | 1.292 | 596 |
| 100 | 901 | 3 | 2.3 | 0.251 | 0.959 | 96.218 | 1.281 | 596 |
## int8 metal (load { 2.40 4.18 5.93 })
| 100 | 901 | 1 | 2.4 | 0.245 | 0.458 | 118.807 | 0.719 | 572 |
| 100 | 901 | 2 | 2.4 | 0.250 | 0.461 | 118.538 | 0.723 | 571 |
| 100 | 901 | 3 | 2.4 | 0.252 | 0.464 | 118.493 | 0.726 | 572 |
## int4 cpu (load { 2.40 4.18 5.93 })
| 100 | 901 | 1 | 2.4 | 0.244 | 0.955 | 113.891 | 1.227 | 473 |
| 100 | 901 | 2 | 2.4 | 0.245 | 0.953 | 110.373 | 1.234 | 473 |
| 100 | 901 | 3 | 2.9 | 0.247 | 0.954 | 111.425 | 1.232 | 473 |
## int4 metal (load { 2.57 4.14 5.88 })
| 100 | 901 | 1 | 2.6 | 0.241 | 0.466 | 134.964 | 0.696 | 452 |
| 100 | 901 | 2 | 2.6 | 0.245 | 0.463 | 135.030 | 0.692 | 452 |
| 100 | 901 | 3 | 2.6 | 0.245 | 0.472 | 134.914 | 0.702 | 452 |
## f32 cpu (load { 2.37 3.98 5.77 })
| 350 | 3151 | 1 | 2.4 | 0.492 | 3.572 | 35.198 | 4.453 | 2028 |
| 350 | 3151 | 2 | 2.6 | 0.499 | 3.571 | 35.369 | 4.447 | 2028 |
| 350 | 3151 | 3 | 3.0 | 0.500 | 3.568 | 35.213 | 4.448 | 2028 |
## f32 metal (load { 2.45 3.82 5.62 })
| 350 | 3151 | 1 | 2.5 | 0.502 | 1.806 | 37.679 | 2.629 | 1945 |
| 350 | 3151 | 2 | 2.5 | 0.507 | 1.835 | 37.779 | 2.656 | 1945 |
| 350 | 3151 | 3 | 2.3 | 0.509 | 1.843 | 37.654 | 2.666 | 1945 |
## bf16 cpu (load { 2.23 3.73 5.57 })
| 350 | 3151 | 1 | 2.2 | 0.328 | 3.398 | 50.716 | 4.009 | 1083 |
| 350 | 3151 | 2 | 2.2 | 0.326 | 3.405 | 50.934 | 4.014 | 1083 |
| 350 | 3151 | 3 | 2.2 | 0.331 | 3.406 | 51.088 | 4.013 | 1083 |
## bf16 metal (load { 2.35 3.66 5.50 })
| 350 | 3151 | 1 | 2.3 | 0.329 | 3.077 | 52.727 | 3.665 | 1003 |
| 350 | 3151 | 2 | 2.2 | 0.328 | 3.054 | 52.658 | 3.643 | 1003 |
| 350 | 3151 | 3 | 2.1 | 0.335 | 3.078 | 52.620 | 3.667 | 1003 |
## int8 cpu (load { 1.90 3.50 5.41 })
| 350 | 3151 | 1 | 1.9 | 0.252 | 4.589 | 78.366 | 4.985 | 649 |
| 350 | 3151 | 2 | 2.4 | 0.253 | 4.601 | 77.829 | 4.999 | 649 |
| 350 | 3151 | 3 | 2.4 | 0.253 | 4.633 | 77.575 | 5.033 | 649 |
## int8 metal (load { 2.32 3.52 5.39 })
| 350 | 3151 | 1 | 2.3 | 0.255 | 2.011 | 85.688 | 2.373 | 572 |
| 350 | 3151 | 2 | 2.3 | 0.254 | 2.022 | 85.948 | 2.383 | 572 |
| 350 | 3151 | 3 | 2.1 | 0.253 | 2.023 | 85.871 | 2.384 | 572 |
## int4 cpu (load { 2.14 3.46 5.35 })
| 350 | 3151 | 1 | 2.1 | 0.246 | 4.597 | 86.480 | 4.955 | 527 |
| 350 | 3151 | 2 | 2.2 | 0.247 | 4.592 | 87.145 | 4.948 | 527 |
| 350 | 3151 | 3 | 2.7 | 0.246 | 4.591 | 86.954 | 4.947 | 527 |
## int4 metal (load { 2.56 3.47 5.30 })
| 350 | 3151 | 1 | 2.6 | 0.251 | 2.022 | 94.960 | 2.348 | 452 |
| 350 | 3151 | 2 | 2.4 | 0.246 | 2.043 | 94.920 | 2.369 | 452 |
| 350 | 3151 | 3 | 2.4 | 0.247 | 2.040 | 94.124 | 2.370 | 452 |
## 256 new tokens
# f32 cpu 2
stats: weight memory 1884 MiB
stats: load time 0.496 s
```

### Speed, 0.5B

```
Apple M4
25769803776
ProductName:		macOS
ProductVersion:		27.3
BuildVersion:		26C62
Sat 26 Dec 2026 04:01:06 +08
## f32 cpu (load { 2.40 3.03 4.60 })
| 1 | 10 | 1 | 2.4 | 0.501 | 0.031 | 43.224 | 0.749 | 1944 |
| 1 | 10 | 2 | 2.4 | 0.496 | 0.032 | 43.107 | 0.751 | 1944 |
| 1 | 10 | 3 | 2.4 | 0.499 | 0.031 | 43.318 | 0.747 | 1944 |
## f32 metal (load { 2.40 3.03 4.60 })
| 1 | 10 | 1 | 2.4 | 0.505 | 0.075 | 45.598 | 0.754 | 1944 |
| 1 | 10 | 2 | 2.2 | 0.508 | 0.074 | 45.663 | 0.753 | 1946 |
| 1 | 10 | 3 | 2.2 | 0.513 | 0.079 | 45.640 | 0.758 | 1946 |
## bf16 cpu (load { 2.21 2.98 4.58 })
| 1 | 10 | 1 | 2.2 | 0.331 | 0.024 | 69.754 | 0.468 | 1000 |
| 1 | 10 | 2 | 2.2 | 0.327 | 0.024 | 69.420 | 0.470 | 1000 |
| 1 | 10 | 3 | 2.2 | 0.325 | 0.024 | 69.493 | 0.470 | 1000 |
## bf16 metal (load { 2.19 2.96 4.56 })
| 1 | 10 | 1 | 2.2 | 0.332 | 0.055 | 69.635 | 0.501 | 1004 |
| 1 | 10 | 2 | 2.2 | 0.338 | 0.052 | 69.621 | 0.497 | 1004 |
| 1 | 10 | 3 | 2.2 | 0.337 | 0.052 | 69.661 | 0.497 | 1004 |
## int8 cpu (load { 2.19 2.96 4.56 })
| 1 | 10 | 1 | 2.2 | 0.252 | 0.018 | 144.820 | 0.232 | 565 |
| 1 | 10 | 2 | 2.2 | 0.251 | 0.018 | 144.831 | 0.232 | 565 |
| 1 | 10 | 3 | 2.2 | 0.252 | 0.018 | 143.306 | 0.234 | 565 |
## int8 metal (load { 2.19 2.96 4.56 })
| 1 | 10 | 1 | 2.2 | 0.252 | 0.044 | 143.076 | 0.261 | 573 |
| 1 | 10 | 2 | 2.3 | 0.252 | 0.046 | 142.819 | 0.264 | 573 |
| 1 | 10 | 3 | 2.3 | 0.252 | 0.044 | 143.076 | 0.260 | 572 |
## int4 cpu (load { 2.26 2.97 4.55 })
| 1 | 10 | 1 | 2.3 | 0.246 | 0.017 | 164.981 | 0.205 | 443 |
| 1 | 10 | 2 | 2.3 | 0.250 | 0.018 | 162.420 | 0.208 | 443 |
| 1 | 10 | 3 | 2.3 | 0.245 | 0.018 | 164.153 | 0.207 | 443 |
## int4 metal (load { 2.26 2.97 4.55 })
| 1 | 10 | 1 | 2.3 | 0.247 | 0.042 | 168.929 | 0.225 | 453 |
| 1 | 10 | 2 | 2.3 | 0.247 | 0.042 | 168.366 | 0.226 | 452 |
| 1 | 10 | 3 | 2.3 | 0.247 | 0.042 | 168.608 | 0.226 | 453 |
## f32 cpu (load { 2.26 2.97 4.55 })
| 25 | 226 | 1 | 2.3 | 0.500 | 0.171 | 42.108 | 0.907 | 1961 |
| 25 | 226 | 2 | 2.6 | 0.507 | 0.171 | 42.154 | 0.907 | 1961 |
| 25 | 226 | 3 | 2.6 | 0.504 | 0.171 | 41.938 | 0.910 | 1961 |
## f32 metal (load { 2.56 3.02 4.56 })
| 25 | 226 | 1 | 2.6 | 0.515 | 0.145 | 44.646 | 0.840 | 1946 |
| 25 | 226 | 2 | 2.4 | 0.510 | 0.140 | 44.649 | 0.834 | 1946 |
| 25 | 226 | 3 | 2.4 | 0.490 | 0.138 | 44.712 | 0.831 | 1946 |
## bf16 cpu (load { 2.43 2.98 4.54 })
| 25 | 226 | 1 | 2.4 | 0.332 | 0.157 | 67.007 | 0.620 | 1016 |
| 25 | 226 | 2 | 2.4 | 0.332 | 0.156 | 66.203 | 0.624 | 1016 |
| 25 | 226 | 3 | 3.0 | 0.322 | 0.156 | 66.930 | 0.620 | 1016 |
## bf16 metal (load { 2.47 2.96 4.49 })
| 25 | 226 | 1 | 2.5 | 0.326 | 0.125 | 67.515 | 0.584 | 1004 |
| 25 | 226 | 2 | 2.5 | 0.321 | 0.124 | 67.676 | 0.582 | 1004 |
| 25 | 226 | 3 | 2.5 | 0.339 | 0.123 | 67.218 | 0.584 | 1004 |
## int8 cpu (load { 2.47 2.96 4.49 })
| 25 | 226 | 1 | 2.5 | 0.251 | 0.195 | 133.315 | 0.428 | 582 |
| 25 | 226 | 2 | 2.5 | 0.252 | 0.196 | 134.253 | 0.427 | 582 |
| 25 | 226 | 3 | 3.2 | 0.251 | 0.196 | 135.822 | 0.424 | 582 |
## int8 metal (load { 2.47 2.94 4.44 })
| 25 | 226 | 1 | 2.5 | 0.244 | 0.117 | 133.724 | 0.348 | 573 |
| 25 | 226 | 2 | 2.5 | 0.249 | 0.117 | 135.141 | 0.347 | 573 |
| 25 | 226 | 3 | 2.5 | 0.250 | 0.119 | 135.192 | 0.348 | 573 |
## int4 cpu (load { 2.47 2.94 4.44 })
| 25 | 226 | 1 | 2.5 | 0.243 | 0.197 | 151.138 | 0.402 | 460 |
| 25 | 226 | 2 | 2.5 | 0.244 | 0.196 | 150.804 | 0.402 | 460 |
| 25 | 226 | 3 | 2.5 | 0.246 | 0.196 | 151.668 | 0.401 | 460 |
## int4 metal (load { 2.47 2.94 4.44 })
| 25 | 226 | 1 | 2.5 | 0.246 | 0.116 | 157.516 | 0.312 | 452 |
| 25 | 226 | 2 | 2.3 | 0.246 | 0.115 | 158.324 | 0.311 | 453 |
| 25 | 226 | 3 | 2.3 | 0.246 | 0.115 | 158.179 | 0.311 | 453 |
## f32 cpu (load { 2.35 2.91 4.42 })
| 100 | 901 | 1 | 2.3 | 0.506 | 0.728 | 40.267 | 1.498 | 1974 |
| 100 | 901 | 2 | 2.3 | 0.501 | 0.728 | 40.541 | 1.493 | 1974 |
| 100 | 901 | 3 | 2.7 | 0.509 | 0.728 | 40.509 | 1.494 | 1974 |
## f32 metal (load { 2.48 2.91 4.34 })
| 100 | 901 | 1 | 2.5 | 0.498 | 0.427 | 41.542 | 1.173 | 1946 |
| 100 | 901 | 2 | 2.5 | 0.484 | 0.421 | 40.529 | 1.186 | 1946 |
| 100 | 901 | 3 | 2.4 | 0.500 | 0.428 | 42.820 | 1.152 | 1946 |
## bf16 cpu (load { 2.36 2.88 4.32 })
| 100 | 901 | 1 | 2.4 | 0.324 | 0.674 | 62.375 | 1.171 | 1030 |
| 100 | 901 | 2 | 2.4 | 0.326 | 0.675 | 62.290 | 1.173 | 1030 |
| 100 | 901 | 3 | 2.8 | 0.328 | 0.680 | 62.325 | 1.177 | 1030 |
## bf16 metal (load { 2.46 2.88 4.30 })
| 100 | 901 | 1 | 2.5 | 0.329 | 0.434 | 63.304 | 0.924 | 1004 |
| 100 | 901 | 2 | 2.5 | 0.333 | 0.426 | 63.187 | 0.916 | 1004 |
| 100 | 901 | 3 | 2.5 | 0.329 | 0.425 | 63.160 | 0.915 | 1004 |
## int8 cpu (load { 2.42 2.87 4.28 })
| 100 | 901 | 1 | 2.4 | 0.251 | 0.847 | 118.076 | 1.109 | 596 |
| 100 | 901 | 2 | 2.4 | 0.251 | 0.847 | 117.776 | 1.110 | 596 |
| 100 | 901 | 3 | 2.4 | 0.250 | 0.847 | 118.017 | 1.110 | 596 |
## int8 metal (load { 2.51 2.87 4.26 })
| 100 | 901 | 1 | 2.5 | 0.247 | 0.402 | 118.542 | 0.663 | 572 |
| 100 | 901 | 2 | 2.5 | 0.250 | 0.409 | 118.620 | 0.670 | 573 |
| 100 | 901 | 3 | 2.5 | 0.251 | 0.411 | 118.451 | 0.672 | 573 |
## int4 cpu (load { 2.51 2.87 4.26 })
| 100 | 901 | 1 | 2.5 | 0.245 | 0.848 | 131.503 | 1.084 | 473 |
| 100 | 901 | 2 | 2.5 | 0.247 | 0.848 | 131.996 | 1.083 | 473 |
| 100 | 901 | 3 | 2.6 | 0.245 | 0.848 | 131.599 | 1.084 | 473 |
## int4 metal (load { 2.38 2.83 4.22 })
| 100 | 901 | 1 | 2.4 | 0.239 | 0.413 | 135.168 | 0.643 | 453 |
| 100 | 901 | 2 | 2.4 | 0.244 | 0.416 | 134.984 | 0.646 | 453 |
| 100 | 901 | 3 | 2.4 | 0.246 | 0.416 | 134.913 | 0.645 | 452 |
## f32 cpu (load { 2.43 2.83 4.21 })
| 350 | 3151 | 1 | 2.4 | 0.506 | 3.567 | 35.302 | 4.446 | 2028 |
| 350 | 3151 | 2 | 2.7 | 0.498 | 3.570 | 35.252 | 4.449 | 2027 |
| 350 | 3151 | 3 | 2.9 | 0.509 | 3.570 | 35.324 | 4.447 | 2028 |
## f32 metal (load { 2.38 2.81 4.14 })
| 350 | 3151 | 1 | 2.4 | 0.494 | 1.807 | 37.589 | 2.631 | 1946 |
| 350 | 3151 | 2 | 2.3 | 0.496 | 1.822 | 37.729 | 2.643 | 1946 |
| 350 | 3151 | 3 | 2.2 | 0.512 | 1.843 | 37.681 | 2.665 | 1946 |
## bf16 cpu (load { 2.24 2.76 4.11 })
| 350 | 3151 | 1 | 2.2 | 0.329 | 3.402 | 50.973 | 4.011 | 1083 |
| 350 | 3151 | 2 | 2.6 | 0.332 | 3.401 | 50.717 | 4.012 | 1083 |
| 350 | 3151 | 3 | 3.1 | 0.328 | 3.406 | 50.901 | 4.015 | 1083 |
## bf16 metal (load { 2.51 2.81 4.06 })
| 350 | 3151 | 1 | 2.5 | 0.318 | 1.857 | 52.848 | 2.444 | 1004 |
| 350 | 3151 | 2 | 2.4 | 0.332 | 1.864 | 52.726 | 2.452 | 1004 |
| 350 | 3151 | 3 | 2.4 | 0.332 | 1.867 | 52.668 | 2.456 | 1004 |
## int8 cpu (load { 2.20 2.73 4.02 })
| 350 | 3151 | 1 | 2.2 | 0.252 | 4.022 | 83.368 | 4.393 | 649 |
| 350 | 3151 | 2 | 2.2 | 0.252 | 4.021 | 83.262 | 4.394 | 649 |
| 350 | 3151 | 3 | 2.1 | 0.251 | 4.022 | 83.026 | 4.396 | 649 |
## int8 metal (load { 2.09 2.69 3.99 })
| 350 | 3151 | 1 | 2.1 | 0.252 | 1.813 | 86.036 | 2.174 | 573 |
| 350 | 3151 | 2 | 2.1 | 0.253 | 1.814 | 86.158 | 2.174 | 573 |
| 350 | 3151 | 3 | 2.1 | 0.253 | 1.813 | 85.788 | 2.175 | 573 |
## int4 cpu (load { 2.07 2.67 3.97 })
| 350 | 3151 | 1 | 2.1 | 0.245 | 4.024 | 89.452 | 4.371 | 527 |
| 350 | 3151 | 2 | 2.6 | 0.246 | 4.025 | 89.847 | 4.370 | 527 |
| 350 | 3151 | 3 | 2.7 | 0.247 | 4.024 | 89.714 | 4.370 | 527 |
## int4 metal (load { 2.28 2.69 3.94 })
| 350 | 3151 | 1 | 2.3 | 0.243 | 1.841 | 94.628 | 2.169 | 453 |
| 350 | 3151 | 2 | 2.3 | 0.247 | 1.836 | 94.782 | 2.163 | 453 |
| 350 | 3151 | 3 | 2.2 | 0.246 | 1.848 | 94.658 | 2.175 | 453 |
## 256 new tokens
# f32 cpu 1
stats: weight memory 1884 MiB
stats: load time 0.490 s
stats: new tokens 256
stats: time to first token 0.056 s
stats: tokens/s after the first 42.544
stats: peak memory 1954 MiB
# f32 metal 3
stats: weight memory 1884 MiB
stats: load time 0.507 s
stats: new tokens 256
stats: time to first token 0.080 s
stats: tokens/s after the first 45.019
stats: peak memory 1946 MiB
stats: peak memory with GPU buffers 2162 MiB
# bf16 cpu 1
stats: weight memory 942 MiB
stats: load time 0.323 s
stats: new tokens 256
stats: time to first token 0.048 s
stats: tokens/s after the first 62.699
stats: peak memory 1010 MiB
# bf16 metal 5
stats: weight memory 942 MiB
stats: load time 0.324 s
stats: new tokens 256
stats: time to first token 0.065 s
stats: tokens/s after the first 68.052
stats: peak memory 1004 MiB
stats: peak memory with GPU buffers 1220 MiB
# int8 cpu 1
stats: weight memory 500 MiB
stats: load time 0.250 s
stats: new tokens 256
stats: time to first token 0.050 s
stats: tokens/s after the first 137.352
stats: peak memory 575 MiB
# int8 metal 3
stats: weight memory 500 MiB
stats: load time 0.255 s
stats: new tokens 256
stats: time to first token 0.055 s
stats: tokens/s after the first 136.736
stats: peak memory 573 MiB
stats: peak memory with GPU buffers 788 MiB
# int4 cpu 1
stats: weight memory 381 MiB
stats: load time 0.244 s
stats: new tokens 256
stats: time to first token 0.050 s
stats: tokens/s after the first 154.043
stats: peak memory 453 MiB
# int4 metal 2
stats: weight memory 381 MiB
stats: load time 0.236 s
stats: new tokens 256
stats: time to first token 0.055 s
stats: tokens/s after the first 160.239
stats: peak memory 452 MiB
stats: peak memory with GPU buffers 668 MiB
# f32 cpu 1
stats: weight memory 1884 MiB
stats: load time 0.501 s
stats: new tokens 256
stats: time to first token 0.056 s
stats: tokens/s after the first 42.511
stats: peak memory 1954 MiB
# f32 metal 1
stats: weight memory 1884 MiB
stats: load time 0.514 s
stats: new tokens 256
stats: time to first token 0.078 s
stats: tokens/s after the first 44.829
stats: peak memory 1946 MiB
stats: peak memory with GPU buffers 2162 MiB
# bf16 cpu 2
stats: weight memory 942 MiB
stats: load time 0.330 s
stats: new tokens 256
stats: time to first token 0.048 s
stats: tokens/s after the first 67.639
stats: peak memory 1010 MiB
# bf16 metal 1
stats: weight memory 942 MiB
stats: load time 0.326 s
stats: new tokens 256
stats: time to first token 0.067 s
stats: tokens/s after the first 68.011
stats: peak memory 1004 MiB
stats: peak memory with GPU buffers 1220 MiB
# int8 cpu 1
stats: weight memory 500 MiB
stats: load time 0.253 s
stats: new tokens 256
stats: time to first token 0.050 s
stats: tokens/s after the first 138.234
stats: peak memory 575 MiB
# int8 metal 2
stats: weight memory 500 MiB
stats: load time 0.246 s
stats: new tokens 256
stats: time to first token 0.056 s
stats: tokens/s after the first 136.299
stats: peak memory 573 MiB
stats: peak memory with GPU buffers 788 MiB
# int4 cpu 1
stats: weight memory 381 MiB
stats: load time 0.247 s
stats: new tokens 256
stats: time to first token 0.050 s
stats: tokens/s after the first 154.855
stats: peak memory 453 MiB
# int4 metal 1
stats: weight memory 381 MiB
stats: load time 0.247 s
stats: new tokens 256
stats: time to first token 0.051 s
stats: tokens/s after the first 160.362
stats: peak memory 453 MiB
stats: peak memory with GPU buffers 668 MiB
# f32 cpu 1
stats: weight memory 1884 MiB
stats: load time 0.504 s
stats: new tokens 256
stats: time to first token 0.056 s
stats: tokens/s after the first 42.454
stats: peak memory 1954 MiB
# f32 metal 1
stats: weight memory 1884 MiB
stats: load time 0.507 s
stats: new tokens 256
stats: time to first token 0.079 s
stats: tokens/s after the first 44.906
stats: peak memory 1946 MiB
stats: peak memory with GPU buffers 2162 MiB
# bf16 cpu 1
stats: weight memory 942 MiB
stats: load time 0.329 s
stats: new tokens 256
stats: time to first token 0.048 s
stats: tokens/s after the first 67.605
stats: peak memory 1010 MiB
# bf16 metal 1
stats: weight memory 942 MiB
stats: load time 0.339 s
stats: new tokens 256
stats: time to first token 0.059 s
stats: tokens/s after the first 67.751
stats: peak memory 1004 MiB
stats: peak memory with GPU buffers 1219 MiB
# int8 cpu 1
stats: weight memory 500 MiB
stats: load time 0.251 s
stats: new tokens 256
stats: time to first token 0.050 s
stats: tokens/s after the first 136.987
stats: peak memory 575 MiB
# int8 metal 1
stats: weight memory 500 MiB
stats: load time 0.253 s
stats: new tokens 256
stats: time to first token 0.054 s
stats: tokens/s after the first 136.479
stats: peak memory 573 MiB
stats: peak memory with GPU buffers 788 MiB
# int4 cpu 1
stats: weight memory 381 MiB
stats: load time 0.248 s
stats: new tokens 256
stats: time to first token 0.051 s
stats: tokens/s after the first 155.068
stats: peak memory 453 MiB
# int4 metal 1
stats: weight memory 381 MiB
stats: load time 0.247 s
stats: new tokens 256
stats: time to first token 0.051 s
stats: tokens/s after the first 163.930
stats: peak memory 453 MiB
stats: peak memory with GPU buffers 668 MiB
 4:10  up 4 days, 19:15, 3 users, load averages: 2.41 2.65 3.66
Sat 26 Dec 2026 04:10:12 +08
done
```

### Speed, 0.5B, INT8 and INT4 on the GPU with the final kernels

```
Apple M4
25769803776
ProductName:		macOS
ProductVersion:		27.3
BuildVersion:		26C62
Sat 26 Dec 2026 06:18:02 +08
## int8 metal (load { 1.12 1.40 2.53 })
| 1 | 10 | 1 | 1.1 | 0.444 | 0.042 | 140.026 | 0.264 | 572 |
| 1 | 10 | 2 | 1.1 | 0.246 | 0.050 | 142.234 | 0.268 | 572 |
| 1 | 10 | 3 | 1.3 | 0.246 | 0.045 | 140.392 | 0.266 | 572 |
## int4 metal (load { 1.27 1.43 2.53 })
| 1 | 10 | 1 | 1.3 | 0.244 | 0.042 | 169.470 | 0.225 | 452 |
| 1 | 10 | 2 | 1.3 | 0.242 | 0.047 | 172.473 | 0.226 | 452 |
| 1 | 10 | 3 | 1.3 | 0.242 | 0.046 | 170.053 | 0.228 | 452 |
## int8 metal (load { 1.27 1.43 2.53 })
| 25 | 226 | 1 | 1.3 | 0.251 | 0.121 | 135.177 | 0.350 | 572 |
| 25 | 226 | 2 | 1.3 | 0.249 | 0.120 | 134.828 | 0.349 | 572 |
| 25 | 226 | 3 | 1.3 | 0.252 | 0.124 | 134.101 | 0.355 | 572 |
## int4 metal (load { 1.27 1.43 2.53 })
| 25 | 226 | 1 | 1.3 | 0.244 | 0.128 | 158.154 | 0.324 | 452 |
| 25 | 226 | 2 | 1.3 | 0.245 | 0.124 | 157.529 | 0.321 | 452 |
| 25 | 226 | 3 | 1.8 | 0.244 | 0.131 | 157.820 | 0.327 | 452 |
## int8 metal (load { 1.81 1.54 2.57 })
| 100 | 901 | 1 | 1.8 | 0.251 | 0.463 | 117.184 | 0.727 | 572 |
| 100 | 901 | 2 | 1.8 | 0.251 | 0.458 | 117.094 | 0.722 | 572 |
| 100 | 901 | 3 | 1.8 | 0.250 | 0.470 | 118.072 | 0.732 | 573 |
## int4 metal (load { 1.81 1.54 2.57 })
| 100 | 901 | 1 | 1.8 | 0.244 | 0.463 | 135.397 | 0.692 | 452 |
| 100 | 901 | 2 | 1.7 | 0.244 | 0.471 | 134.912 | 0.701 | 452 |
| 100 | 901 | 3 | 1.7 | 0.244 | 0.467 | 134.949 | 0.697 | 452 |
## int8 metal (load { 1.66 1.51 2.55 })
| 350 | 3151 | 1 | 1.7 | 0.252 | 2.006 | 85.455 | 2.369 | 572 |
| 350 | 3151 | 2 | 1.7 | 0.251 | 2.017 | 84.650 | 2.384 | 573 |
| 350 | 3151 | 3 | 2.2 | 0.252 | 2.017 | 85.513 | 2.380 | 573 |
## int4 metal (load { 1.99 1.59 2.57 })
| 350 | 3151 | 1 | 2.0 | 0.248 | 2.043 | 94.635 | 2.370 | 452 |
| 350 | 3151 | 2 | 2.0 | 0.245 | 2.046 | 94.893 | 2.373 | 452 |
| 350 | 3151 | 3 | 2.0 | 0.246 | 2.042 | 94.632 | 2.370 | 452 |
## 256 new tokens
# int8 metal 1
stats: weight memory 500 MiB
stats: load time 0.252 s
stats: new tokens 256
stats: time to first token 0.058 s
stats: tokens/s after the first 135.724
stats: peak memory 572 MiB
stats: peak memory with GPU buffers 788 MiB
# int4 metal 1
stats: weight memory 381 MiB
stats: load time 0.245 s
stats: new tokens 256
stats: time to first token 0.060 s
stats: tokens/s after the first 158.239
stats: peak memory 452 MiB
stats: peak memory with GPU buffers 668 MiB
# int8 metal 1
stats: weight memory 500 MiB
stats: load time 0.252 s
stats: new tokens 256
stats: time to first token 0.053 s
stats: tokens/s after the first 135.657
stats: peak memory 572 MiB
stats: peak memory with GPU buffers 788 MiB
# int4 metal 1
stats: weight memory 381 MiB
stats: load time 0.245 s
stats: new tokens 256
stats: time to first token 0.053 s
stats: tokens/s after the first 159.792
stats: peak memory 452 MiB
stats: peak memory with GPU buffers 668 MiB
# int8 metal 1
stats: weight memory 500 MiB
stats: load time 0.252 s
stats: new tokens 256
stats: time to first token 0.057 s
stats: tokens/s after the first 136.123
stats: peak memory 572 MiB
stats: peak memory with GPU buffers 788 MiB
# int4 metal 1
stats: weight memory 381 MiB
stats: load time 0.246 s
stats: new tokens 256
stats: time to first token 0.057 s
stats: tokens/s after the first 159.872
stats: peak memory 452 MiB
stats: peak memory with GPU buffers 668 MiB
 6:18  up 4 days, 21:23, 3 users, load averages: 1.78 1.57 2.54
Sat 26 Dec 2026 06:18:45 +08
done
```

### Speed, 1.5B

```
Apple M4
25769803776
ProductName:		macOS
ProductVersion:		27.3
BuildVersion:		26C62
Sat 26 Dec 2026 04:10:12 +08
## f32 cpu (load { 2.41 2.65 3.66 })
| 1 | 10 | 1 | 2.4 | 1.382 | 0.095 | 14.362 | 2.253 | 5961 |
| 1 | 10 | 2 | 2.5 | 1.371 | 0.094 | 14.263 | 2.267 | 5961 |
| 1 | 10 | 3 | 2.5 | 1.398 | 0.095 | 14.418 | 2.245 | 5961 |
## f32 metal (load { 2.40 2.65 3.62 })
| 1 | 10 | 1 | 2.4 | 1.398 | 0.198 | 16.250 | 2.105 | 5952 |
| 1 | 10 | 2 | 2.2 | 1.411 | 0.169 | 16.174 | 2.085 | 5952 |
| 1 | 10 | 3 | 2.2 | 1.362 | 0.172 | 16.178 | 2.088 | 5952 |
## bf16 cpu (load { 2.19 2.59 3.59 })
| 1 | 10 | 1 | 2.2 | 0.973 | 0.062 | 23.577 | 1.377 | 3013 |
| 1 | 10 | 2 | 2.3 | 0.966 | 0.063 | 23.574 | 1.378 | 3013 |
| 1 | 10 | 3 | 2.3 | 0.969 | 0.063 | 23.516 | 1.381 | 3013 |
## bf16 metal (load { 2.47 2.64 3.60 })
| 1 | 10 | 1 | 2.5 | 0.970 | 0.113 | 28.001 | 1.221 | 3008 |
| 1 | 10 | 2 | 2.5 | 0.981 | 0.105 | 28.121 | 1.207 | 3008 |
| 1 | 10 | 3 | 2.3 | 0.985 | 0.113 | 27.977 | 1.221 | 3008 |
## int8 cpu (load { 2.27 2.59 3.58 })
| 1 | 10 | 1 | 2.3 | 0.520 | 0.046 | 54.316 | 0.616 | 1656 |
| 1 | 10 | 2 | 2.3 | 0.522 | 0.047 | 52.660 | 0.636 | 1655 |
| 1 | 10 | 3 | 2.3 | 0.520 | 0.047 | 54.154 | 0.619 | 1655 |
## int8 metal (load { 2.54 2.64 3.58 })
| 1 | 10 | 1 | 2.5 | 0.517 | 0.094 | 53.223 | 0.676 | 1648 |
| 1 | 10 | 2 | 2.5 | 0.520 | 0.094 | 53.144 | 0.678 | 1648 |
| 1 | 10 | 3 | 2.5 | 0.524 | 0.089 | 53.166 | 0.672 | 1648 |
## int4 cpu (load { 2.54 2.64 3.58 })
| 1 | 10 | 1 | 2.5 | 0.496 | 0.045 | 65.723 | 0.517 | 1215 |
| 1 | 10 | 2 | 3.1 | 0.496 | 0.045 | 65.544 | 0.518 | 1215 |
| 1 | 10 | 3 | 3.1 | 0.501 | 0.045 | 65.095 | 0.521 | 1215 |
## int4 metal (load { 2.38 2.78 3.51 })
| 1 | 10 | 1 | 2.4 | 0.484 | 0.083 | 69.088 | 0.531 | 1213 |
| 1 | 10 | 2 | 2.4 | 0.486 | 0.083 | 69.356 | 0.530 | 1213 |
| 1 | 10 | 3 | 2.4 | 0.493 | 0.086 | 69.362 | 0.533 | 1212 |
## f32 cpu (load { 2.27 2.75 3.50 })
| 25 | 226 | 1 | 2.3 | 1.365 | 0.523 | 14.206 | 2.705 | 5992 |
| 25 | 226 | 2 | 2.3 | 1.396 | 0.521 | 14.275 | 2.693 | 5992 |
| 25 | 226 | 3 | 2.7 | 1.391 | 0.520 | 14.193 | 2.704 | 5992 |
## f32 metal (load { 2.38 2.76 3.48 })
| 25 | 226 | 1 | 2.4 | 1.410 | 0.622 | 16.064 | 2.552 | 5952 |
| 25 | 226 | 2 | 2.3 | 1.411 | 0.614 | 16.004 | 2.551 | 5952 |
| 25 | 226 | 3 | 2.2 | 1.411 | 0.610 | 16.006 | 2.547 | 5952 |
## bf16 cpu (load { 2.17 2.70 3.45 })
| 25 | 226 | 1 | 2.2 | 0.965 | 0.477 | 23.306 | 1.807 | 3044 |
| 25 | 226 | 2 | 2.6 | 0.963 | 0.477 | 23.315 | 1.807 | 3044 |
| 25 | 226 | 3 | 2.7 | 0.964 | 0.478 | 23.381 | 1.804 | 3044 |
## bf16 metal (load { 2.41 2.73 3.44 })
| 25 | 226 | 1 | 2.4 | 0.979 | 0.381 | 27.398 | 1.512 | 3008 |
| 25 | 226 | 2 | 2.3 | 0.981 | 0.385 | 27.358 | 1.518 | 3008 |
| 25 | 226 | 3 | 2.3 | 0.984 | 0.393 | 27.341 | 1.526 | 3008 |
## int8 cpu (load { 2.12 2.66 3.41 })
| 25 | 226 | 1 | 2.1 | 0.518 | 0.583 | 52.102 | 1.178 | 1687 |
| 25 | 226 | 2 | 2.1 | 0.523 | 0.582 | 52.205 | 1.175 | 1687 |
| 25 | 226 | 3 | 2.1 | 0.519 | 0.582 | 52.120 | 1.177 | 1687 |
## int8 metal (load { 2.43 2.72 3.42 })
| 25 | 226 | 1 | 2.4 | 0.521 | 0.354 | 50.861 | 0.964 | 1648 |
| 25 | 226 | 2 | 2.4 | 0.523 | 0.361 | 50.827 | 0.971 | 1648 |
| 25 | 226 | 3 | 2.4 | 0.522 | 0.358 | 50.834 | 0.968 | 1648 |
## int4 cpu (load { 2.31 2.69 3.41 })
| 25 | 226 | 1 | 2.3 | 0.496 | 0.583 | 62.044 | 1.083 | 1246 |
| 25 | 226 | 2 | 2.3 | 0.499 | 0.584 | 61.972 | 1.085 | 1246 |
| 25 | 226 | 3 | 2.3 | 0.499 | 0.584 | 61.707 | 1.086 | 1246 |
## int4 metal (load { 2.37 2.69 3.41 })
| 25 | 226 | 1 | 2.4 | 0.498 | 0.364 | 65.077 | 0.840 | 1212 |
| 25 | 226 | 2 | 2.4 | 0.502 | 0.362 | 64.806 | 0.840 | 1212 |
| 25 | 226 | 3 | 2.4 | 0.502 | 0.367 | 65.052 | 0.844 | 1212 |
## f32 cpu (load { 2.37 2.69 3.41 })
| 100 | 901 | 1 | 2.4 | 1.389 | 2.076 | 13.880 | 4.310 | 6025 |
| 100 | 901 | 2 | 3.3 | 1.381 | 2.094 | 13.985 | 4.311 | 6025 |
| 100 | 901 | 3 | 3.3 | 1.387 | 2.100 | 13.971 | 4.319 | 6025 |
## f32 metal (load { 2.54 2.78 3.40 })
| 100 | 901 | 1 | 2.5 | 1.391 | 1.633 | 15.470 | 3.637 | 5952 |
| 100 | 901 | 2 | 2.4 | 1.421 | 1.653 | 15.419 | 3.663 | 5952 |
| 100 | 901 | 3 | 2.3 | 1.417 | 1.672 | 15.442 | 3.679 | 5952 |
## bf16 cpu (load { 2.12 2.67 3.35 })
| 100 | 901 | 1 | 2.1 | 0.967 | 1.926 | 22.403 | 3.309 | 3076 |
| 100 | 901 | 2 | 2.0 | 0.970 | 1.928 | 22.424 | 3.311 | 3076 |
| 100 | 901 | 3 | 2.5 | 0.971 | 1.931 | 22.431 | 3.313 | 3076 |
## bf16 metal (load { 2.47 2.72 3.35 })
| 100 | 901 | 1 | 2.5 | 0.973 | 1.499 | 25.768 | 2.702 | 3008 |
| 100 | 901 | 2 | 2.5 | 0.972 | 1.495 | 25.849 | 2.695 | 3008 |
| 100 | 901 | 3 | 2.3 | 0.982 | 1.498 | 25.871 | 2.697 | 3008 |
## int8 cpu (load { 2.09 2.63 3.31 })
| 100 | 901 | 1 | 2.1 | 0.522 | 2.373 | 47.990 | 3.019 | 1719 |
| 100 | 901 | 2 | 2.1 | 0.526 | 2.376 | 48.162 | 3.020 | 1719 |
| 100 | 901 | 3 | 2.6 | 0.523 | 2.373 | 47.951 | 3.020 | 1720 |
## int8 metal (load { 2.59 2.73 3.34 })
| 100 | 901 | 1 | 2.6 | 0.524 | 1.414 | 45.824 | 2.091 | 1648 |
| 100 | 901 | 2 | 2.6 | 0.526 | 1.429 | 45.854 | 2.105 | 1648 |
| 100 | 901 | 3 | 3.0 | 0.528 | 1.427 | 45.888 | 2.103 | 1648 |
## int4 cpu (load { 2.45 2.69 3.31 })
| 100 | 901 | 1 | 2.4 | 0.489 | 2.374 | 56.397 | 2.924 | 1279 |
| 100 | 901 | 2 | 2.8 | 0.496 | 2.375 | 56.254 | 2.927 | 1279 |
| 100 | 901 | 3 | 3.3 | 0.496 | 2.377 | 56.388 | 2.926 | 1279 |
## int4 metal (load { 2.36 2.71 3.28 })
| 100 | 901 | 1 | 2.4 | 0.483 | 1.412 | 57.139 | 1.955 | 1213 |
| 100 | 901 | 2 | 2.3 | 0.494 | 1.416 | 57.004 | 1.960 | 1212 |
| 100 | 901 | 3 | 2.3 | 0.494 | 1.422 | 57.040 | 1.965 | 1212 |
## f32 cpu (load { 2.23 2.67 3.25 })
| 350 | 3151 | 1 | 2.2 | 1.388 | 8.350 | 12.981 | 10.738 | 6149 |
| 350 | 3151 | 2 | 3.0 | 1.389 | 8.326 | 13.011 | 10.708 | 6149 |
| 350 | 3151 | 3 | 3.4 | 1.390 | 8.399 | 12.970 | 10.789 | 6149 |
## f32 metal (load { 2.57 2.79 3.26 })
| 350 | 3151 | 1 | 2.6 | 1.380 | 7.333 | 13.955 | 9.554 | 5952 |
| 350 | 3151 | 2 | 2.7 | 1.411 | 7.466 | 14.038 | 9.674 | 5952 |
| 350 | 3151 | 3 | 2.7 | 1.405 | 7.517 | 14.087 | 9.718 | 5952 |
## bf16 cpu (load { 2.45 2.76 3.23 })
| 350 | 3151 | 1 | 2.4 | 0.961 | 8.011 | 20.078 | 9.555 | 3200 |
| 350 | 3151 | 2 | 2.5 | 0.968 | 8.247 | 20.135 | 9.787 | 3200 |
| 350 | 3151 | 3 | 3.1 | 0.954 | 8.356 | 20.142 | 9.895 | 3200 |
## bf16 metal (load { 2.40 2.77 3.20 })
| 350 | 3151 | 1 | 2.4 | 0.959 | 6.808 | 21.975 | 8.219 | 3008 |
| 350 | 3151 | 2 | 2.2 | 0.989 | 6.899 | 22.072 | 8.303 | 3008 |
| 350 | 3151 | 3 | 1.9 | 0.984 | 6.968 | 22.069 | 8.373 | 3008 |
## int8 cpu (load { 1.63 2.55 3.11 })
| 350 | 3151 | 1 | 1.6 | 0.522 | 9.552 | 38.546 | 10.356 | 1843 |
| 350 | 3151 | 2 | 2.3 | 0.525 | 9.550 | 38.506 | 10.355 | 1843 |
| 350 | 3151 | 3 | 3.2 | 0.521 | 9.556 | 38.523 | 10.361 | 1843 |
## int8 metal (load { 2.47 2.74 3.14 })
| 350 | 3151 | 1 | 2.5 | 0.513 | 6.536 | 34.651 | 7.430 | 1648 |
| 350 | 3151 | 2 | 2.2 | 0.520 | 6.588 | 34.703 | 7.482 | 1648 |
| 350 | 3151 | 3 | 1.9 | 0.523 | 6.628 | 34.917 | 7.516 | 1648 |
## int4 cpu (load { 1.83 2.57 3.07 })
| 350 | 3151 | 1 | 1.8 | 0.500 | 9.563 | 43.714 | 10.272 | 1403 |
| 350 | 3151 | 2 | 2.1 | 0.513 | 9.566 | 43.460 | 10.279 | 1403 |
| 350 | 3151 | 3 | 2.3 | 0.500 | 9.564 | 43.632 | 10.274 | 1403 |
## int4 metal (load { 2.51 2.67 3.08 })
| 350 | 3151 | 1 | 2.5 | 0.492 | 6.669 | 41.109 | 7.423 | 1213 |
| 350 | 3151 | 2 | 2.4 | 0.497 | 6.698 | 40.775 | 7.458 | 1213 |
| 350 | 3151 | 3 | 2.3 | 0.500 | 6.732 | 40.973 | 7.489 | 1212 |
## 256 new tokens
# f32 cpu 1
stats: weight memory 5888 MiB
stats: load time 1.394 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.168 s
stats: tokens/s after the first 14.341
stats: peak memory 5982 MiB
# f32 metal 4
stats: weight memory 5888 MiB
stats: load time 1.405 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.217 s
stats: tokens/s after the first 16.122
stats: peak memory 5952 MiB
stats: peak memory with GPU buffers 6269 MiB
# bf16 cpu 1
stats: weight memory 2944 MiB
stats: load time 0.962 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.142 s
stats: tokens/s after the first 23.443
stats: peak memory 3033 MiB
# bf16 metal 1
stats: weight memory 2944 MiB
stats: load time 0.967 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.161 s
stats: tokens/s after the first 27.616
stats: peak memory 3008 MiB
stats: peak memory with GPU buffers 3323 MiB
# int8 cpu 1
stats: weight memory 1564 MiB
stats: load time 0.522 s
stats: new tokens 256
stats: time to first token 0.153 s
stats: tokens/s after the first 52.790
stats: peak memory 1676 MiB
# int8 metal 3
stats: weight memory 1564 MiB
stats: load time 0.517 s
stats: new tokens 256
stats: time to first token 0.137 s
stats: tokens/s after the first 51.454
stats: peak memory 1648 MiB
stats: peak memory with GPU buffers 1963 MiB
# int4 cpu 1
stats: weight memory 1128 MiB
stats: load time 0.496 s
stats: new tokens 256
stats: time to first token 0.153 s
stats: tokens/s after the first 62.583
stats: peak memory 1235 MiB
# int4 metal 2
stats: weight memory 1128 MiB
stats: load time 0.490 s
stats: new tokens 256
stats: time to first token 0.139 s
stats: tokens/s after the first 65.970
stats: peak memory 1212 MiB
stats: peak memory with GPU buffers 1527 MiB
# f32 cpu 1
stats: weight memory 5888 MiB
stats: load time 1.381 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.169 s
stats: tokens/s after the first 14.304
stats: peak memory 5982 MiB
# f32 metal 3
stats: weight memory 5888 MiB
stats: load time 1.389 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.219 s
stats: tokens/s after the first 16.138
stats: peak memory 5952 MiB
stats: peak memory with GPU buffers 6269 MiB
# bf16 cpu 1
stats: weight memory 2944 MiB
stats: load time 0.968 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.142 s
stats: tokens/s after the first 23.388
stats: peak memory 3033 MiB
# bf16 metal 1
stats: weight memory 2944 MiB
stats: load time 0.958 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.153 s
stats: tokens/s after the first 27.633
stats: peak memory 3008 MiB
stats: peak memory with GPU buffers 3323 MiB
# int8 cpu 1
stats: weight memory 1564 MiB
stats: load time 0.523 s
stats: new tokens 256
stats: time to first token 0.154 s
stats: tokens/s after the first 52.808
stats: peak memory 1676 MiB
# int8 metal 1
stats: weight memory 1564 MiB
stats: load time 0.532 s
stats: new tokens 256
stats: time to first token 0.142 s
stats: tokens/s after the first 50.706
stats: peak memory 1648 MiB
stats: peak memory with GPU buffers 1963 MiB
# int4 cpu 1
stats: weight memory 1128 MiB
stats: load time 0.505 s
stats: new tokens 256
stats: time to first token 0.156 s
stats: tokens/s after the first 62.495
stats: peak memory 1235 MiB
# int4 metal 1
stats: weight memory 1128 MiB
stats: load time 0.512 s
stats: new tokens 256
stats: time to first token 0.136 s
stats: tokens/s after the first 66.287
stats: peak memory 1212 MiB
stats: peak memory with GPU buffers 1527 MiB
# f32 cpu 1
stats: weight memory 5888 MiB
stats: load time 1.387 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.169 s
stats: tokens/s after the first 14.345
stats: peak memory 5982 MiB
# f32 metal 2
stats: weight memory 5888 MiB
stats: load time 1.419 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.237 s
stats: tokens/s after the first 16.205
stats: peak memory 5952 MiB
stats: peak memory with GPU buffers 6269 MiB
# bf16 cpu 1
stats: weight memory 2944 MiB
stats: load time 0.975 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.142 s
stats: tokens/s after the first 21.139
stats: peak memory 3033 MiB
# bf16 metal 2
stats: weight memory 2944 MiB
stats: load time 0.970 s
One stormy night, as Tom was preparing for bed, he heard something unusual—a faint whispering sound coming from inside the tower. It wasn't the usual wind or waves; it was like someone was speaking softly, almost as if they were trying to communicate through the walls. Intrigued, Tom decided to investigate further.
stats: new tokens 256
stats: time to first token 0.150 s
stats: tokens/s after the first 27.666
stats: peak memory 3008 MiB
stats: peak memory with GPU buffers 3323 MiB
# int8 cpu 1
stats: weight memory 1564 MiB
stats: load time 0.520 s
stats: new tokens 256
stats: time to first token 0.155 s
stats: tokens/s after the first 52.634
stats: peak memory 1676 MiB
# int8 metal 1
stats: weight memory 1564 MiB
stats: load time 0.528 s
stats: new tokens 256
stats: time to first token 0.138 s
stats: tokens/s after the first 51.507
stats: peak memory 1648 MiB
stats: peak memory with GPU buffers 1963 MiB
# int4 cpu 1
stats: weight memory 1128 MiB
stats: load time 0.508 s
stats: new tokens 256
stats: time to first token 0.155 s
stats: tokens/s after the first 62.830
stats: peak memory 1235 MiB
# int4 metal 1
stats: weight memory 1128 MiB
stats: load time 0.512 s
stats: new tokens 256
stats: time to first token 0.132 s
stats: tokens/s after the first 65.164
stats: peak memory 1213 MiB
stats: peak memory with GPU buffers 1527 MiB
 4:30  up 4 days, 19:35, 3 users, load averages: 2.37 2.51 2.85
Sat 26 Dec 2026 04:30:23 +08
done
```

### Speed, 1.5B, INT8 and INT4 on the GPU with the final kernels

```
Apple M4
25769803776
ProductName:		macOS
ProductVersion:		27.3
BuildVersion:		26C62
Sat 26 Dec 2026 06:18:47 +08
## int8 metal (load { 1.78 1.57 2.54 })
| 1 | 10 | 1 | 1.8 | 0.778 | 0.096 | 52.874 | 0.682 | 1648 |
| 1 | 10 | 2 | 1.8 | 0.522 | 0.089 | 52.943 | 0.674 | 1648 |
| 1 | 10 | 3 | 1.7 | 0.520 | 0.090 | 53.211 | 0.672 | 1648 |
## int4 metal (load { 1.72 1.56 2.53 })
| 1 | 10 | 1 | 1.7 | 0.498 | 0.087 | 68.778 | 0.537 | 1212 |
| 1 | 10 | 2 | 1.7 | 0.500 | 0.082 | 68.776 | 0.533 | 1212 |
| 1 | 10 | 3 | 1.7 | 0.501 | 0.087 | 68.805 | 0.537 | 1212 |
## int8 metal (load { 1.72 1.56 2.53 })
| 25 | 226 | 1 | 1.7 | 0.521 | 0.396 | 50.441 | 1.011 | 1648 |
| 25 | 226 | 2 | 2.1 | 0.523 | 0.396 | 50.963 | 1.004 | 1648 |
| 25 | 226 | 3 | 2.1 | 0.526 | 0.402 | 50.949 | 1.010 | 1648 |
## int4 metal (load { 2.14 1.65 2.55 })
| 25 | 226 | 1 | 2.1 | 0.504 | 0.409 | 65.087 | 0.886 | 1212 |
| 25 | 226 | 2 | 2.5 | 0.506 | 0.402 | 65.080 | 0.878 | 1212 |
| 25 | 226 | 3 | 2.5 | 0.504 | 0.402 | 65.168 | 0.878 | 1212 |
## int8 metal (load { 2.53 1.74 2.58 })
| 100 | 901 | 1 | 2.5 | 0.528 | 1.589 | 45.972 | 2.264 | 1648 |
| 100 | 901 | 2 | 2.4 | 0.529 | 1.591 | 45.803 | 2.268 | 1648 |
| 100 | 901 | 3 | 2.4 | 0.530 | 1.590 | 45.839 | 2.266 | 1648 |
## int4 metal (load { 2.47 1.80 2.57 })
| 100 | 901 | 1 | 2.5 | 0.492 | 1.585 | 56.933 | 2.130 | 1212 |
| 100 | 901 | 2 | 2.4 | 0.497 | 1.605 | 56.841 | 2.150 | 1212 |
| 100 | 901 | 3 | 2.4 | 0.496 | 1.614 | 56.737 | 2.161 | 1212 |
## int8 metal (load { 2.24 1.78 2.56 })
| 350 | 3151 | 1 | 2.2 | 0.520 | 7.270 | 34.871 | 8.159 | 1648 |
| 350 | 3151 | 2 | 2.1 | 0.523 | 7.295 | 34.786 | 8.186 | 1648 |
| 350 | 3151 | 3 | 2.0 | 0.526 | 7.301 | 34.736 | 8.194 | 1648 |
## int4 metal (load { 1.88 1.73 2.51 })
| 350 | 3151 | 1 | 1.9 | 0.510 | 7.412 | 41.083 | 8.167 | 1212 |
| 350 | 3151 | 2 | 1.6 | 0.511 | 7.416 | 41.111 | 8.171 | 1212 |
| 350 | 3151 | 3 | 1.5 | 0.513 | 7.611 | 40.779 | 8.371 | 1212 |
## 256 new tokens
# int8 metal 1
stats: weight memory 1564 MiB
stats: load time 0.536 s
stats: new tokens 256
stats: time to first token 0.150 s
stats: tokens/s after the first 51.379
stats: peak memory 1648 MiB
stats: peak memory with GPU buffers 1963 MiB
# int4 metal 1
stats: weight memory 1128 MiB
stats: load time 0.509 s
stats: new tokens 256
stats: time to first token 0.138 s
stats: tokens/s after the first 66.333
stats: peak memory 1212 MiB
stats: peak memory with GPU buffers 1527 MiB
# int8 metal 1
stats: weight memory 1564 MiB
stats: load time 0.534 s
stats: new tokens 256
stats: time to first token 0.144 s
stats: tokens/s after the first 51.729
stats: peak memory 1648 MiB
stats: peak memory with GPU buffers 1963 MiB
# int4 metal 1
stats: weight memory 1128 MiB
stats: load time 0.509 s
stats: new tokens 256
stats: time to first token 0.137 s
stats: tokens/s after the first 65.318
stats: peak memory 1212 MiB
stats: peak memory with GPU buffers 1527 MiB
# int8 metal 1
stats: weight memory 1564 MiB
stats: load time 0.539 s
stats: new tokens 256
stats: time to first token 0.145 s
stats: tokens/s after the first 50.819
stats: peak memory 1648 MiB
stats: peak memory with GPU buffers 1963 MiB
# int4 metal 1
stats: weight memory 1128 MiB
stats: load time 0.552 s
stats: new tokens 256
stats: time to first token 0.156 s
stats: tokens/s after the first 63.134
stats: peak memory 1212 MiB
stats: peak memory with GPU buffers 1527 MiB
 6:21  up 4 days, 21:26, 3 users, load averages: 1.30 1.60 2.42
Sat 26 Dec 2026 06:21:04 +08
done
```

### Quality, 0.5B

```
## bf16 metal
f64: positions 3317, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00002 max 0.0004 max relative 2.006e-05
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00000 max 0.0000 max relative 0.000e+00, perplexity 16.2437 (reference 16.2437)
greedy: 16 of 16 prompts the same for 200 tokens
## int8 metal
f64: positions 3317, top-1 99.31% (23 differ), KL mean 0.002540 median 0.000139 p99 0.03816 max 0.2690, logit rms 0.13397 max 2.7608 max relative 1.861e-01
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 98.38% (1060 differ), KL mean 0.000948 median 0.000634 p99 0.00466 max 0.3867, logit rms 0.06169 max 3.3013 max relative 2.442e-01, perplexity 16.2332 (reference 16.2437)
greedy: 3 of 16 prompts the same for 200 tokens
## int4 cpu
f64: positions 3317, top-1 85.08% (495 differ), KL mean 0.467907 median 0.028343 p99 5.82840 max 15.9710, logit rms 1.31692 max 17.3442 max relative 7.736e-01
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 85.54% (9479 differ), KL mean 0.075179 median 0.049968 p99 0.49055 max 5.6391, logit rms 0.54249 max 13.5555 max relative 7.876e-01, perplexity 17.3064 (reference 16.2437)
greedy: 0 of 16 prompts the same for 200 tokens
## int4 metal
f64: positions 3317, top-1 85.26% (489 differ), KL mean 0.466608 median 0.029254 p99 5.46330 max 16.3100, logit rms 1.31124 max 17.6149 max relative 8.210e-01
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 85.71% (9367 differ), KL mean 0.073849 median 0.048587 p99 0.48738 max 5.3857, logit rms 0.53749 max 13.4959 max relative 8.362e-01, perplexity 17.2640 (reference 16.2437)
greedy: 0 of 16 prompts the same for 200 tokens
```

BF16 and INT8 on the CPU, F32 against F64:

```
## bf16 cpu
f64: positions 3317, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00002 max 0.0007 max relative 4.769e-05
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00000 max 0.0000 max relative 0.000e+00, perplexity 16.2437 (reference 16.2437)
greedy: 16 of 16 prompts the same for 200 tokens
## int8 cpu
f64: positions 3317, top-1 99.16% (28 differ), KL mean 0.006015 median 0.000371 p99 0.10384 max 0.2762, logit rms 0.20923 max 2.6906 max relative 1.818e-01
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 97.05% (1933 differ), KL mean 0.002570 median 0.001965 p99 0.01269 max 0.4223, logit rms 0.10170 max 3.3408 max relative 2.327e-01, perplexity 16.2675 (reference 16.2437)
greedy: 1 of 16 prompts the same for 200 tokens
## f32 cpu
f64: positions 3317, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00002 max 0.0007 max relative 4.769e-05
## f32 metal
f64: positions 3317, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00002 max 0.0004 max relative 2.006e-05
```

### Quality, 1.5B

```
## bf16 cpu
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00000 max 0.0000 max relative 0.000e+00, perplexity 10.8417 (reference 10.8417)
ids: positions 3317, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00000 max 0.0000 max relative 0.000e+00, perplexity 1.1790 (reference 1.1790)
greedy: 16 of 16 prompts the same for 200 tokens
## bf16 metal
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00000 max 0.0000 max relative 0.000e+00, perplexity 10.8417 (reference 10.8417)
ids: positions 3317, top-1 100.00% (0 differ), KL mean 0.000000 median 0.000000 p99 0.00000 max 0.0000, logit rms 0.00000 max 0.0000 max relative 0.000e+00, perplexity 1.1790 (reference 1.1790)
greedy: 16 of 16 prompts the same for 200 tokens
## int8 cpu
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 97.34% (1741 differ), KL mean 0.002122 median 0.001608 p99 0.01078 max 0.3103, logit rms 0.10011 max 4.1362 max relative 2.314e-01, perplexity 10.8789 (reference 10.8417)
ids: positions 3317, top-1 99.73% (9 differ), KL mean 0.001329 median 0.000013 p99 0.02193 max 0.4190, logit rms 0.19975 max 3.7110 max relative 1.925e-01, perplexity 1.1822 (reference 1.1790)
greedy: 0 of 16 prompts the same for 200 tokens
## int8 metal
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 98.61% (911 differ), KL mean 0.000591 median 0.000387 p99 0.00324 max 0.3612, logit rms 0.05408 max 3.9109 max relative 2.322e-01, perplexity 10.8562 (reference 10.8417)
ids: positions 3317, top-1 99.94% (2 differ), KL mean 0.000515 median 0.000005 p99 0.00852 max 0.1085, logit rms 0.12144 max 2.8937 max relative 1.689e-01, perplexity 1.1806 (reference 1.1790)
greedy: 2 of 16 prompts the same for 200 tokens
## int4 cpu
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 88.31% (7663 differ), KL mean 0.051840 median 0.032658 p99 0.38405 max 5.2690, logit rms 0.49768 max 20.2627 max relative 9.568e-01, perplexity 11.3599 (reference 10.8417)
ids: positions 3317, top-1 93.70% (209 differ), KL mean 0.159245 median 0.001177 p99 3.09119 max 9.4612, logit rms 1.32715 max 16.9474 max relative 6.210e-01, perplexity 1.3807 (reference 1.1790)
greedy: 0 of 16 prompts the same for 200 tokens
## int4 metal
text: 299078 tokens, 64 windows of 1024
text: positions 65536, top-1 88.53% (7517 differ), KL mean 0.050327 median 0.031388 p99 0.37710 max 5.6029, logit rms 0.49036 max 20.5075 max relative 9.684e-01, perplexity 11.3404 (reference 10.8417)
ids: positions 3317, top-1 93.94% (201 differ), KL mean 0.155851 median 0.001108 p99 2.97130 max 8.4122, logit rms 1.32070 max 16.3377 max relative 6.460e-01, perplexity 1.3766 (reference 1.1790)
greedy: 0 of 16 prompts the same for 200 tokens
```
