# 0011 — Model file formats, trust model and error policy

Status: accepted (F-17).

## Context

Phase 3 loads Qwen2.5-0.5B-Instruct from `config.json`,
`generation_config.json`, `tokenizer.json` and `model.safetensors`. These are
downloaded files. Nothing in them may be trusted.

## Decisions

### 1. A separate `formats/` library

`forge_formats` holds the JSON parser, the Safetensors reader, the conversion
to F32 and the two config readers. It uses `forge/shape.hpp` from core for
`Dim`, and nothing else. There is no third-party JSON or Safetensors library.

`StoredDType` (what a file declares) is separate from `forge::DType` (what
ops compute in). BF16 as a compute type stays in Phase 7.

### 2. Trust model and error policy

- A file is hostile input. Any byte sequence must produce either a valid
  result or `forge::formats::ParseError`: no undefined behaviour, no
  unbounded recursion, no quadratic work.
- `ParseError` covers everything wrong with a file, including a path that
  cannot be opened or is not a regular file. `std::invalid_argument` is for
  wrong arguments from the caller. `std::bad_alloc` can still be thrown.
- A file is accepted as a whole or not at all. Nothing is repaired.
- Not defended against: another process changing a file while FORGE uses it
  (see 4).

### 3. JSON

RFC 8259, read only, strict. Choices where the RFC leaves room:

| Input | Result |
|---|---|
| duplicate key in an object | rejected |
| lone surrogate escape, invalid UTF-8, byte order mark | rejected |
| comments, NaN, Infinity, trailing data | rejected |
| number too large for a double | parsed; `as_double` and `as_int` throw |
| number too small for a double | subnormal or zero |
| `as_int` on `1.0` or `1e3` | throws: only integer spelling is an integer |

Limits: 16 MiB and 64 levels by default (the target's `tokenizer.json` is
7.0 MB). `max_depth` cannot be set above 256,
which bounds the recursion of the parser, the destructor and the copy.
Duplicate keys are found by sorting a key index (O(n log n)); the same index
makes `find` a binary search. Numbers are converted in the "C" locale.

Memory: a value costs tens of bytes and can be written in two input bytes.
Peak use measured for hostile documents of 1 to 4 MiB (arm64, Apple libc++,
growth in maximum resident size over the input size): up to 47 times for an
array of one-digit numbers, 35 times for `{"":0}` repeated, 32 times for
`{}`. Empty objects share one node; before that they reached 58 times. So a
document at the default limit can take about 750 MiB, a 4 MiB Safetensors
header about 190 MiB. The size limit is the bound.

Text from a file never reaches a message raw: `printable()` escapes control
bytes, invalid UTF-8 and bidirectional controls and cuts on a character
boundary. It is public so that a front end can use it for `ignored_keys`,
tensor names and paths, which the API returns as they are.

### 4. Safetensors

The published format (https://github.com/huggingface/safetensors), read
strictly. `SafetensorsFile` reads only the header at open and reads tensor data
on request with `pread()`, never mapping the file. `parse_safetensors` parses
an in-memory buffer and copies the header before parsing.

Rejected: a header length beyond the file or above 4 MiB by default (the
reference implementation allows 100,000,000 bytes, which by the ratio above
could take gigabytes before the header is rejected; the target's header is
32 KB for 290 tensors, and `SafetensorsLimits` can raise the limit); `-0` as
a dim or offset, as the reference does; a header that does not start with `{` or
is padded with anything but spaces; a `__metadata__` that is not a map of
strings; a tensor entry with anything but `dtype`, `shape` and
`data_offsets`; an unknown dtype; rank above 8; a negative or non-integer
dim or offset; a shape whose non-zero dims overflow `Dim` in bytes (also
when another dim is zero, so strides cannot overflow either); begin after
end; an end outside the file; a byte size that differs from shape times
dtype size; overlapping tensors; holes; trailing bytes.

Known dtypes: BOOL, U8, I8, U16, I16, U32, I32, U64, I64, F16, BF16, F32,
F64. The reference implementation knows more (sub-byte, FP8, complex); FORGE
rejects a file that uses one rather than guess its size.

Payloads need not be aligned. The API hands out bytes, and conversion reads
them with `memcpy`.

**Concurrent modification.** The size is checked at open. If the file is
then truncated by another process, reading past the new end throws `ParseError`
rather than raising SIGBUS. Unlinking the file leaves reads working through the
open descriptor. The remaining risk is a file rewritten in place while it
loads, which changes the weights silently. A model directory must not be
modified while it is being used.

POSIX only (`open`, `fstat`, `pread`); little-endian hosts only
(`static_assert`).

### 5. BF16 is converted at load

BF16 is the upper 16 bits of an IEEE binary32, so conversion is a 16-bit
shift of the bit pattern: exact for all 65536 values, NaN payloads and
subnormals included. F32 is copied. Other stored types have no conversion
(F16 is not needed by the target model).

The stored linear weights are `[out, in]`; ops::matmul wants `[in, out]`.
`transpose_to_f32` converts and transposes in 32x32 blocks into a buffer the
caller provides, for any range of source rows, so a loader can split one
tensor across threads.

### 6. Model configuration

One architecture: `Qwen2ForCausalLM` (`model_type` `qwen2`, `hidden_act`
`silu`). Everything that changes the math is required or checked, and an
error names the key and the value:

- sizes are positive, bounded, and at most 2^40 parameters in total;
  `num_key_value_heads` divides `num_attention_heads`; `head_dim`, when
  present, equals `hidden_size / num_attention_heads`, which must be even;
- `use_sliding_window: true`, any `layer_types` entry other than
  `full_attention`, any rotary setting other than the default type and
  `rope_theta`, `attention_bias` with any value, `qkv_bias: false`,
  `mlp_bias: true` and `quantization_config` are rejected.

`attention_bias` is rejected whatever its value: `false` would mean no q/k/v
bias, `true` would add an o bias in other architectures, and Qwen2 has
neither setting.

Newer `transformers` spellings are read: `rope_parameters` (flat form),
`layer_types`, `dtype`.

**Unrecognised keys are accepted and listed** in `ignored_keys`, so that a
new informational key does not make a model unloadable and the CLI can show
what was not read. The cost: a future key that does change the math would be
ignored with only that notice.

#### What `transformers` 5.27.1 reads

Every config attribute found on the Qwen2 path: `configuration_qwen2.py`,
`modeling_qwen2.py`, `masking_utils.py`, `modeling_rope_utils.py`,
`configuration_utils.py`, the attention dispatch and weight loading in
`modeling_utils.py`, and `generate()`. Found by searching those files for
config reads; a newer `transformers` needs the search repeated.

**Required** (missing is an error):

| Key | Check |
|---|---|
| `architectures`, `model_type` | `Qwen2ForCausalLM`, `qwen2` |
| `hidden_act` | `silu` |
| `vocab_size`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `intermediate_size`, `max_position_embeddings` | bounds and divisibility above |
| `rms_norm_eps` | in (0, 1], non-zero as a float |
| `rope_theta`, at the top or in `rope_parameters` / `rope_scaling` | in (0, 1e12] |
| `tie_word_embeddings` | boolean |

**Checked** (optional; a value that changes the result is an error):

| Key | Accepted | Why |
|---|---|---|
| `head_dim` | the quotient | sets every projection width and the rotary dim |
| `rope_parameters`, `rope_scaling` | default type and theta only, not both | a non-empty `rope_scaling` replaces `rope_parameters` |
| `use_sliding_window` | false | windowed mask |
| `layer_types` | all `full_attention` | picks the mask per layer |
| `is_causal` | true or absent | anything else, `null` included, builds a bidirectional mask (`masking_utils.py`) |
| `is_encoder_decoder` | false | changes what `generate()` feeds the model |
| `per_layer_config` | null | overrides any attribute per layer |
| `text_config`, `decoder`, `generator` | null | `get_text_config()` would use them instead of this config |
| `quantization_config` | null | changes how weights are read |
| `transformers_weights` | null | loads a different weights file |
| `bos_token_id`, `eos_token_id` | inside the vocabulary | stop condition |
| `qkv_bias` | true | not read by the Qwen2 path; false claims a layout FORGE does not build |
| `mlp_bias` | false | not read by the Qwen2 path; true claims a different layout |
| `attention_bias` | null only | not read by the Qwen2 path; either value claims a different layout |

**Harmless** (accepted, not listed in `ignored_keys`):

| Key | Reason |
|---|---|
| `sliding_window`, `max_window_layers` | cleared or unused while `use_sliding_window` is false |
| `attention_dropout` | applied in training only |
| `initializer_range` | weight initialisation; weights come from the file |
| `pad_token_id` | marks the embedding's padding row, which only affects training; FORGE does not pad |
| `use_cache` | same values with and without a KV cache |
| `torch_dtype`, `dtype` | compute precision in `transformers`; FORGE computes in F32 by design and the file states each tensor's type |
| `attn_implementation`, `_attn_implementation`, `experts_implementation`, `_experts_implementation` | choice of kernel for the same operation |
| `output_attentions`, `output_hidden_states`, `return_dict`, `tie_last_hidden_states` | what the Python API returns |
| `chunk_size_feed_forward` | not read by Qwen2 |
| `fusion_config`, `distributed_config`, `gradient_checkpointing` | kernel fusion, parallelism and training in the Python loader |
| `mlp_layer_types` | validated only; Qwen2 does not compute with it |
| `partial_rotary_factor` | the default rotary embedding of Qwen2 uses the whole head |
| `id2label`, `label2id`, `num_labels`, `problem_type` | classification heads |
| `name_or_path`, `_name_or_path`, `_commit_hash`, `transformers_version` | bookkeeping |

Sampling parameters written into `config.json` (`temperature` and the like)
are dropped by `transformers` when it builds the config; FORGE lists them in
`ignored_keys`.

`generation_config.json`: every field optional and range-checked. Sampling
keys FORGE does not implement appear in `ignored_keys`; `_from_model_config`,
`output_attentions`, `output_hidden_states` and `use_cache` are known to be
harmless.
