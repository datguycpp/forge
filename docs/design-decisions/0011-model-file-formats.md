# 0011 — Model file formats, trust model and error policy

Status: proposed (F-17).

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

Limits: 64 MiB and 64 levels by default. `max_depth` cannot be set above 256,
which bounds the recursion of the parser, the destructor and the copy.
Duplicate keys are found by sorting a key index (O(n log n)); the same index
makes `find` a binary search. Numbers are converted in the "C" locale.

Memory: a value costs tens of bytes and can be written in two input bytes, so
a hostile file at the size limit can make the tree many times its own size.
The size limit is the bound.

### 4. Safetensors

The published format (https://github.com/huggingface/safetensors), read
strictly. The file is mapped read-only; tensor data is never copied. The
header is copied before parsing.

Rejected: a header length beyond the file or above 100,000,000 bytes (the
reference implementation's limit); a header that does not start with `{` or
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

**Truncation while mapped.** The size is checked at open. If the file is then
truncated by another process, touching a page past the new end raises
SIGBUS and the process dies. Rewriting in place changes the weights
silently (`MAP_PRIVATE` does not promise a snapshot). This is accepted: the
alternative is reading the whole file into anonymous memory, which doubles
the footprint during load and does not protect against a change during the
read. A model directory must not be modified while it is being used.

POSIX only (`open`, `fstat`, `mmap`); little-endian hosts only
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

Keys known not to affect inference: `attention_dropout`, `initializer_range`,
`use_cache`, `torch_dtype`, `dtype`, `transformers_version`, `_name_or_path`,
`pad_token_id`, and `sliding_window` and `max_window_layers` (inert while
`use_sliding_window` is false).

`generation_config.json`: every field optional and range-checked. Sampling
keys FORGE does not implement appear in `ignored_keys`.
