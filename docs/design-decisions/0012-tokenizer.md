# ADR 0012: Tokenizer (F-18)

Status: accepted (F-18). Implemented in `text/` (target `forge::text`).

## Decision

FORGE reads the model's own `tokenizer.json` and implements exactly the
pipeline that Qwen2.5-0.5B-Instruct's file describes. The reference is the
`tokenizers` library (0.23.3): the same ids for the same bytes. There is no
general regex engine and no general tokenizer framework.

## What is implemented

In order:

1. **Input.** Bytes. Ill-formed UTF-8 is replaced with U+FFFD, one per maximal
   subpart (Python's `bytes.decode("utf-8", "replace")`).
2. **Added tokens**, matched on the text before normalization, leftmost then
   longest. The text between them is processed segment by segment. A special
   token that is not parsed is not searched for shorter tokens inside it.
3. **Normalizer:** NFC.
4. **Split** with the pattern
   `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
   behaviour Isolated, matched by hand (`text/src/pretokenize.cpp`). The first
   alternative that matches wins, as in a backtracking engine. U+017F (long s)
   matches `s` in the case-insensitive group.
5. **Byte-level BPE:** the lowest merge rank first, the leftmost pair among
   equal ranks. A heap over a linked list: O(n log n) in the length of a piece.
   There is no word cache and no mutable state after loading, so const members
   are thread-safe.

No lookup keyed on data from the file uses a hash table. A file can make keys
collide: with the merges in a `std::unordered_map`, a crafted 8 MB file of
200,000 merges took 28 s to load against 0.29 s for an ordinary one. Merges are
indexed by their left id and searched by their right one; the vocabulary, added
tokens and their trie are ordered containers.

## Unicode versions

The reference mixes two Unicode versions, neither of them Python's (15.1). FORGE
follows the reference.

| Data | Version | Consequence |
|---|---|---|
| `\p{L}`, `\p{N}`, `\s` (its regex engine) | 16.0 | U+1C89 is a letter; U+001C to U+001F are not white space |
| NFC (its normalization code) | 9.0 | compositions and combining classes added later do not exist, e.g. U+11935 U+11930 stays two code points |

`tools/gen_unicode_tables.py` reads every table off the library's behaviour over
all code points and writes `text/src/unicode_tables.inc`. It asserts the two
versions, so an upgrade of the reference that changes them stops the generator.
Regenerate the tables, the fixtures and re-run the comparison together.

## Special tokens and `parse_special`

A token with `"special": true` in the file is special (14 of the 22 added
tokens). With `parse_special = false` their text is ordinary text: it is
normalized, split and encoded together with its surroundings, so text from a
user cannot produce `<|im_start|>` or `<|im_end|>`. Matching still runs over
all added tokens first, and a special match only loses its cut, which is what
the reference does.

**The guarantee is the code's, not the file's:** with `parse_special = false`,
`encode` never returns a special id, for any input and any file that loads. A
special added token whose text is in the base vocabulary is refused. Such a
token takes the vocabulary's id, which BPE can produce from ordinary text (an
`ab` special with a merge `a b`, or a single-byte special `x`). The reference
**accepts** those files and returns the special id for that text; FORGE differs
on purpose. All other special tokens get ids above the vocabulary, which only
the added-token match can emit. F-21 relies on this as the boundary against
chat-marker injection.

**Added tokens that are not special are still recognised** (`<tool_call>`,
`</tool_call>`, the FIM, repository and file markers), as in the reference with
`split_special_tokens=True`. A caller that must keep user text from producing
those has to filter them itself.

## Decoding

- Token bytes are concatenated and then read as UTF-8 with the same replacement
  rule as the input.
- `skip_special` drops special tokens only.
- A negative id throws `std::invalid_argument`.
- An id with no token adds nothing, as in the reference. This covers the ids
  between the tokenizer's table (151665 entries) and the model's `vocab_size`
  (151936), which sampling can produce. The tokenizer does not know the model's
  vocabulary size, so it treats every larger id the same way.
- `StreamDecoder` holds back only a valid, incomplete UTF-8 sequence (at most 3
  bytes). Its pieces plus `finish()` equal `decode` of the same ids.

## Refusal policy

A file is loaded only if everything in it that can change ids or text is
implemented; otherwise `forge::formats::ParseError` names what is not. In
particular: any other normalizer, pre-tokenizer, pattern, decoder, model type or
model option; truncation or padding; unknown keys in those objects; added tokens
with `normalized`, `lstrip`, `rstrip` or `single_word`, or with content other
than printable ASCII without spaces (at most 256 bytes; the reference decodes
other content differently).

The data is checked too: vocabulary ids are exactly 0 to size-1, every entry is
in the byte-level alphabet, all 256 single bytes exist, every merge and its
result are in the vocabulary, no merge repeats, and each added token has the id
the reference would give it.

Limits: the file 16 MiB (Qwen2.5's is 7 MB); at most 16,384 added tokens, 256
bytes each and 1 MiB together (Qwen2.5 has 22). These limits do not bound memory
to the file's size: the JSON parser holds a node per value and can take 47 times
the text (ADR 0011). The model's file peaks at about 50 MB. File text in an error
message goes through `formats::printable`.

The `add_prefix_space`, `trim_offsets` and `use_regex` flags of the ByteLevel
decoder and post-processor are accepted with either boolean value: they concern offsets and
pre-tokenization, not ids or decoded text. On the ByteLevel pre-tokenizer,
`add_prefix_space` and `use_regex` must be false.

## Validation

`tools/compare_tokenizer.py` compares ids and decoded text with
`tokenizers.Tokenizer.from_file` and with transformers' `AutoTokenizer` (5.27.1).
For this model `AutoTokenizer` reads the vocabulary and merges from the same
`tokenizer.json` and builds the rest of the pipeline from its own code, so it is
a check of the pipeline settings and **not** an independent check of the data.

    python -I tools/compare_tokenizer.py --model $FORGE_MODEL_DIR \
        --runner <build>/forge_tokenizer_cases --work <scratch>

The result on macOS arm64 was no mismatch in any suite, and none between the two
references:

| Suite | Cases |
|---|---|
| Mixed corpus, `parse_special` true and false | 239,937 each |
| Every code point alone and in three contexts | 4,448,256 |
| Strings of characters NFC acts on | 880,000 |
| All strings of 2 to 5 pattern character classes | 402,220 |
| Decode and stream decode, `skip_special` true and false | 241,602 each |

`AutoTokenizer` was compared on the first two rows and on decoding.

Two parts of the pattern hardly show in ids with this vocabulary, so the
splitter is tested on its pieces as well, not only through ids:

- Grouping digits in threes changes the ids of 2 of 49,397 pairs of numbers
  (fullwidth "10" and "20").
- Dropping the long-s fold changed no id in 418,290 probes of `'ſ` followed by
  letters.

CI has no model. It checks a cut-down `tokenizer.json` with the same structure
against reference ids (`tests/data/tokenizer/`, written by
`tools/make_tokenizer_fixture.py`), and NFC and splitting of every code point
against digests taken from the reference. Sanitizer builds check a sample of the
code points (both sides of every table edge, and every 257th) and shorter long
inputs. With `FORGE_MODEL_DIR` set, one more test checks committed cases against
the full file.

The fixtures contain part of the model's vocabulary and merge list (Qwen2.5,
Apache-2.0).

## Not covered

Offsets, padding, truncation, pair encoding, training, and any other model's
tokenizer.
