#!/usr/bin/env python3
"""Write tests/data/tokenizer/ from the model's tokenizer.json.

  tokenizer.json       the model's file with a cut vocabulary and merge list
  cases.json           what the reference answers with that small tokenizer
  qwen_cases.json      what it answers with the full one (opt-in test)
  rules_*.json         overlapping added tokens, and the reference's ids
  unicode_digests.json NFC and splitting of every code point, from the reference

The model's tokenizer files are Apache-2.0 (Qwen2.5-0.5B-Instruct).

Usage: make_tokenizer_fixture.py --model DIR     (run with `python -I`)
"""

import argparse
import json
import pathlib
import random
import sys

from tokenizers import Regex, Tokenizer, normalizers, pre_tokenizers

# -I leaves this script's directory out of sys.path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compare_tokenizer as ct  # noqa: E402
import gen_unicode_tables as tables  # noqa: E402

BASE_MERGES = 1500
CASE_BUDGET = 1500
# The model's Split pattern.
SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+"
)

# Text the small tokenizer should still build long tokens for.
SEED_TEXT = [
    "Hello, world! The quick brown fox jumps over the lazy dog.",
    "I'm sure you're right; we've seen it's fine, they'll say he'd go, don't you?",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
    "def main():\n    return 0\n\n    for i in range(10):\n        print(i)",
    "Привет мир. Γειά σου κόσμε. مرحبا بالعالم. שלום עולם.",
    "नमस्ते दुनिया। สวัสดีชาวโลก. வணக்கம் உலகம். 안녕하세요 세계.",
    "你好，世界！我们今天学习中文。こんにちは世界、カタカナ。",
    "naïve café über straße 2024-12-25 3.14159 \U0001F600\U0001F44D",
    "<tool_call>\n{\"name\": \"f\"}\n</tool_call> <|object_ref_start|> <|<| |>|>",
    # Fullwidth "10" and "20" are single tokens, but digits are split one by
    # one: these show a splitter that groups them.
    "\uff11\uff10 \uff12\uff10",
]


def cut(model_dir):
    full = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab, merges = full["model"]["vocab"], full["model"]["merges"]
    rules = [m.split(" ") if isinstance(m, str) else m for m in merges]
    builder = {a + b: i for i, (a, b) in enumerate(rules)}

    keep = set(range(BASE_MERGES))

    def need(token):
        i = builder.get(token)
        if i is not None:
            keep.add(i)
            need(rules[i][0])
            need(rules[i][1])

    reference = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    for text in SEED_TEXT:
        for token in reference.encode(text, add_special_tokens=False).tokens:
            need(token)
    # Tokens the reference never produces for these characters, kept so that
    # wrong splitting would.
    alphabet = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    for word in ("\uff11\uff10", "\uff12\uff10"):
        need(alphabet.pre_tokenize_str(word)[0][0])

    tokens = set(pre_tokenizers.ByteLevel.alphabet())
    tokens.update(rules[i][0] + rules[i][1] for i in keep)
    ordered = sorted(tokens, key=vocab.__getitem__)

    small = dict(full)
    small["model"] = dict(full["model"])
    small["model"]["vocab"] = {t: i for i, t in enumerate(ordered)}
    small["model"]["merges"] = [merges[i] for i in sorted(keep)]
    small["added_tokens"] = [dict(t, id=len(ordered) + i) for i, t in enumerate(full["added_tokens"])]
    return small


def short_corpus():
    """A spread of the comparison corpus without its long cases."""
    rng = random.Random(1812)
    fixed = []
    for s in ct.SPACES + ct.CONTRACTIONS + ct.MARKERS + ct.NEAR_MARKERS + ct.EMOJI:
        fixed += [s, "a" + s + "a", " " + s + s + " "]
    fixed += ct.CODE + SEED_TEXT
    # One case for each behaviour that is easy to get wrong.
    fixed += [
        "1234567", "x\u00b2\u00bd", "a  b", "a   ", "a \n\n  b", " \r\n \t x", "  \n  ", "can'\u017f",
        "CAN'T", "e\u0301", "A\u030a", "\u1100\u1161\u11a8", "\uac00\u11a7", "\U000105d2\u0307",
        "\U00011935\U00011930", "a\u0315\u0897", "a\u0315\u0316", "aaaaaaaaaaaa", "a" * 301,
        "\u4e00" * 101, "",
    ]
    yield from (s.encode("utf-8") for s in fixed)
    for _ in range(100):
        yield ct.random_bytes(rng)
    for _ in range(CASE_BUDGET - len(fixed) - 100):
        yield "".join(ct.text_piece(rng) for _ in range(rng.choice((1, 2, 3, 5)))).encode("utf-8")


def answers(tokenizer, decode_count):
    encodes = []
    for raw in short_corpus():
        try:
            case = {"text": raw.decode("utf-8")}
        except UnicodeDecodeError:
            case = {"hex": raw.hex()}
        text = raw.decode("utf-8", "replace")
        tokenizer.encode_special_tokens = False
        case["ids"] = tokenizer.encode(text, add_special_tokens=False).ids
        tokenizer.encode_special_tokens = True
        plain = tokenizer.encode(text, add_special_tokens=False).ids
        if plain != case["ids"]:
            case["ids_plain"] = plain
        encodes.append(case)

    size = tokenizer.get_vocab_size()
    markers = sorted(tokenizer.get_added_tokens_decoder())
    decodes = []
    for ids in ct.decode_cases(decode_count, size, markers):
        decodes.append(
            {
                "ids": ids,
                "skip": tokenizer.decode(ids, skip_special_tokens=True),
                "keep": tokenizer.decode(ids, skip_special_tokens=False),
            }
        )
    return {"encode": encodes, "decode": decodes}


def added_token_rules(full):
    """A byte-only tokenizer whose added tokens overlap: the longest match wins,
    and a special token that is skipped is not searched for other tokens."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokens = [("<a", False), ("<a>", False), ("<b", False), ("<b>", True), ("<|inner|>", True), ("inner", False)]
    small = dict(full)
    small["model"] = dict(full["model"], vocab={t: i for i, t in enumerate(alphabet)}, merges=[])
    small["added_tokens"] = [
        {"id": len(alphabet) + i, "content": content, "single_word": False, "lstrip": False,
         "rstrip": False, "normalized": False, "special": special}
        for i, (content, special) in enumerate(tokens)
    ]
    reference = Tokenizer.from_str(json.dumps(small))
    texts = [
        "<a>", "<a", "x<a>y", "x<ay", "<a><a<a>>", "<b>", "<b", "x<b>y<b", "<b><b",
        "<|inner|>", "inner", "<|inner|>inner", "a<|inner|>z", "<|inner|", "<<|inner|>>",
    ]
    cases = []
    for text in texts:
        case = {"text": text}
        reference.encode_special_tokens = False
        case["ids"] = reference.encode(text, add_special_tokens=False).ids
        reference.encode_special_tokens = True
        case["ids_plain"] = reference.encode(text, add_special_tokens=False).ids
        cases.append(case)
    return small, cases


def fnv1a(chunks):
    h = 0xCBF29CE484222325
    for chunk in chunks:
        for byte in chunk:
            h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def sample_code_points():
    """Both sides of every edge of the reference's classes and NFC data, and
    every 257th code point: what sanitizer builds check instead of everything."""
    letters, numbers, spaces, ccc, decompositions, _, unsafe = tables.generate()
    edges = []
    for cps in (letters, numbers, spaces, unsafe, decompositions):
        edges += tables.ranges(cps)
    for value in set(ccc.values()):
        edges += tables.ranges(c for c in ccc if ccc[c] == value)
    sample = set(range(0, 0x110000, 257))
    for first, last in edges:
        sample.update((first - 1, first, last, last + 1))
    return sorted(sample.intersection(ct.SCALARS))


def unicode_digests():
    """The contexts must match tests/text/unicode_test.cpp and pretokenize_test.cpp."""
    nfc = normalizers.NFC().normalize_str
    split = pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated").pre_tokenize_str

    def normalized(code_points):
        for c in code_points:
            ch = chr(c)
            for s in (ch, "a" + ch + "\u0301", ch + "\u0316\u0301", "\u1100" + ch):
                yield nfc(s).encode("utf-8") + b"\0"

    def pieces(code_points):
        for c in code_points:
            ch = chr(c)
            for s in (ch, "a" + ch + "b", " " + ch + " ", "'" + ch + "a", "1" + ch + "!", "  " + ch):
                yield bytes(len(p.encode("utf-8")) for p, _ in split(s)) + b"\0"

    sample = sample_code_points()
    return {
        "nfc": fnv1a(normalized(ct.SCALARS)),
        "split": fnv1a(pieces(ct.SCALARS)),
        "nfc_sample": fnv1a(normalized(sample)),
        "split_sample": fnv1a(pieces(sample)),
        "sample": sample,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=pathlib.Path, required=True)
    args = p.parse_args()
    out = pathlib.Path(__file__).resolve().parent.parent / "tests/data/tokenizer"
    out.mkdir(parents=True, exist_ok=True)

    def write(name, value):
        path = out / name
        path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print("%-22s %8d bytes" % (name, path.stat().st_size))

    write("tokenizer.json", cut(args.model))
    write("cases.json", answers(Tokenizer.from_file(str(out / "tokenizer.json")), 500))
    write("qwen_cases.json", answers(Tokenizer.from_file(str(args.model / "tokenizer.json")), 500))
    rules, rule_cases = added_token_rules(json.loads((args.model / "tokenizer.json").read_text(encoding="utf-8")))
    write("rules_tokenizer.json", rules)
    write("rules_cases.json", rule_cases)
    write("unicode_digests.json", unicode_digests())


if __name__ == "__main__":
    main()
