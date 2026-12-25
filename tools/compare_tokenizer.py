#!/usr/bin/env python3
"""Compare FORGE's tokenizer with the reference, case for case.

Builds a deterministic corpus, encodes and decodes it with
`tokenizers.Tokenizer.from_file`, with transformers' AutoTokenizer and with the
C++ case runner (tests/text/tokenizer_cases.cpp), and counts differences. The
target is none.

Usage: compare_tokenizer.py --model DIR --runner PATH --work DIR [--cases N]
DIR holds tokenizer.json (and, for AutoTokenizer, the other tokenizer files).
Run it with `python -I`. Versions: tools/requirements-validation.txt.
"""

import argparse
import array
import itertools
import os
import pathlib
import random
import struct
import subprocess
import sys
import unicodedata

os.environ["HF_HUB_OFFLINE"] = "1"

SCALARS = [c for c in range(0x110000) if not 0xD800 <= c < 0xE000]


def span(first, last):
    return [chr(c) for c in range(first, last + 1) if not 0xD800 <= c < 0xE000]


SCRIPTS = {
    "latin": list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") + span(0xC0, 0x24F),
    "combining": span(0x300, 0x36F) + span(0x1AB0, 0x1AFF) + span(0x1DC0, 0x1DFF) + span(0x20D0, 0x20FF),
    "greek": span(0x370, 0x3FF) + span(0x1F00, 0x1FFF),
    "cyrillic": span(0x400, 0x52F),
    "hebrew": span(0x591, 0x5F4) + span(0xFB1D, 0xFB4F),
    "arabic": span(0x600, 0x6FF) + span(0x8D0, 0x8FF),
    "devanagari": span(0x900, 0x97F),
    "indic": span(0x980, 0xDFF),
    "tamil": span(0xB80, 0xBFF),
    "thai": span(0xE00, 0xE5B),
    "tibetan": span(0xF00, 0xFDA),
    "myanmar": span(0x1000, 0x109F),
    "jamo": span(0x1100, 0x11FF) + span(0x3130, 0x318F) + span(0xA960, 0xA97F) + span(0xD7B0, 0xD7FF),
    "syllables": span(0xAC00, 0xD7A3),
    "chinese": span(0x4E00, 0x9FFF) + span(0x3400, 0x3500) + span(0x20000, 0x20100),
    "japanese": span(0x3041, 0x30FF) + span(0xFF66, 0xFF9F),
    "compatibility": span(0xF900, 0xFAFF) + span(0x2F800, 0x2FA1D) + span(0x2100, 0x214F),
    "newer": span(0x105C0, 0x105F3) + span(0x11380, 0x113E2) + span(0x11900, 0x11959)
    + span(0x16D40, 0x16D79) + span(0x16100, 0x16139) + span(0x1E5D0, 0x1E5FF)
    + span(0x2EBF0, 0x2EC00) + span(0x31350, 0x31360) + span(0x323B0, 0x323C0),
}
EMOJI = [
    "\U0001F600", "\U0001F468\u200d\U0001F469\u200d\U0001F467", "\U0001F44D\U0001F3FD",
    "\U0001F1EF\U0001F1F5", "\u2764\ufe0f", "#\ufe0f\u20e3", "\U0001F3F3\ufe0f\u200d\U0001F308",
    "\U0001F9D1\U0001F3FF\u200d\U0001F4BB", "\u263a", "\U0001FAE9",
]
# White_Space, and the characters that are often taken for it.
SPACES = [chr(c) for c in (9, 10, 11, 12, 13, 32, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B),
                           0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0x1C, 0x1D, 0x1E, 0x1F,
                           0x180E, 0x200B, 0x2060, 0xFEFF)]
DIGITS = [chr(z + i) for z in (0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xE50, 0xF20, 0x1040,
                               0xFF10, 0x104A0, 0x11066, 0x1D7CE, 0x10D40, 0x116D0)
          for i in range(10)] + list("\u00b2\u00bd\u2160\u2169\u3007\u2460\u4e09\u96f6")
CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'\u017f", "'S", "'T", "'RE", "'Re",
                "'rE", "'VE", "'M", "'LL", "'Ll", "'D", "\u2019s", "'", "''s", "'r", "'l", "'v",
                "'st", "'\ufb05", "'\u212a", "'x"]
CODE = [
    "def f(x):\n    return x ** 2  # square\n", "for (int i = 0; i < n; ++i) {\n\tsum += a[i];\n}\r\n",
    "SELECT * FROM t WHERE id = 42;", "fn main() -> Result<(), E> { Ok(()) }",
    "<div class=\"a\">&amp;</div>", "if x != y && z >= 0x1F:\n        pass\n\n\n",
    "const f = async (a) => await a?.b ?? `v=${a}`;", "#include <vector>\n#define N 100000\n",
    "{\"key\": [1.5e-3, null, true]}", "$ rm -rf ./build && cmake -S . -B build\n",
]
WORDS = ["the", "Tokenizer", "hello", "world", "I", "you", "don", "can", "we", "naïve", "café",
         "ß", "İstanbul", "ǅ", "ﬁne", "Ωmega", "über", "straße", "ĳ", "Å"]
MARKERS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_pad|>", "<|object_ref_start|>",
           "<tool_call>", "</tool_call>", "<|fim_prefix|>", "<|repo_name|>", "<|file_sep|>"]
NEAR_MARKERS = ["<|im_start|", "|im_end|>", "<|IM_START|>", "<| im_end |>", "<|im_start|\u0338>",
                "<tool_call >", "<<|im_end|>>", "<|im_<|im_end|>end|>", "<|endoftext|\u0301>",
                "<|im_start|>\u0301", "e<|im_end|>\u0301", "<", "<|", "|>", "<tool_", "</tool_call"]


def text_piece(rng):
    kind = rng.randrange(15)
    if kind == 0:
        pool = SCRIPTS[rng.choice(list(SCRIPTS))]
        return "".join(rng.choice(pool) for _ in range(rng.randint(1, 8)))
    if kind == 1:  # a base letter with a stack of marks
        base = rng.choice(SCRIPTS[rng.choice(["latin", "greek", "cyrillic", "devanagari", "indic", "arabic"])])
        marks = SCRIPTS[rng.choice(["combining", "combining", "devanagari", "indic", "arabic", "hebrew",
                                    "thai", "tibetan", "myanmar", "newer"])]
        return base + "".join(rng.choice(marks) for _ in range(rng.randint(1, 5)))
    if kind == 2:  # conjoining jamo sequences, and syllables followed by jamo
        lv = chr(0x1100 + rng.randrange(20)) + chr(0x1160 + rng.randrange(23))
        head = rng.choice([lv, rng.choice(SCRIPTS["syllables"])])
        return head + rng.choice(["", chr(0x11A7 + rng.randrange(30))])
    if kind == 3:
        return rng.choice(EMOJI)
    if kind == 4:
        return rng.choice(CODE)
    if kind in (5, 6):
        chars = [rng.choice(SPACES[:6])] if rng.random() < 0.5 else SPACES
        return "".join(rng.choice(chars if rng.random() < 0.7 else SPACES) for _ in range(rng.randint(1, 6)))
    if kind == 7:
        return "".join(rng.choice(["\r", "\n", "\r\n", " ", "\t"]) for _ in range(rng.randint(1, 8)))
    if kind == 8:
        return "".join(rng.choice(DIGITS) for _ in range(rng.randint(1, 9)))
    if kind == 9:
        return rng.choice(CONTRACTIONS)
    if kind == 10:
        return rng.choice(WORDS) + rng.choice(["", " ", "'s", ",", ".", "!\n"])
    if kind == 11:
        return rng.choice(MARKERS if rng.random() < 0.6 else NEAR_MARKERS)
    if kind == 12:
        return "".join(chr(rng.choice(SCALARS)) for _ in range(rng.randint(1, 5)))
    if kind == 13:
        return "".join(chr(rng.randrange(33, 127)) for _ in range(rng.randint(1, 6)))
    return " " + rng.choice(WORDS)


def random_bytes(rng):
    n = rng.randint(1, 24)
    if rng.random() < 0.5:
        return rng.randbytes(n)
    # Damaged UTF-8: cut, overlong, surrogate and out-of-range sequences.
    bad = [b"\xc0\xaf", b"\xe0\x80\x80", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xf0\x9f\x98",
           b"\xe4\xb8", b"\x80", b"\xff", b"\xc3", b"\xf5"]
    parts = []
    for _ in range(rng.randint(1, 5)):
        parts.append(rng.choice([rng.choice(bad), text_piece(rng).encode("utf-8")]))
    return b"".join(parts)


def corpus(count, seed=18):
    """Yield the text cases as bytes. Deterministic for a given count and seed."""
    rng = random.Random(seed)
    yield b""
    for s in SPACES + CONTRACTIONS + MARKERS + NEAR_MARKERS + EMOJI + CODE:
        for text in (s, "a" + s, s + "a", " " + s, s + s + "  ", "1" + s + "\n"):
            yield text.encode("utf-8")
    # Every pair and short triple of the characters the pattern tells apart.
    classes = ["a", "Z", "1", " ", "\n", "\r", "\t", "\u00a0", "'", "s", "l", "!", "\u017f", "\u0301", "\u4e00"]
    for a in classes:
        for b in classes:
            for c in classes:
                yield (a + b + c).encode("utf-8")
                yield ("'" + a + b + c).encode("utf-8")
    # Every pair of digits of one script. The vocabulary has merges across some
    # of them (fullwidth "10"), which a splitter that groups digits would use.
    for zero in range(0, len(DIGITS) - 9, 10):
        for a in DIGITS[zero : zero + 10]:
            for b in DIGITS[zero : zero + 10]:
                yield (a + b).encode("utf-8")
    # Long inputs without a break.
    for unit in ("a", "\u4e00", " ", "\n", "1", "!", "ab", " \n", "\u0301", "'s", "e\u0301", "\uac00", "<", "<|im_start|>"):
        for n in (100, 1000, 20000):
            yield (unit * n).encode("utf-8")
    for unit in ("a", "\u4e00"):
        yield (unit * (1 << 20)).encode("utf-8")
    for _ in range(count // 20):
        yield random_bytes(rng)
    for _ in range(count):
        yield "".join(text_piece(rng) for _ in range(rng.choice((1, 2, 3, 3, 4, 5, 8, 16)))).encode("utf-8")


def every_code_point():
    for c in SCALARS:
        ch = chr(c)
        yield ch.encode("utf-8")
        yield ("a" + ch + "b").encode("utf-8")
        yield (" " + ch + " ").encode("utf-8")
        yield ("'" + ch).encode("utf-8")


def nfc_sequences(count, seed=21):
    """Short strings drawn only from characters that NFC can act on."""
    rng = random.Random(seed)
    pool = set()
    firsts = []
    for c in SCALARS:
        parts = unicodedata.decomposition(chr(c)).split()
        if parts and not parts[0].startswith("<"):
            pool.add(chr(c))
            pool.update(chr(int(x, 16)) for x in parts)
            firsts.append(chr(int(parts[0], 16)))
        if unicodedata.combining(chr(c)):
            pool.add(chr(c))
    pool.update(span(0x1100, 0x1112) + span(0x1161, 0x1176) + span(0x11A7, 0x11C3))
    pool.update(["a", " ", "\uac00", "\uac01", "\ud7a3"])
    marks = [c for c in sorted(pool) if unicodedata.combining(c)]
    pool = sorted(pool)
    for _ in range(count):
        s = "".join(
            rng.choice(marks if rng.random() < 0.4 else pool) if rng.random() < 0.8 else rng.choice(firsts)
            for _ in range(rng.randint(2, 7))
        )
        yield s.encode("utf-8")


def pattern_sequences(length=5):
    """Every string up to `length` over one character of each kind the pattern knows."""
    kinds = ["a", "s", "l", "1", " ", "\n", "\r", "\u3000", "'", "!", "\u017f", "\u0301", "\u4e00"]
    for n in range(2, length + 1):
        for combo in itertools.product(kinds, repeat=n):
            yield "".join(combo).encode("utf-8")


def decode_cases(count, table_size, markers, seed=19):
    rng = random.Random(seed)
    special_first = min(markers)

    def one_id():
        r = rng.random()
        if r < 0.55:
            return rng.randrange(table_size)
        if r < 0.80:
            return rng.randrange(0, 700)  # single bytes and short pieces
        if r < 0.90:
            return rng.choice(markers)
        if r < 0.95:
            return rng.randrange(special_first, table_size + 600)  # the model's gap
        return rng.choice([table_size - 1, table_size, 151935, 151936, 2**31 - 1])

    for _ in range(count):
        yield [one_id() for _ in range(rng.choice((0, 1, 2, 3, 5, 8, 20, 60)))]


def run(runner, model, work, name, cases):
    """cases: (operation, bytes or ids). Returns the results in order."""
    inp, out = work / (name + ".cases"), work / (name + ".results")
    with inp.open("wb") as f:
        for op, payload in cases:
            if op <= 1:
                f.write(struct.pack("<BI", op, len(payload)) + payload)
            else:
                f.write(struct.pack("<BI", op, len(payload)) + array.array("i", payload).tobytes())
    subprocess.run([runner, str(model / "tokenizer.json"), str(inp), str(out)], check=True)
    data = out.read_bytes()
    pos = 0
    for op, _ in cases:
        (n,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if op <= 1:
            yield array.array("i", data[pos : pos + 4 * n]).tolist()
            pos += 4 * n
        else:
            yield data[pos : pos + n]
            pos += n
    assert pos == len(data)


class Tally:
    def __init__(self):
        self.counts = {}

    def check(self, name, got, expected, case):
        total, wrong = self.counts.get(name, (0, 0))
        if got != expected:
            if wrong < 5:
                print("MISMATCH %s: case %r\n  got      %r\n  expected %r"
                      % (name, case[:200], got[:60], expected[:60]))
            wrong += 1
        self.counts[name] = (total + 1, wrong)

    def report(self):
        for name, (total, wrong) in self.counts.items():
            print("%-44s %9d cases %6d mismatches" % (name, total, wrong))
        return sum(wrong for _, wrong in self.counts.values())


def batched(items, n):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=pathlib.Path, required=True)
    p.add_argument("--runner", required=True)
    p.add_argument("--work", type=pathlib.Path, required=True)
    p.add_argument("--cases", type=int, default=220000)
    p.add_argument("--no-transformers", action="store_true")
    p.add_argument("--no-code-points", action="store_true")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)

    from tokenizers import Tokenizer

    reference = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    auto = None
    if not args.no_transformers:
        from transformers import AutoTokenizer

        auto = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    tally = Tally()
    sizes = [0]

    def encode_suite(name, texts, parse_special, with_auto):
        reference.encode_special_tokens = not parse_special
        for batch in batched(texts, 100000):
            sizes[0] += sum(len(t) for t in batch)
            strings = [t.decode("utf-8", "replace") for t in batch]
            expected = [e.ids for e in reference.encode_batch_fast(strings, add_special_tokens=False)]
            got = run(args.runner, args.model, args.work, "encode",
                      [(0 if parse_special else 1, t) for t in batch])
            others = None
            if with_auto:
                others = auto(strings, add_special_tokens=False,
                              split_special_tokens=not parse_special)["input_ids"]
            for i, ids in enumerate(got):
                tally.check("encode %s, parse_special=%s" % (name, parse_special), ids, expected[i], batch[i])
                if others is not None:
                    tally.check("reference vs AutoTokenizer, %s %s" % (name, parse_special),
                                others[i], expected[i], batch[i])

    for parse_special in (True, False):
        encode_suite("corpus", corpus(args.cases), parse_special, auto is not None)
    if not args.no_code_points:
        encode_suite("code points", every_code_point(), True, auto is not None)
    encode_suite("NFC sequences", nfc_sequences(4 * args.cases), True, False)
    encode_suite("pattern sequences", pattern_sequences(), True, False)
    text_bytes = sizes[0]

    table_size = reference.get_vocab_size(with_added_tokens=True)
    markers = sorted(reference.get_added_tokens_decoder())
    decodes = list(decode_cases(60000, table_size, markers))
    # And the ids of real text, so streams cross character boundaries.
    reference.encode_special_tokens = False
    for t in corpus(20000, seed=20):
        ids = reference.encode(t.decode("utf-8", "replace"), add_special_tokens=False).ids
        decodes.append(ids[:200])
    decodes += [[i] for i in range(table_size)]
    for skip in (True, False):
        expected = [s.encode("utf-8") for s in reference.decode_batch(decodes, skip_special_tokens=skip)]
        ops = (2, 4) if skip else (3, 5)
        for op, label in zip(ops, ("decode", "stream decode")):
            got = run(args.runner, args.model, args.work, "decode", [(op, ids) for ids in decodes])
            for i, text in enumerate(got):
                tally.check("%s, skip_special=%s" % (label, skip), text, expected[i], decodes[i])
        if auto is not None:
            for i, s in enumerate(auto.batch_decode(decodes, skip_special_tokens=skip)):
                tally.check("reference vs AutoTokenizer decode, %s" % skip, s.encode("utf-8"),
                            expected[i], decodes[i])

    print("encoded input: %d bytes over all encode suites" % text_bytes)
    wrong = tally.report()
    print("total mismatches: %d" % wrong)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
