"""Compare "forge-reference 1" directories (see reference_qwen2.py).

    python -I tools/compare_reference.py REF OTHER [OTHER ...]

For every stage (embedding, each layer, final norm) and for the logits, the
worst value over all prompts and positions of:

  max     max|d| / max|ref| over one prompt's whole stage
  L2      ||d|| / ||ref|| of one position
  trim    max|d| / max|ref| of one position without its TRIM largest |ref|
          channels, so that a few huge channels do not hide the others
  need    the atol_scale the criterion |d| <= atol_scale * max|ref| + rtol *
          |ref| (rtol 1e-5) needs, applied per position, to the whole position
          and to the trimmed one

and for the logits, argmax agreement. Needs NumPy only.
"""

import argparse
import pathlib
import sys

import numpy as np

RTOL = 1e-5
TRIM = 16  # the most channels above 20x the median seen at one position was 15


class Dump:
    def __init__(self, path):
        self.dir = pathlib.Path(path)
        lines = (self.dir / "manifest.txt").read_text().splitlines()
        assert lines[0] == "forge-reference 1", path
        self.dtype = {"dtype f64": "<f8", "dtype f32": "<f4"}[lines[1]]
        self.vocab, self.d, self.layers = map(int, lines[2].split()[1:])
        self.prompts = []
        for line in lines[3:]:
            fields = line.split()
            self.prompts.append((fields[1], [int(i) for i in fields[3:]]))
            assert len(self.prompts[-1][1]) == int(fields[2])

    def array(self, name, kind, shape):
        path = self.dir / f"{name}.{kind}"
        assert path.stat().st_size == np.prod(shape) * int(self.dtype[2]), path
        return np.memmap(path, self.dtype, "r", shape=shape)


class Worst:
    keys = ("max", "row", "l2", "trim", "need", "need_trim")

    def __init__(self):
        for k in self.keys:
            setattr(self, k, 0.0)

    def add(self, got, want, trim):
        """got, want: [positions, width] float64."""
        d = np.abs(got - want)
        a = np.abs(want)
        scale = a.max(axis=1, keepdims=True)
        # max: against the largest value of the call; row: of the position.
        self.max = max(self.max, float(d.max() / a.max()))
        self.row = max(self.row, float((d / scale).max()))
        self.l2 = max(
            self.l2, float((np.linalg.norm(d, axis=1) / np.linalg.norm(want, axis=1)).max())
        )
        self.need = max(self.need, float(((d - RTOL * a) / scale).max()))
        if trim and got.shape[1] > 4 * trim:  # not on the tiny models
            keep = np.argsort(a, axis=1)[:, :-trim]
            d = np.take_along_axis(d, keep, axis=1)
            a = np.take_along_axis(a, keep, axis=1)
            scale = a.max(axis=1, keepdims=True)
            self.trim = max(self.trim, float((d / scale).max()))
            self.need_trim = max(self.need_trim, float(((d - RTOL * a) / scale).max()))


def compare(ref, other, chunk=64):
    assert (other.vocab, other.d, other.layers) == (ref.vocab, ref.d, ref.layers)
    theirs = dict(other.prompts)
    stages = ["embedding"] + [f"layer {i}" for i in range(ref.layers)] + ["final norm"]
    hidden = [Worst() for _ in stages]
    logits = Worst()
    logit_abs = 0.0
    exact_embedding = True
    agree = total = 0
    disagreements = []
    min_gap = np.inf
    per_prompt = []
    for name, ids in ref.prompts:
        if name not in theirs:
            continue
        assert theirs[name] == ids, name
        s = len(ids)
        shape = (len(stages), s, ref.d)
        a, b = ref.array(name, "hidden", shape), other.array(name, "hidden", shape)
        for i in range(len(stages)):
            got, want = b[i].astype(np.float64), a[i].astype(np.float64)
            hidden[i].add(got, want, TRIM)
            if i == 0:
                exact_embedding &= bool(np.array_equal(got, want))
        x = ref.array(name, "logits", (s, ref.vocab))
        y = other.array(name, "logits", (s, ref.vocab))
        mine = Worst()
        mine_abs = 0.0
        mine_agree = 0
        for start in range(0, s, chunk):
            want = x[start : start + chunk].astype(np.float64)
            got = y[start : start + chunk].astype(np.float64)
            logits.add(got, want, 0)
            mine.add(got, want, 0)
            mine_abs = max(mine_abs, float(np.abs(got - want).max()))
            top = np.partition(want, -2, axis=1)[:, -2:]
            gap = top[:, 1] - top[:, 0]
            min_gap = min(min_gap, float(gap.min()))
            same = want.argmax(axis=1) == got.argmax(axis=1)
            mine_agree += int(same.sum())
            for p in np.flatnonzero(~same):
                disagreements.append((name, start + int(p), float(gap[p])))
        logit_abs = max(logit_abs, mine_abs)
        agree += mine_agree
        total += s
        per_prompt.append((name, s, mine_abs, mine.row, mine.l2, mine_agree))

    print(f"\n== {other.dir.name} against {ref.dir.name} ({total} positions)")
    print("stage        |     max      L2    trim |    need  need(trim)")
    for label, w in zip(stages, hidden):
        print(
            f"{label:<12} | {w.max:7.2e} {w.l2:7.2e} {w.trim:7.2e} | {w.need:7.2e} {w.need_trim:7.2e}"
        )
    print(f"embedding bit-identical: {exact_embedding}")
    print(
        f"logits: max|d| {logit_abs:.3e}, max|d|/max|ref| per position {logits.row:.3e}, "
        f"L2 {logits.l2:.3e}, need {logits.need:.3e}"
    )
    print(f"argmax agrees at {agree}/{total} positions; smallest top-two gap {min_gap:.3e}")
    for name, p, gap in disagreements:
        print(f"  disagrees: {name} position {p}, gap {gap:.3e}")
    print("prompt     S     max|d|   max|d|/max  L2       argmax")
    for name, s, mine_abs, rel, l2, n in per_prompt:
        print(f"{name:<9} {s:<5} {mine_abs:.3e} {rel:.3e}  {l2:.3e} {n}/{s}")


def massive_channels(ref):
    """How many channels per position stand far above the typical one."""
    print(f"\n== channels above 20x the median |value| of their position ({ref.dir.name})")
    for stage in (1, ref.layers // 2, ref.layers):
        counts, ratios = [], []
        for name, ids in ref.prompts:
            a = np.abs(ref.array(name, "hidden", (ref.layers + 2, len(ids), ref.d))[stage])
            median = np.median(a, axis=1, keepdims=True)
            counts.append((a > 20 * median).sum(axis=1))
            ratios.append((a / median).max(axis=1))
        counts, ratios = np.concatenate(counts), np.concatenate(ratios)
        print(
            f"layer {stage - 1:<2}: at most {counts.max()} channels "
            f"(mean {counts.mean():.2f}), largest ratio {ratios.max():.0f}, "
            f"median ratio {np.median(ratios):.0f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ref")
    parser.add_argument("others", nargs="*")
    parser.add_argument("--channels", action="store_true")
    args = parser.parse_args()
    ref = Dump(args.ref)
    if args.channels:
        massive_channels(ref)
    for path in args.others:
        compare(ref, Dump(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
