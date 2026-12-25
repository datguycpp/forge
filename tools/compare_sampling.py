"""Compare FORGE's filtered sampling distribution with transformers' in F64.

Needs torch, transformers and numpy. Run it with -I:

    python -I tools/compare_sampling.py --dump build/forge_sampling_dump
    python -I tools/compare_sampling.py --dump ... --write-fixture \
        tests/data/sampling/transformers_cases.txt

The reference applies the classes generate() builds, in its order, to float64
scores: RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper,
TopKLogitsWarper, TopPLogitsWarper, then softmax (ADR 0013).
"""

import argparse
import collections
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch
import transformers
from transformers.generation.logits_process import (
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)


def f32(x):
    """The double value of the float FORGE receives."""
    return float(np.float32(x))


class Case:
    def __init__(self, logits, temperature, top_k, top_p, penalty, greedy, history):
        self.logits = logits.astype(np.float32)
        self.temperature = f32(temperature)
        self.top_k = top_k
        self.top_p = f32(top_p)
        self.penalty = f32(penalty)
        self.greedy = greedy
        self.history = history

    def describe(self):
        return (
            f"vocab={len(self.logits)} T={self.temperature:g} k={self.top_k} "
            f"p={self.top_p:g} penalty={self.penalty:g} greedy={self.greedy}"
        )

    def text(self, expect):
        bits = self.logits.view(np.uint32)
        lines = [
            f"case {len(self.logits)} {self.temperature:.9g} {self.top_k} "
            f"{self.top_p:.9g} {self.penalty:.9g} {int(self.greedy)}",
            "logits " + " ".join(f"{b:x}" for b in bits.tolist()),
            " ".join(["history", str(len(self.history)), *map(str, self.history)]),
            " ".join(["expect", str(len(expect)), *(f"{i} {p:.17g}" for i, p in expect)]),
        ]
        return "\n".join(lines) + "\n"


def penalised(case):
    scores = torch.from_numpy(case.logits.astype(np.float64))[None]
    if case.penalty != 1.0:
        ids = torch.tensor([case.history], dtype=torch.long)
        scores = RepetitionPenaltyLogitsProcessor(case.penalty)(ids, scores)
    return scores


def warp(case, scores):
    ids = torch.tensor([case.history], dtype=torch.long)
    if case.temperature != 1.0:
        scores = TemperatureLogitsWarper(case.temperature)(ids, scores)
    if case.top_k > 0:
        scores = TopKLogitsWarper(case.top_k)(ids, scores)
    return scores


def cut_and_softmax(case, scores):
    if case.top_p < 1.0:
        scores = TopPLogitsWarper(case.top_p)(torch.tensor([case.history]), scores)
    return torch.softmax(scores, dim=-1)[0].numpy()


def reference(case):
    """Probability of every token id, as transformers computes it."""
    if case.greedy:
        out = np.zeros(len(case.logits))
        out[int(torch.argmax(penalised(case), dim=-1))] = 1.0
        return out
    return cut_and_softmax(case, warp(case, penalised(case)))


def random_case(rng, vocab):
    scale = rng.choice([0.01, 1.0, 5.0, 30.0, 1e4])
    logits = (rng.standard_normal(vocab) * scale + rng.uniform(-2, 2) * scale).astype(np.float32)
    if rng.random() < 0.2:  # quantised: many exact ties
        logits = np.round(logits / scale * 4).astype(np.float32) / 4
    history = rng.integers(0, vocab, rng.integers(0, 64)).tolist()
    if history:
        history += history[: len(history) // 2]  # repeats
    return Case(
        logits,
        temperature=rng.choice([1.0, 0.7, 0.05, 2.0]),
        top_k=int(rng.choice([0, 1, 20, 1000])),
        top_p=rng.choice([1.0, 0.8, 0.999, 0.01]),
        penalty=rng.choice([1.0, 1.1, 0.5]),
        greedy=bool(rng.random() < 0.05),
        history=history,
    )


def run_dump(dump, cases):
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "cases.txt"
        with path.open("w") as out:
            for case in cases:
                out.write(case.text([]))
        done = subprocess.run([dump, str(path)], check=True, capture_output=True, text=True)
    results = []
    for line in done.stdout.splitlines():
        fields = line.split()
        results.append({int(i): float(p) for i, p in zip(fields[1::2], fields[2::2])})
    assert len(results) == len(cases)
    return results


class Report:
    def __init__(self):
        self.cases = collections.Counter()
        self.tokens = collections.Counter()
        self.unexplained = []
        self.max_relative = 0.0
        self.max_absolute = 0.0

    def probabilities(self, got, want):
        for i, p in got.items():
            diff = abs(p - want[i])
            self.max_absolute = max(self.max_absolute, diff)
            if want[i] > 1e-300:  # relative error means nothing on subnormals
                self.max_relative = max(self.max_relative, diff / want[i])

    def compare(self, case, got):
        want = reference(case)
        support = set(np.flatnonzero(want > 0).tolist())
        differ = support ^ set(got)
        if not differ:
            self.probabilities(got, want)
            self.cases["same support"] += 1
            return
        if case.greedy:
            y = penalised(case)[0].numpy()
            if differ and len({y[i] for i in differ}) == 1:
                self.count("greedy tie", differ)
                return
            self.unexplained.append(case.describe())
            return

        # A tie at the k-th place: transformers keeps every tied token. Redo its
        # top-p and softmax with only the lowest ids of the tied group.
        scores = warp(case, penalised(case))
        finite = np.flatnonzero(np.isfinite(scores[0].numpy()))
        if 0 < case.top_k < len(finite):
            z = scores[0].numpy()
            order = np.lexsort((finite, -z[finite]))
            extra = finite[order][case.top_k :]
            scores = scores.clone()
            scores[0, torch.from_numpy(np.sort(extra))] = -float("inf")
            want = cut_and_softmax(case, scores)
            support = set(np.flatnonzero(want > 0).tolist())
            if support == set(got):
                self.probabilities(got, want)
                self.count("tie at top-k", differ)
                return
            differ_after = support ^ set(got)
        else:
            differ_after = differ

        z = scores[0].numpy()
        probs = torch.softmax(scores, dim=-1)[0].numpy()
        ordered = np.sort(probs)[::-1]
        boundary = np.min(np.abs(np.cumsum(ordered) - case.top_p))
        if case.top_p < 1.0 and len({z[i] for i in differ_after}) == 1:
            self.count("tie at the top-p cut", differ)
        elif case.top_p < 1.0 and boundary < 1e-12:
            self.count("top-p boundary within 1e-12", differ)
        elif all(max(want[i], got.get(i, 0.0)) < 1e-300 for i in differ_after):
            self.count("underflow", differ)
        else:
            self.unexplained.append(f"{case.describe()} differ={sorted(differ_after)[:8]}")
            return
        # Compare the shared tokens after renormalising both over them.
        shared = support & set(got)
        a = sum(got[i] for i in shared)
        b = sum(want[i] for i in shared)
        self.probabilities({i: got[i] / a for i in shared}, {i: want[i] / b for i in shared})

    def count(self, reason, differ):
        self.cases[reason] += 1
        self.tokens[reason] += len(differ)


def write_fixture(path, dump):
    rng = np.random.default_rng(20)
    records = []
    while len(records) < 48:
        vocab = int(rng.choice([1, 2, 7, 33, 128]))
        case = random_case(rng, vocab)
        if len(records) % 2 == 0:  # the target's generation_config
            case.temperature, case.top_k, case.top_p, case.penalty = f32(0.7), 20, f32(0.8), f32(1.1)
            case.greedy = False
        want = reference(case)
        ids = np.flatnonzero(want > 0)
        report = Report()
        report.compare(case, run_dump(dump, [case])[0])
        if report.cases["same support"] != 1:
            continue  # ties and boundaries are not fixture material
        order = ids[np.lexsort((ids, -want[ids]))]
        records.append(case.text([(int(i), float(want[i])) for i in order]))
    # Greedy where the penalty decides: unpenalised, token 1 would win.
    greedy = Case(np.array([1.0, 3.0, 2.9, -1.0]), 1.0, 0, 1.0, 1.1, True, [1, 1])
    want = reference(greedy)
    assert want[2] == 1.0 and run_dump(dump, [greedy])[0] == {2: 1.0}
    records.append(greedy.text([(2, 1.0)]))
    header = f"transformers {transformers.__version__}, torch {torch.__version__}"
    pathlib.Path(path).write_text("".join(records))
    print(f"wrote {len(records)} cases to {path} ({header})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", required=True, help="the forge_sampling_dump binary")
    parser.add_argument("--cases", type=int, default=3000)
    parser.add_argument("--large", type=int, default=24, help="cases at vocab 151936")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--write-fixture")
    parser.add_argument(
        "--double-params",
        action="store_true",
        help="every case uses temperature 0.7, top-k 20, top-p 0.8 and penalty 1.1; the reference "
        "gets them as doubles, FORGE as floats; differences are reported, not bounded",
    )
    args = parser.parse_args()
    if args.write_fixture:
        write_fixture(args.write_fixture, args.dump)
        return 0

    rng = np.random.default_rng(args.seed)
    report = Report()
    sizes = [1, 2, 5, 17, 100, 1000, 32000]
    weights = [0.04, 0.08, 0.15, 0.2, 0.25, 0.25, 0.03]
    vocabs = [int(v) for v in rng.choice(sizes, args.cases, p=weights)] + [151936] * args.large
    for start in range(0, len(vocabs), 50):
        cases = [random_case(rng, v) for v in vocabs[start : start + 50]]
        if args.double_params:
            for case in cases:
                case.temperature, case.top_k, case.top_p, case.penalty = 0.7, 20, 0.8, 1.1
                case.greedy = False
        for case, got in zip(cases, run_dump(args.dump, cases)):
            report.compare(case, got)

    print(f"transformers {transformers.__version__}, torch {torch.__version__}, numpy {np.__version__}")
    print(f"{len(vocabs)} cases, seed {args.seed}")
    for reason, n in report.cases.most_common():
        extra = f", {report.tokens[reason]} differing tokens" if reason in report.tokens else ""
        print(f"  {reason}: {n} cases{extra}")
    print(f"max relative probability difference: {report.max_relative:.3g}")
    print(f"max absolute probability difference: {report.max_absolute:.3g}")
    print(f"unexplained: {len(report.unexplained)}")
    for line in report.unexplained[:20]:
        print("  " + line)
    ok = not report.unexplained and (args.double_params or report.max_relative <= 1e-10)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
