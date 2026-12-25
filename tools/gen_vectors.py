#!/usr/bin/env python3
"""ADR 0003 §4 vector generator — the single writer of tests/vectors/*.frgv.

Format v1 (packed, little-endian, no padding):
  magic "FRGV" | format_version u32 | criterion_revision u32 | checksum u64
  (zeroed in the hashed image) | seed u64 | generator str | numpy_version str
  | op str | row str | row_dtype u32 | reduction_class u32 | n_inputs u32
  | n_outputs u32 | per-tensor blocks (inputs, then references):
      name str | kind u32 | dtype u32 | rank u32 | sizes u64[rank]
      | strides u64[rank] | byte_len u64 | payload_offset u64
  | payloads: inputs F32 LE, references F64 LE, concatenated in block order.

checksum = FNV-1a 64(header bytes with the checksum field zeroed
                     || payloads concatenated in declared block order)

Reference protocol (ADR 0003 §4): draw in F64, cast to F32 bits, then
ref = op(x32.astype(f64)) — never the pre-cast draws. The independent F32
mirror must PASS the row before a file is written (row re-certification), so
an unsatisfiable tolerance fails at generation with the row named.

Failure reports are field-identical with the C++ helper (fixtures.hpp).
Usage: python3 tools/gen_vectors.py [--case NAME]   (default: regenerate all)
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
MASK = (1 << 64) - 1

FORMAT_VERSION = 1
CRITERION_REVISION = 1
GENERATOR_NAME = "forge-gen 1.0"
NUMPY_VERSION = np.__version__

# ADR 0003 §2 rows (criterion revision 1) — same constants as fixtures.hpp.
ROWS = {
    "elementwise": dict(atol_scale=1e-6, rtol=1e-5, policy="undeclared"),
    "silu": dict(atol_scale=1e-6, rtol=1e-5, policy="declared"),
    "softmax": dict(atol_scale=4e-6, rtol=1e-5, policy="undeclared"),
    "rmsnorm": dict(atol_scale=4e-6, rtol=1e-5, policy="undeclared"),
    "matmul": dict(atol_scale=2e-5, rtol=1e-5, policy="undeclared"),
    "mask_stage": dict(atol_scale=1e-6, rtol=1e-5, policy="declared"),
    "masked_softmax": dict(atol_scale=4e-6, rtol=1e-5, policy="declared"),
    "swiglu": dict(atol_scale=1e-6, rtol=1e-5, policy="declared"),
    "embed": dict(atol_scale=1e-6, rtol=1e-5, policy="undeclared"),
    "rope": dict(atol_scale=1e-6, rtol=1e-5, policy="undeclared"),
    "decoder_e2e": dict(atol_scale=2e-5, rtol=1e-5, policy="undeclared"),
}

# Kernel op-order notes the mirrors must honour (ops.hpp, in-tree):
# softmax max-shifts first; rmsnorm computes the mean as sum(x^2)*(1/depth)
# (multiply, not divide); matmul mirror is deliberately independent
# (certification proves some correct F32 order satisfies the row).


def fnv1a64(data: bytes) -> int:
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & MASK
    return h


# --- F64 reference implementations (operate on float64) ----------------------

def ref_add(a, b):
    return a + b


def ref_mul(a, b):
    return a * b


def ref_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def ref_silu(x):
    return x / (1.0 + np.exp(-x))


def ref_softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def ref_rmsnorm(x, eps):
    depth = x.shape[-1]
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) / depth + eps)


def ref_matmul(a, b):
    return a @ b


# --- independent F32 certification mirrors (correct F32 implementations) -----

def m32_add(a, b):
    return a + b


def m32_mul(a, b):
    return a * b


def m32_sigmoid(x):
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


def m32_silu(x):
    return x / (np.float32(1.0) + np.exp(-x))


def m32_softmax(x):
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    s = np.sum(e, axis=-1, keepdims=True, dtype=np.float32)
    return e / s


def m32_rmsnorm(x, eps):
    depth = np.float32(x.shape[-1])
    acc = np.sum(x * x, axis=-1, keepdims=True, dtype=np.float32)
    denom = np.sqrt(acc * (np.float32(1.0) / depth) + eps)
    return x / denom


def m32_matmul(a, b):
    return a @ b


def ref_scale(x, alpha):
    return x * alpha


def m32_scale(x, alpha):
    return x * alpha


def ref_swiglu(gate, up):
    return ref_silu(gate) * up


def m32_swiglu(gate, up):
    return m32_silu(gate) * up


def ref_embed(ids, table):
    idx = np.rint(ids.astype(np.float64)).astype(np.int64)
    return table.astype(np.float64)[idx]


def m32_embed(ids, table):
    idx = np.rint(ids).astype(np.int64)
    return table[idx]


def rope_tables(positions, d_half, base=10000.0):
    """Table-generation contract (ADR 0005 §1.4): F64 compute, F32 cast.
    theta_j = base^(-2j/d), d = 2*d_half."""
    pos = np.asarray(positions, np.float64)
    j = np.arange(d_half, dtype=np.float64)
    theta = np.power(np.float64(base), -2.0 * j / (2.0 * d_half))
    ang = pos[:, None] * theta[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def ref_rope(x, cos, sin):
    x64, c64, s64 = (x.astype(np.float64), cos.astype(np.float64),
                     sin.astype(np.float64))
    half = x64.shape[-1] // 2
    x1, x2 = x64[..., :half], x64[..., half:]
    o1 = x1 * c64 - x2 * s64
    o2 = x2 * c64 + x1 * s64
    return np.concatenate([o1, o2], axis=-1)


def m32_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return np.concatenate([o1, o2], axis=-1)


NEG_INF = np.float32(-np.inf)


def causal_mask(s):
    m = np.zeros((s, s), np.float32)
    m[np.triu_indices(s, 1)] = NEG_INF
    return m


# --- criterion (field-identical failure report with fixtures.hpp) ------------

def classify(v):
    if np.isnan(v):
        return "nan"
    if np.isposinf(v):
        return "+inf"
    if np.isneginf(v):
        return "-inf"
    return "finite"


def evaluate(op, got64, ref64, row_name, row=None):
    """ADR 0003 §3. Returns (pass, report). Both sides must be F64.
    `row_name` is the display name; `row` overrides the constants lookup
    (used by the dyadic sentinel, whose row is not an enforcement row)."""
    if row is None:
        row = ROWS[row_name]
    got64 = np.ravel(got64)
    ref64 = np.ravel(ref64)
    n = ref64.size
    if got64.size != n:
        return False, (f"op={op} row={row_name} "
                       f"criterion_revision={CRITERION_REVISION}: "
                       f"element count mismatch got={got64.size} "
                       f"reference={n}")
    if n == 0:
        return True, ""  # vacuous pass, scale := 0

    cls = np.zeros(n, dtype=bool)  # True = identity non-finite pair
    for i in range(n):
        gk, rk = classify(got64.flat[i]), classify(ref64.flat[i])
        if gk == "finite" and rk == "finite":
            continue
        if row["policy"] == "undeclared":
            got_side = gk != "finite"
            return False, (f"op={op} row={row_name} "
                           f"criterion_revision={CRITERION_REVISION}: "
                           f"non-finite at idx={i} "
                           f"side={'got' if got_side else 'reference'} "
                           f"kind={gk if got_side else rk}")
        if gk != rk:
            return False, (f"op={op} row={row_name} "
                           f"criterion_revision={CRITERION_REVISION}: "
                           f"non-finite mismatch at idx={i} got={gk} "
                           f"reference={rk}")
        cls[i] = True

    finite = ~cls
    scale = np.max(np.abs(ref64[finite])) if finite.any() else 0.0
    atol = row["atol_scale"] * scale
    d = np.abs(got64 - ref64)
    bound = atol + row["rtol"] * np.abs(ref64)
    ok = d <= bound  # tie is <=: exactly at the bound passes
    ok[cls] = True   # identity pairs pass
    if np.all(ok):
        return True, ""
    slack = d - bound
    slack[cls] = -np.inf
    worst = int(np.argmax(slack))  # first index on ties
    return False, (f"op={op} row={row_name} "
                   f"criterion_revision={CRITERION_REVISION}: "
                   f"worst element idx={worst} |d|={d[worst]:.17g} "
                   f"bound={bound[worst]:.17g} "
                   f"(slack={slack[worst]:.6g}) scale={scale:.17g} "
                   f"atol={atol:.17g} rtol={row['rtol']}")


def certify(op, mirror_out32, ref64, row_name):
    """Row re-certification: an independent F32 mirror must pass the row."""
    got64 = mirror_out32.astype(np.float64)
    ok, report = evaluate(op, got64, ref64, row_name)
    if not ok:
        raise RuntimeError(
            f"row '{row_name}' is unsatisfiable for op '{op}': {report}")


# --- encoding ----------------------------------------------------------------

def u32(v):
    return struct.pack("<I", v)


def u64(v):
    return struct.pack("<Q", v)


def s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return u32(len(raw)) + raw


def f32_bytes(a):
    return np.ascontiguousarray(a, dtype="<f4").tobytes()


def f64_bytes(a):
    return np.ascontiguousarray(a, dtype="<f8").tobytes()


def build_file(op, row_name, seed, inputs, refs, reduction_class):
    """inputs: list of (name, float32 array); refs: list of (name, f64 array)."""
    blocks = []
    payloads = []
    for name, arr in inputs:
        blocks.append(("in:" + name, 0, 0, arr.shape, arr))  # kind 0, F32
    for name, arr in refs:
        blocks.append(("ref:" + name, 1, 1, arr.shape, arr))  # kind 1, F64

    # Header with the checksum field zeroed, then payloads laid out so that
    # their concatenation is contiguous after the header (the declared
    # payload order equals the file order for well-formed files).
    header = bytearray()
    header += b"FRGV"
    header += u32(FORMAT_VERSION)
    header += u32(CRITERION_REVISION)
    header += b"\x00" * 8  # checksum field, zeroed in the hashed image
    header += u64(seed)
    header += s(GENERATOR_NAME)
    header += s(NUMPY_VERSION)
    header += s(op)
    header += s(row_name)
    header += u32(0)  # row dtype: F32
    header += u32(reduction_class)
    header += u32(len(inputs))
    header += u32(len(refs))

    blocks_section = bytearray()
    offset = None  # filled after we know the total header length
    metas = []
    # Compute header length first: header + block table, then payloads.
    fixed = len(header)
    table_len = 0
    for name, kind, dtype, shape, _arr in blocks:
        # name str + kind/dtype/rank u32 x3 + sizes+strides u64 x 2*rank
        # + byte_len u64 + payload_offset u64
        table_len += len(s(name)) + 4 * 3 + 8 * len(shape) * 2 + 8 + 8
    payload_base = fixed + table_len
    body = bytearray()
    running = payload_base
    for name, kind, dtype, shape, arr in blocks:
        data = f32_bytes(arr) if dtype == 0 else f64_bytes(arr)
        strides = np.empty(len(shape), dtype=np.int64)
        st = 1
        for i in range(len(shape) - 1, -1, -1):
            strides[i] = st
            st *= shape[i]
        metas.append((name, kind, dtype, list(shape), list(strides),
                      arr.size, len(data), running))
        body += data
        running += len(data)
    assert running == payload_base + len(body), (
        "payload base estimate does not match actual layout")

    for name, kind, dtype, shape, strides, numel, blen, off in metas:
        blocks_section += s(name)
        blocks_section += u32(kind)
        blocks_section += u32(dtype)
        blocks_section += u32(len(shape))
        for d in shape:
            blocks_section += u64(int(d))
        for st in strides:
            blocks_section += u64(int(st) & MASK)
        blocks_section += u64(blen)
        blocks_section += u64(off)

    full_header = bytes(header + blocks_section)
    h = FNV_OFFSET
    h = fnv1a64_cont(full_header, h)
    for _name, _kind, _dtype, _shape, _strides, _numel, blen, off in metas:
        h = fnv1a64_cont(body[off - payload_base:off - payload_base + blen], h)

    checksum = struct.pack("<Q", h & MASK)
    # Splice the real checksum into the field at bytes [12, 20).
    out = bytearray(full_header)
    out[12:20] = checksum
    out += body
    return bytes(out)


def fnv1a64_cont(data: bytes, h: int) -> int:
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & MASK
    return h


# --- case definitions --------------------------------------------------------

def drawn(rng, shape):
    return rng.standard_normal(shape).astype(np.float32)


CASES = []


def case(name, op, row, seed, reduction, build):
    CASES.append(dict(name=name, op=op, row=row, seed=seed,
                      reduction=reduction, build=build))


# elementwise row: add / mul / sigmoid
case("add_small", "add", "elementwise", 101, 0,
     lambda rng: dict(
         inputs=[("a", drawn(rng, (2, 3))), ("b", drawn(rng, (2, 3)))],
         refs=[("out", None)]))
def _build_add_exact_zero(rng):
    a = drawn(rng, (2, 3))
    return dict(inputs=[("a", a), ("b", -a)], refs=[("out", None)])


case("add_exact_zero", "add", "elementwise", 102, 0, _build_add_exact_zero)
case("add_1elem", "add", "elementwise", 103, 0,
     lambda rng: dict(
         inputs=[("a", drawn(rng, (1,))), ("b", drawn(rng, (1,)))],
         refs=[("out", None)]))
case("add_scalar", "add", "elementwise", 104, 0,
     lambda rng: dict(
         inputs=[("a", drawn(rng, ())), ("b", drawn(rng, ()))],
         refs=[("out", None)]))
case("add_empty", "add", "elementwise", 105, 0,
     lambda rng: dict(
         inputs=[("a", np.zeros((2, 0, 3), np.float32)),
                 ("b", np.zeros((2, 0, 3), np.float32))],
         refs=[("out", None)]))
case("mul_small", "mul", "elementwise", 106, 0,
     lambda rng: dict(
         inputs=[("a", drawn(rng, (4,))), ("b", drawn(rng, (4,)))],
         refs=[("out", None)]))
case("mul_exact_zero", "mul", "elementwise", 107, 0,
     lambda rng: dict(
         inputs=[("a", drawn(rng, (4,))), ("b", np.zeros((4,), np.float32))],
         refs=[("out", None)]))
case("mul_empty", "mul", "elementwise", 108, 0,
     lambda rng: dict(
         inputs=[("a", np.zeros((2, 0), np.float32)),
                 ("b", np.zeros((2, 0), np.float32))],
         refs=[("out", None)]))
case("sigmoid_small", "sigmoid", "elementwise", 109, 0,
     lambda rng: dict(
         inputs=[("x", drawn(rng, (3, 2)))], refs=[("out", None)]))
case("sigmoid_empty", "sigmoid", "elementwise", 110, 0,
     lambda rng: dict(
         inputs=[("x", np.zeros((0,), np.float32))], refs=[("out", None)]))
case("silu_small", "silu", "silu", 111, 0,
     lambda rng: dict(
         inputs=[("x", drawn(rng, (4,)))], refs=[("out", None)]))
case("silu_regime_edge", "silu", "silu", 0, 0,
     lambda rng: dict(
         inputs=[("x", np.array([-88.0, -87.5, +100.0, +50.0, 0.0, -1.0],
                                np.float32))],
         refs=[("out", None)]))  # inside the -x < 88.72 bound + exact extremes
case("softmax_small", "softmax", "softmax", 112, 1,
     lambda rng: dict(
         inputs=[("x", drawn(rng, (2, 3)))], refs=[("out", None)]))
case("softmax_equal_rows", "softmax", "softmax", 113, 1,
     lambda rng: dict(
         inputs=[("x", np.tile(np.float32(1.25), (2, 3)))],
         refs=[("out", None)]))  # every row: exact halves... thirds
case("softmax_1row", "softmax", "softmax", 114, 1,
     lambda rng: dict(
         inputs=[("x", drawn(rng, (1, 4)))], refs=[("out", None)]))
case("softmax_empty_rows", "softmax", "softmax", 115, 1,
     lambda rng: dict(
         inputs=[("x", np.zeros((0, 3), np.float32))], refs=[("out", None)]))
case("rmsnorm_small", "rmsnorm", "rmsnorm", 116, 1,
     lambda rng: dict(
         inputs=[("x", drawn(rng, (2, 4))),
                 ("eps", np.array(np.float32(1e-6)))],
         refs=[("out", None)]))
case("rmsnorm_all_zero", "rmsnorm", "rmsnorm", 117, 1,
     lambda rng: dict(
         inputs=[("x", np.zeros((2, 3), np.float32)),
                 ("eps", np.array(np.float32(1e-6)))],
         refs=[("out", None)]))  # exact-zero reference, zero tolerance budget
case("rmsnorm_1elem", "rmsnorm", "rmsnorm", 118, 1,
     lambda rng: dict(
         inputs=[("x", drawn(rng, (1, 1))),
                 ("eps", np.array(np.float32(1e-6)))],
         refs=[("out", None)]))
case("rmsnorm_empty", "rmsnorm", "rmsnorm", 119, 1,
     lambda rng: dict(
         inputs=[("x", np.zeros((2, 0), np.float32)),
                 ("eps", np.array(np.float32(1e-6)))],
         refs=[("out", None)]))
case("matmul_small", "matmul", "matmul", 120, 2,
     lambda rng: dict(
         inputs=[("a", drawn(rng, (3, 4))), ("b", drawn(rng, (4, 2)))],
         refs=[("out", None)]))
case("matmul_k0", "matmul", "matmul", 121, 2,
     lambda rng: dict(
         inputs=[("a", np.zeros((2, 0), np.float32)),
                 ("b", np.zeros((0, 3), np.float32))],
         refs=[("out", None)]))  # K=0: out is exactly zero (garbage-out case)
case("matmul_1x1", "matmul", "matmul", 122, 2,
     lambda rng: dict(
         inputs=[("a", drawn(rng, (1, 1))), ("b", drawn(rng, (1, 1)))],
         refs=[("out", None)]))
case("matmul_empty", "matmul", "matmul", 123, 2,
     lambda rng: dict(
         inputs=[("a", np.zeros((0, 4), np.float32)),
                 ("b", np.zeros((4, 2), np.float32))],
         refs=[("out", None)]))  # 0xK @ Kx2 -> 0x2 out: vacuous pass (§7)
case("silu_nonfinite", "silu", "silu", 0, 0,
     lambda rng: dict(
         inputs=[("x", np.array([np.float32(np.inf), np.float32(-np.inf),
                                 np.float32(np.nan), np.float32(1.0)],
                                np.float32))],
         refs=[("out", None)]))
# Declared-row identity path through the full pipeline: +Inf and the -Inf
# NaN indeterminate compare by kind+position, 1.0 by value.


def _build_mask_stage_small(rng):
    x = drawn(rng, (3, 4))
    x[1, 1] = -0.0  # signed-zero witness: -0 + 0 = +0, zero budget (ADR §2)
    mask = np.zeros((3, 4), np.float32)
    mask[0, 2] = mask[0, 3] = mask[1, 3] = NEG_INF
    return dict(inputs=[("a", x), ("b", mask)], refs=[("out", None)])


case("mask_stage_small", "add", "mask_stage", 130, 0, _build_mask_stage_small)


def _build_masked_softmax_partial(rng):
    # Input is the pre-masked scores (F32 add, the same op mask_stage
    # governs): -Inf entries in the input, so softmax produces exact zeros
    # at masked positions and the row-0 one-hot witness holds. The
    # add-with-mask composition is the pipeline case's masked checkpoint.
    return dict(inputs=[("x", drawn(rng, (4, 4)) + causal_mask(4))],
                refs=[("out", None)])


case("masked_softmax_partial", "softmax", "masked_softmax", 131, 1,
     _build_masked_softmax_partial)


def _build_masked_softmax_fully_masked(rng):
    scores = drawn(rng, (3, 4))
    mask = causal_mask(4)[:3, :]
    mask[0, :] = NEG_INF  # row 0 fully masked: all-NaN under declared policy
    return dict(inputs=[("x", scores + mask)], refs=[("out", None)])


case("masked_softmax_fully_masked", "softmax", "masked_softmax", 132, 1,
     _build_masked_softmax_fully_masked)


def _build_attention_pipeline(rng):
    # H != S != d on purpose: head-offset bugs (h*s vs h*s*d) cannot cancel.
    H, S, d = 2, 4, 8
    alpha = np.float32(1.0) / np.sqrt(np.float32(d))  # canonical: helper's way
    return dict(inputs=[("q", drawn(rng, (H, S, d))),
                        ("k", drawn(rng, (H, S, d))),
                        ("v", drawn(rng, (H, S, d))),
                        ("mask", causal_mask(S)),
                        ("alpha", np.array(alpha))],
                refs=[("q_s", None), ("scores", None), ("masked", None),
                      ("p", None), ("out", None)])


case("attention_pipeline_small", "attention_pipeline", "matmul", 133, 2,
     _build_attention_pipeline)


def _build_swiglu_small(rng):
    return dict(inputs=[("gate", drawn(rng, (4,))),
                        ("up", drawn(rng, (4,)))],
                refs=[("out", None)])


case("swiglu_small", "swiglu", "swiglu", 134, 0, _build_swiglu_small)
case("swiglu_regime_edge", "swiglu", "swiglu", 0, 0,
     lambda rng: dict(
         inputs=[("gate", np.array([-88.0, -87.5, 100.0, 50.0, 0.0, -1.0],
                                   np.float32)),
                 ("up", np.array([1.0, -2.0, 0.5, 2.0, 3.0, -1.0],
                                 np.float32))],
         refs=[("out", None)]))  # inside -gate < 88.72 + exact extremes


def _build_swiglu_all_zero(rng):
    # Zero-budget witnesses: gate=0 -> sign-of-up (+0, -0); up=0 ->
    # sign-of-silu(gate) (+0, -0); all-zero pairs -> exact +0.
    return dict(inputs=[("gate", np.array([0.0, 0.0, 2.0, -2.0], np.float32)),
                        ("up", np.array([0.0, -0.0, 0.0, 0.0], np.float32))],
                refs=[("out", None)])


case("swiglu_all_zero", "swiglu", "swiglu", 135, 0, _build_swiglu_all_zero)
case("swiglu_nonfinite", "swiglu", "swiglu", 0, 0,
     lambda rng: dict(
         inputs=[("gate", np.array([np.inf, np.inf, np.inf, -np.inf, np.nan,
                                    1.0], np.float32)),
                 ("up", np.array([2.0, -2.0, 0.0, 1.0, 1.0, 2.0],
                                 np.float32))],
         refs=[("out", None)]))
# Declared-row identity path end-to-end: +Inf with up>0 -> +Inf, with up<0 ->
# -Inf, with up=0 -> NaN (the indeterminate beyond silu's set); -Inf / NaN
# gate -> NaN; the finite pair compares by value.


def _build_embed(rng, vocab, d, s, seed_ids=None):
    table = drawn(rng, (vocab, d))
    if seed_ids is None:
        ids = np.floor(np.abs(drawn(rng, (s,))) * vocab).astype(np.float32)
        ids = np.minimum(ids, vocab - 1)  # keep ids in range after rounding
    else:
        ids = np.array(seed_ids, np.float32)
    return dict(inputs=[("ids", ids), ("table", table)], refs=[("out", None)])


case("embed_small", "embed", "embed", 140, 0,
     lambda rng: _build_embed(rng, 8, 4, 5))
case("embed_boundary", "embed", "embed", 141, 0,
     lambda rng: _build_embed(rng, 6, 3, 4, seed_ids=[5, 0, 5, 3]))
case("embed_empty", "embed", "embed", 142, 0,
     lambda rng: _build_embed(rng, 8, 4, 0))  # S=0: vacuous pass (§7)


def _build_rope(rng, positions, d):
    x = drawn(rng, (len(positions), d))
    cos, sin = rope_tables(positions, d // 2)
    return dict(inputs=[("x", x), ("cos", cos), ("sin", sin)],
                refs=[("out", None)])


case("rope_small", "rope", "rope", 143, 0,
     lambda rng: _build_rope(rng, [0, 1, 2, 3], 8))
# Position-flatness witness: tables at positions spanning 0..8191 under one
# row — the rotation-only boundary predicts the same floor at any position.
case("rope_long_positions", "rope", "rope", 144, 0,
     lambda rng: _build_rope(rng, [0, 1, 2, 1023, 1024, 4095, 4096, 8191], 8))


# --- F-13 block pipeline (ADR 0008; staged protocol of ADR 0006 §2) ---------
#
# One file per block case: `layers` pre-norm layers with DIFFERENT weights per
# layer, the layer input chained through the F32 mirror chain (layer l+1 reads
# layer l's mirror out). Every checkpoint is kernel-following: each reference
# is F64 from the F32 bits that stage consumes, and every stage's mirror must
# re-certify under its row before the file is written. Reference names are
# "l{layer}.{stage}"; q/k/v/q_rope/k_rope/attn_out use the head-major layout of
# the block's scratch, q_pre/k_pre/v_pre (biased cases only) the pre-bias
# [S, width] projection.

BLOCK_OP = "block_pipeline"


def _block_config(S, H, KV, dh, ffn, layers, eps, base, bias):
    """Case builder: geometry plus seed-drawn inputs. Weights are drawn with
    1/sqrt(fan_in) scale so activations stay O(1) (rows stay meaningful);
    biases carry scale 0.5 so a dropped bias is visible above the row."""
    assert H % KV == 0, "grouped heads must divide evenly"
    assert dh % 2 == 0, "rope half-split needs even d_head"
    assert KV == H or len({S, H, KV, dh, ffn, H // KV}) == 6, (
        "S, heads, kv_heads, d_head, ffn and heads/kv_heads must be pairwise "
        "distinct (KV == H only for the ungrouped case)")

    def build(rng):
        d, kvd, half = H * dh, KV * dh, dh // 2

        def wdraw(shape, fan_in):
            return (drawn(rng, shape) * np.float32(1.0 / np.sqrt(fan_in))
                    ).astype(np.float32)

        def bdraw(width):
            return (drawn(rng, (width,)) * np.float32(0.5)).astype(np.float32)

        cos, sin = rope_tables(np.arange(S), half, base=base)
        inputs = [("x", drawn(rng, (S, d))), ("cos", cos), ("sin", sin),
                  ("mask", causal_mask(S)),
                  ("eps", np.array(np.float32(eps))),
                  ("geom", np.array([H, KV, dh], np.float32))]
        for layer in range(layers):
            ws = [("wq", wdraw((d, d), d)), ("wk", wdraw((d, kvd), d)),
                  ("wv", wdraw((d, kvd), d)), ("wo", wdraw((d, d), d)),
                  ("w_gate", wdraw((d, ffn), d)), ("w_up", wdraw((d, ffn), d)),
                  ("w_down", wdraw((ffn, d), ffn))]
            if bias:
                ws += [("bq", bdraw(d)), ("bk", bdraw(kvd)),
                       ("bv", bdraw(kvd))]
            inputs += [(f"l{layer}.{n}", a) for n, a in ws]
        return dict(inputs=inputs, S=S, H=H, KV=KV, dh=dh, ffn=ffn,
                    layers=layers)

    return build


def _to_heads(a, heads):
    """[S, heads*dh] -> [heads, S, dh]: the block's exact scatter."""
    s_len = a.shape[0]
    return np.ascontiguousarray(a.reshape(s_len, heads, -1).transpose(1, 0, 2))


def _from_heads(a):
    """[heads, S, dh] -> [S, heads*dh]: the block's exact merge."""
    heads, s_len, dh = a.shape
    return np.ascontiguousarray(a.transpose(1, 0, 2).reshape(s_len, heads * dh))


class _Stages:
    """References and carried stage inputs of a staged pipeline file."""

    def __init__(self, op, ins, eps32):
        self.op = op
        self.ins = ins
        self.eps32 = eps32
        self.refs = []     # (name, ref64), in emission order
        self.carried = []  # (name, f32 array): stage-fed inputs, in order

    def emit(self, name, row, m32, ref64):
        certify(f"{self.op}.{name}", m32, ref64, row)
        self.refs.append((name, ref64))
        return m32

    def carry(self, name, a32):
        self.carried.append((name, np.ascontiguousarray(a32, np.float32)))
        return a32

    def gained_norm(self, name, raw_name, gain_key, x32):
        """RMSNorm, then the gain if the file has one (ADR 0010). The gain is
        its own stage, fed the carried un-gained bits."""
        x64 = np.asarray(x32, np.float64)
        raw = m32_rmsnorm(x32, self.eps32)
        ref = ref_rmsnorm(x64, np.float64(self.eps32))
        if gain_key not in self.ins:
            return self.emit(name, "rmsnorm", raw, ref)
        self.emit(name + "_raw", "rmsnorm", raw, ref)
        prefix = name[:name.rfind(".") + 1]
        self.carry(prefix + "s." + raw_name, raw)
        gain = self.ins[gain_key]
        return self.emit(name, "elementwise", m32_mul(raw, gain),
                         ref_mul(np.asarray(raw, np.float64),
                                 np.asarray(gain, np.float64)))


def _emit_layer(st, p, x32, cfg):
    """Every stage of layer `p` ("l0.") on the input x32; returns its mirror
    out."""
    ins, emit, carry = st.ins, st.emit, st.carry
    S, H, KV, dh = cfg["S"], cfg["H"], cfg["KV"], cfg["dh"]
    eps32 = st.eps32
    alpha32 = np.float32(1.0) / np.sqrt(np.float32(dh))
    alpha64 = np.float64(alpha32)
    cos, sin, mask = ins["cos"], ins["sin"], ins["mask"]
    group = H // KV

    def f64(a):
        return np.asarray(a, np.float64)

    wq, wk, wv, wo = ins[p + "wq"], ins[p + "wk"], ins[p + "wv"], ins[p + "wo"]
    w_gate, w_up, w_down = ins[p + "w_gate"], ins[p + "w_up"], ins[p + "w_down"]

    carry(p + "s.x", x32)
    n1 = st.gained_norm(p + "norm1", "n1_raw", p + "g1", x32)
    carry(p + "s.n1", n1)

    def project(tag, w32, bias_key, heads_n):
        pre32 = m32_matmul(n1, w32)
        pre64 = ref_matmul(f64(n1), f64(w32))
        if p + bias_key in ins:
            emit(p + tag + "_pre", "matmul", pre32, pre64)
            carry(p + "s." + tag + "_pre", pre32)
            b32 = ins[p + bias_key]
            post32 = m32_add(pre32, b32)  # F32 row add after the matmul
            post64 = ref_add(f64(pre32), f64(b32))
        else:
            post32, post64 = pre32, pre64
        # Biased projections are scored by the bias add's own row (the
        # post-bias op, ADR 0008 §3); unbiased ones by the matmul row.
        row = "elementwise" if p + bias_key in ins else "matmul"
        post_h = _to_heads(post32, heads_n)
        carry(p + "s." + tag, post_h)
        return emit(p + tag, row, post_h, _to_heads(post64, heads_n))

    qh = project("q", wq, "bq", H)
    kh = project("k", wk, "bk", KV)
    vh = project("v", wv, "bv", KV)

    qr32 = m32_rope(qh, cos, sin)
    emit(p + "q_rope", "rope", qr32, ref_rope(f64(qh), f64(cos), f64(sin)))
    kr32 = m32_rope(kh, cos, sin)
    emit(p + "k_rope", "rope", kr32, ref_rope(f64(kh), f64(cos), f64(sin)))
    carry(p + "s.k_rope", kr32)

    qs32 = np.empty((H, S, dh), np.float32)
    qs64 = np.empty((H, S, dh), np.float64)
    sc32 = np.empty((H, S, S), np.float32)
    sc64 = np.empty((H, S, S), np.float64)
    ms32 = np.empty((H, S, S), np.float32)
    ms64 = np.empty((H, S, S), np.float64)
    p32 = np.empty((H, S, S), np.float32)
    p64 = np.empty((H, S, S), np.float64)
    ao32 = np.empty((H, S, dh), np.float32)
    ao64 = np.empty((H, S, dh), np.float64)
    for h in range(H):
        kv = h // group  # query head h reads KV head h / group (ADR 0008 §2)
        qs32[h] = m32_scale(qr32[h], alpha32)
        qs64[h] = ref_scale(f64(qr32[h]), alpha64)
        kt32 = np.ascontiguousarray(kr32[kv].T)  # exact copy
        sc32[h] = m32_matmul(qs32[h], kt32)
        sc64[h] = ref_matmul(f64(qs32[h]), f64(kt32))
        ms32[h] = m32_add(sc32[h], mask)
        ms64[h] = ref_add(f64(sc32[h]), f64(mask))
        p32[h] = m32_softmax(ms32[h])
        p64[h] = ref_softmax(f64(ms32[h]))
        ao32[h] = m32_matmul(p32[h], vh[kv])
        ao64[h] = ref_matmul(f64(p32[h]), f64(vh[kv]))
    carry(p + "s.q_rope", qr32)
    carry(p + "s.q_s", qs32)
    emit(p + "q_s", "elementwise", qs32, qs64)
    carry(p + "s.scores", sc32)
    emit(p + "scores", "matmul", sc32, sc64)
    carry(p + "s.masked", ms32)
    emit(p + "masked", "mask_stage", ms32, ms64)
    carry(p + "s.p", p32)
    emit(p + "p", "masked_softmax", p32, p64)
    emit(p + "attn_out", "matmul", ao32, ao64)

    carry(p + "s.attn_out", ao32)
    am32 = _from_heads(ao32)
    # An exact copy: the reference is the F64 image of the same bits, so
    # its error is zero by construction (ADR 0006 §2).
    emit(p + "attn_merge", "elementwise", am32, f64(am32))
    carry(p + "s.attn_merge", am32)
    o32 = m32_matmul(am32, wo)
    emit(p + "o_proj", "matmul", o32, ref_matmul(f64(am32), f64(wo)))
    carry(p + "s.o_proj", o32)
    xr32 = m32_add(x32, o32)
    emit(p + "x_resid", "elementwise", xr32, ref_add(f64(x32), f64(o32)))
    carry(p + "s.x_resid", xr32)

    n2 = st.gained_norm(p + "norm2", "norm2_raw", p + "g2", xr32)
    carry(p + "s.norm2", n2)
    g32 = m32_matmul(n2, w_gate)
    emit(p + "mlp_gate", "matmul", g32, ref_matmul(f64(n2), f64(w_gate)))
    u32 = m32_matmul(n2, w_up)
    emit(p + "mlp_up", "matmul", u32, ref_matmul(f64(n2), f64(w_up)))
    carry(p + "s.mlp_gate", g32)
    carry(p + "s.mlp_up", u32)
    # swiglu's value comparison is regime-bound through silu (ADR 0003).
    g64 = f64(g32)
    assert np.all(-g64[np.isfinite(g64)] < 88.72), (
        "block case violates the swiglu regime bound -gate < 88.72")
    a32 = m32_swiglu(g32, u32)
    emit(p + "mlp_act", "swiglu", a32, ref_swiglu(g64, f64(u32)))
    carry(p + "s.mlp_act", a32)
    d32 = m32_matmul(a32, w_down)
    emit(p + "mlp_down", "matmul", d32, ref_matmul(f64(a32), f64(w_down)))
    carry(p + "s.mlp_down", d32)
    out32 = m32_add(xr32, d32)
    emit(p + "out", "elementwise", out32, ref_add(f64(xr32), f64(d32)))
    return out32


def _generate_block_pipeline(spec):
    """Stage-fed protocol (ADR 0008 §5, ADR 0006 §2). Every stage's F32 input
    bits are carried in the file as "l{L}.s.<stage>" inputs; the reference for
    a stage is the F64 computation of exactly those carried bits, so the
    reference carries no upstream drift. The runner runs each stage op on the
    carried bits; wiring of models::block() is checked bitwise by the runner's
    composed recomputation (block_vectors_test.cpp)."""
    rng = np.random.default_rng(spec["seed"])
    cfg = spec["build"](rng)
    ins = {n: np.asarray(a, np.float32) for n, a in cfg["inputs"]}
    st = _Stages(spec["op"], ins, np.float32(ins["eps"].item()))

    x32 = ins["x"]
    for layer in range(cfg["layers"]):
        x32 = _emit_layer(st, f"l{layer}.", x32, cfg)  # next layer's input

    return build_file(spec["op"], spec["row"], spec["seed"],
                      list(cfg["inputs"]) + st.carried, st.refs,
                      spec["reduction"])


case("block_pipeline_small", BLOCK_OP, "elementwise", 150, 2,
     _block_config(S=5, H=2, KV=2, dh=4, ffn=6, layers=2, eps=1e-2,
                   base=10000.0, bias=False))


# Qwen-like (ADR 0008 §4 structure at a small geometry): grouped K/V
# (heads 6 over kv 3, group 2), q/k/v biases, eps 1e-6 and RoPE base 1e6 as in
# the target config. S, heads, kv, d_head, ffn and heads/kv (5, 6, 3, 4, 10, 2)
# are pairwise distinct. kv = 3 keeps h / kv in range, so a wrong group
# mapping h / kv is caught by value, not by an out-of-bounds read.
case("block_pipeline_qwen_like", BLOCK_OP, "elementwise", 151, 2,
     _block_config(S=5, H=6, KV=3, dh=4, ffn=10, layers=2, eps=1e-6,
                   base=1e6, bias=True))


# --- F-16 decoder pipeline (ADR 0010; protocol of ADR 0008 §5) ---------------
#
# The block protocol, plus: the token ids and the [d_model, vocab] token matrix
# (reference "embed": exact), the gains of both norms of every layer, the final
# norm and its gain ("final_norm_raw", "final_norm"), the logits from the
# carried final-norm bits ("logits"), and "e2e_logits": the whole decoder in F64
# from the ids, which only the composed F32 run is compared with (row
# decoder_e2e).

DECODER_OP = "decoder_pipeline"


def _decoder_config(vocab, S, H, KV, dh, ffn, layers, eps, base, bias, tied):
    assert H % KV == 0 and dh % 2 == 0
    d = H * dh
    if KV != H:
        assert len({vocab, S, d, H, KV, dh, ffn, H // KV}) == 8, (
            "vocab, S, d_model, heads, kv_heads, d_head, ffn and "
            "heads/kv_heads must be pairwise distinct")

    def build(rng):
        kvd, half = KV * dh, dh // 2

        def wdraw(shape, fan_in):
            return (drawn(rng, shape) * np.float32(1.0 / np.sqrt(fan_in))
                    ).astype(np.float32)

        def bdraw(width):
            return (drawn(rng, (width,)) * np.float32(0.5)).astype(np.float32)

        def gdraw():
            return (np.float32(1.0) + drawn(rng, (d,)) * np.float32(0.25)
                    ).astype(np.float32)

        cos, sin = rope_tables(np.arange(S), half, base=base)
        ids = rng.integers(0, vocab, S).astype(np.float32)
        inputs = [("ids", ids), ("cos", cos), ("sin", sin),
                  ("mask", causal_mask(S)),
                  ("eps", np.array(np.float32(eps))),
                  ("rope_base", np.array(np.float32(base))),
                  ("geom", np.array([H, KV, dh], np.float32)),
                  ("embedding", drawn(rng, (d, vocab)))]
        if not tied:
            inputs.append(("head", drawn(rng, (d, vocab))))
        for layer in range(layers):
            ws = [("wq", wdraw((d, d), d)), ("wk", wdraw((d, kvd), d)),
                  ("wv", wdraw((d, kvd), d)), ("wo", wdraw((d, d), d)),
                  ("w_gate", wdraw((d, ffn), d)), ("w_up", wdraw((d, ffn), d)),
                  ("w_down", wdraw((ffn, d), ffn)),
                  ("g1", gdraw()), ("g2", gdraw())]
            if bias:
                ws += [("bq", bdraw(d)), ("bk", bdraw(kvd)),
                       ("bv", bdraw(kvd))]
            inputs += [(f"l{layer}.{n}", a) for n, a in ws]
        inputs.append(("final_gain", gdraw()))
        return dict(inputs=inputs, S=S, H=H, KV=KV, dh=dh, ffn=ffn,
                    layers=layers, vocab=vocab)

    return build


def ref_decoder(ins, cfg):
    """The whole decoder in F64 from the ids. The tables, alpha and eps are the
    F32 bits the kernels get (they are inputs of the arithmetic)."""
    S, H, KV, dh = cfg["S"], cfg["H"], cfg["KV"], cfg["dh"]
    f = {n: np.asarray(a, np.float64) for n, a in ins.items()}
    eps = np.float64(np.float32(ins["eps"].item()))
    alpha = np.float64(np.float32(1.0) / np.sqrt(np.float32(dh)))
    ids = ins["ids"].astype(np.int64)
    x = f["embedding"][:, ids].T
    for layer in range(cfg["layers"]):
        p = f"l{layer}."
        n1 = ref_rmsnorm(x, eps) * f[p + "g1"]
        proj = {}
        for tag, heads in (("q", H), ("k", KV), ("v", KV)):
            m = n1 @ f[p + "w" + tag]
            if p + "b" + tag in f:
                m = m + f[p + "b" + tag]
            proj[tag] = _to_heads(m, heads)
        out = np.empty((H, S, dh))
        for h in range(H):
            kv = h // (H // KV)
            q = ref_rope(proj["q"][h], f["cos"], f["sin"]) * alpha
            k = ref_rope(proj["k"][kv], f["cos"], f["sin"])
            out[h] = ref_softmax(q @ k.T + f["mask"]) @ proj["v"][kv]
        resid = x + _from_heads(out) @ f[p + "wo"]
        n2 = ref_rmsnorm(resid, eps) * f[p + "g2"]
        act = ref_swiglu(n2 @ f[p + "w_gate"], n2 @ f[p + "w_up"])
        x = resid + act @ f[p + "w_down"]
    final = ref_rmsnorm(x, eps) * f["final_gain"]
    return final @ f.get("head", f["embedding"])


def _generate_decoder_pipeline(spec):
    rng = np.random.default_rng(spec["seed"])
    cfg = spec["build"](rng)
    ins = {n: np.asarray(a, np.float32) for n, a in cfg["inputs"]}
    st = _Stages(spec["op"], ins, np.float32(ins["eps"].item()))
    table = ins["embedding"]
    ids = ins["ids"].astype(np.int64)

    x32 = np.ascontiguousarray(table[:, ids].T)
    st.emit("embed", "embed", x32, table.astype(np.float64)[:, ids].T)
    for layer in range(cfg["layers"]):
        p = f"l{layer}."
        x32 = _emit_layer(st, p, x32, cfg)

    st.carry("s.final_in", x32)
    final32 = st.gained_norm("final_norm", "final_raw", "final_gain", x32)
    st.carry("s.final_norm", final32)
    head = ins.get("head", table)
    logits32 = m32_matmul(final32, head)
    st.emit("logits", "matmul", logits32,
            ref_matmul(final32.astype(np.float64), head.astype(np.float64)))
    # The mirror chain stands in for the composed kernels, as everywhere.
    st.emit("e2e_logits", "decoder_e2e", logits32, ref_decoder(ins, cfg))

    return build_file(spec["op"], spec["row"], spec["seed"],
                      list(cfg["inputs"]) + st.carried, st.refs,
                      spec["reduction"])


# Qwen-like: tied token matrix, grouped K/V (6 heads over 3), q/k/v biases,
# gains, eps 1e-6, RoPE base 1e6. vocab, S, d_model, heads, kv, d_head, ffn and
# heads/kv (17, 5, 24, 6, 3, 4, 10, 2) are pairwise distinct.
case("decoder_pipeline_tied", DECODER_OP, "elementwise", 160, 2,
     _decoder_config(vocab=17, S=5, H=6, KV=3, dh=4, ffn=10, layers=2,
                     eps=1e-6, base=1e6, bias=True, tied=True))
# Untied, ungrouped, no biases.
case("decoder_pipeline_untied", DECODER_OP, "elementwise", 161, 2,
     _decoder_config(vocab=11, S=4, H=2, KV=2, dh=6, ffn=14, layers=2,
                     eps=1e-2, base=10000.0, bias=False, tied=False))


REFS = {
    "add": lambda ins: ref_add(ins["a"], ins["b"]),
    "mul": lambda ins: ref_mul(ins["a"], ins["b"]),
    "sigmoid": lambda ins: ref_sigmoid(ins["x"]),
    "silu": lambda ins: ref_silu(ins["x"]),
    "softmax": lambda ins: ref_softmax(ins["x"]),
    "rmsnorm": lambda ins: ref_rmsnorm(ins["x"],
                                       np.float64(ins["eps"].item())),
    "matmul": lambda ins: ref_matmul(ins["a"], ins["b"]),
    "swiglu": lambda ins: ref_swiglu(ins["gate"], ins["up"]),
    "embed": lambda ins: ref_embed(ins["ids"], ins["table"]),
    "rope": lambda ins: ref_rope(ins["x"], ins["cos"], ins["sin"]),
}

MIRRORS = {
    "add": lambda ins: m32_add(ins["a"], ins["b"]),
    "mul": lambda ins: m32_mul(ins["a"], ins["b"]),
    "sigmoid": lambda ins: m32_sigmoid(ins["x"]),
    "silu": lambda ins: m32_silu(ins["x"]),
    "softmax": lambda ins: m32_softmax(ins["x"]),
    "rmsnorm": lambda ins: m32_rmsnorm(ins["x"], np.float32(ins["eps"].item())),
    "matmul": lambda ins: m32_matmul(ins["a"], ins["b"]),
    "swiglu": lambda ins: m32_swiglu(ins["gate"], ins["up"]),
    "embed": lambda ins: m32_embed(ins["ids"], ins["table"]),
    "rope": lambda ins: m32_rope(ins["x"], ins["cos"], ins["sin"]),
}


def _generate_pipeline(spec):
    """ADR 0006 §1.6 staged attention pipeline, kernel-following: each
    stage's reference computes in F64 from the F32 bits that stage actually
    consumes (the F32 mirror chain stands in for the kernel during
    generation). Every stage re-certifies under its own row before the file
    is written; the runner compares as it goes, so the pre-softmax scores
    checkpoint is observable before P overwrites the scores buffer."""
    rng = np.random.default_rng(spec["seed"])
    built = spec["build"](rng)
    ins = {n: np.asarray(a, np.float32) for n, a in built["inputs"]}
    alpha32 = np.float32(ins["alpha"].item())
    alpha64 = np.float64(alpha32)  # reference multiplies by the cast bits

    stages = []  # (name, row, mirror_out32, ref64)
    qs32 = m32_scale(ins["q"], alpha32)
    stages.append(("q_s", "elementwise", qs32,
                   ref_scale(ins["q"].astype(np.float64), alpha64)))
    kt32 = np.ascontiguousarray(np.swapaxes(ins["k"], -1, -2))  # exact copy
    scores32 = m32_matmul(qs32, kt32)
    stages.append(("scores", "matmul", scores32,
                   ref_matmul(qs32.astype(np.float64),
                              kt32.astype(np.float64))))
    masked32 = m32_add(scores32, ins["mask"])
    stages.append(("masked", "mask_stage", masked32,
                   ref_add(scores32.astype(np.float64),
                           ins["mask"].astype(np.float64))))
    p32 = m32_softmax(masked32)
    stages.append(("p", "masked_softmax", p32,
                   ref_softmax(masked32.astype(np.float64))))
    out32 = m32_matmul(p32, ins["v"])
    stages.append(("out", "matmul", out32,
                   ref_matmul(p32.astype(np.float64),
                              ins["v"].astype(np.float64))))

    for name, row, m32, ref in stages:
        certify(f"{spec['op']}.{name}", m32, ref, row)
    inputs = [(n, a) for n, a in ins.items()]
    return build_file(spec["op"], spec["row"], spec["seed"], inputs,
                      [(name, ref) for name, _row, _m32, ref in stages],
                      spec["reduction"])


def generate(spec):
    if spec["op"] == "attention_pipeline":
        return _generate_pipeline(spec)
    if spec["op"] == BLOCK_OP:
        return _generate_block_pipeline(spec)
    if spec["op"] == DECODER_OP:
        return _generate_decoder_pipeline(spec)
    rng = np.random.default_rng(spec["seed"])
    built = spec["build"](rng)
    inputs = [(n, np.asarray(a, dtype=np.float32)) for n, a in built["inputs"]]
    ins = {n: a for n, a in inputs}

    # silu regime bound: value comparison only while -x < 88.72 (ADR §2);
    # declared non-finite elements take identity comparison, not values, so
    # they are exempt from the bound.
    if spec["op"] == "silu" and ins["x"].size:
        x64 = ins["x"].astype(np.float64)
        finite = np.isfinite(x64)
        assert np.all(-x64[finite] < 88.72), (
            "silu case violates its regime bound -x < 88.72")

    # swiglu inherits the silu regime bound through its silu stage: value
    # comparison only while -gate < 88.72 for finite gates; declared
    # non-finite elements are exempt (identity comparison).
    if spec["op"] == "swiglu" and ins["gate"].size:
        g64 = ins["gate"].astype(np.float64)
        finite = np.isfinite(g64)
        assert np.all(-g64[finite] < 88.72), (
            "swiglu case violates its regime bound -gate < 88.72")

    # §4 reference protocol: F64 references computed from the POST-CAST F32
    # input bits — ref = op(x32.astype(f64)), never the pre-cast draws and
    # never F32-computed-then-widened. The F32 mirror stays on the F32
    # inputs, which is what makes certification non-tautological.
    ins64 = {n: a.astype(np.float64) for n, a in ins.items()}
    ref = np.asarray(REFS[spec["op"]](ins64), dtype=np.float64)
    inputs = [(n, a) for n, a in inputs]
    certify(spec["op"], MIRRORS[spec["op"]](ins), ref, spec["row"])
    return build_file(spec["op"], spec["row"], spec["seed"], inputs,
                      [("out", ref)], spec["reduction"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", help="regenerate a single case by name")
    ap.add_argument("--out-dir", default="tests/vectors")
    args = ap.parse_args()

    # Python-side drift guard (ADR 0003 §3): the dyadic sentinel, engineered
    # so every verdict is rounding-free. Runs on every generation.
    sentinel_selftest()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = CASES if args.case is None else [c for c in CASES
                                               if c["name"] == args.case]
    if not targets:
        sys.exit(f"unknown case: {args.case}")
    for spec in targets:
        blob = generate(spec)
        path = out_dir / f"{spec['name']}.frgv"
        path.write_bytes(blob)
        print(f"wrote {path} ({len(blob)} bytes, op={spec['op']}, "
              f"row={spec['row']}, seed={spec['seed']})")


def sentinel_selftest():
    """Dyadic sentinel on the Python criterion: at-bound passes (tie <=),
    one ULP inside passes, one ULP outside fails. Dyadic refs and
    power-of-two constants make the bound exactly representable, so the
    verdicts are rounding-free — a drift guard for the criterion itself."""
    scale_ref = 1.0            # max|ref| (all-ones); dyadic
    atol_scale = 2.0 ** -8
    rtol = 2.0 ** -8
    atol = atol_scale * scale_ref           # 2^-8
    bound = atol + rtol * 1.0               # 2^-8 + 2^-8 = 2^-7, dyadic
    assert bound * (1 << 52) == int(bound * (1 << 52)), "bound not dyadic"
    row = dict(atol_scale=atol_scale, rtol=rtol, policy="undeclared")
    ref = np.array([1.0, 1.0, 1.0])
    inside = 1.0 + bound - 2.0 ** -52
    outside = 1.0 + bound + 2.0 ** -52
    at_bound = 1.0 + bound
    got_pass = np.array([at_bound, inside, 1.0])
    ok, _ = evaluate("sentinel", got_pass, ref, "sentinel", row)
    assert ok, "sentinel: at-bound and inside elements must pass"
    got_fail = np.array([1.0, 1.0, outside])
    ok, report = evaluate("sentinel", got_fail, ref, "sentinel", row)
    assert not ok and "worst element" in report, (
        "sentinel: the outside element must fail the criterion")
    print(f"sentinel selftest ok (bound={bound!r})")


if __name__ == "__main__":
    main()
