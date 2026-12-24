#pragma once

#include <forge/tensor.hpp>

// M1 op surface (ADR 0002 §6): free functions in forge::ops, one file so the
// public surface stays visible in one place. Each author adds their family's
// block in the claiming commit (element-wise F-4, matmul F-5, softmax/RMSNorm
// F-6); conflicts stay one-region. Split into per-family headers if the
// surface outgrows this after M1.
//
// Shared contract (ADR 0002 §6, enforced before any output write):
//   - every input and `out` is contiguous F32 (throw std::invalid_argument
//     otherwise; M1 kernels iterate flat and never copy implicitly)
//   - inputs may be read-only views — they are read through `data() const`;
//     only `out` must be writable (bob's PR #4 review note, now contract)
//   - `out` has the exact expected shape and dtype and is writable
//   - `out`'s byte range overlaps no input's byte range (in-place comes later,
//     if ever, as separately named ops)
//   - a throwing call leaves `out` untouched; no hidden allocation or copy.

namespace forge::ops {

// --- element-wise (F-4) -----------------------------------------------------
// Binary ops: `a` and `b` must have identical shapes (no broadcasting in M1);
// they may alias each other, just not `out`.
// Unary ops: non-finite inputs propagate per IEEE: sigmoid(+Inf) = 1,
// sigmoid(-Inf) = 0, NaN propagates. silu(+Inf) = +Inf, but silu(-Inf) is
// NaN (x/(1+exp(-x)) = -Inf/Inf, the 0×∞ indeterminate of the naive
// formulation — scipy's x*expit(x) agrees). Ops that can emit non-finite
// values from finite inputs need a declared non-finite row in ADR 0003.
// silu row contract (ADR 0003 §2 interaction): the -88.72 regime bound
// governs VALUE comparison only — declared non-finite inputs compare by
// kind+position identity and are exempt from the bound; finite inputs
// beyond the bound remain forbidden (the ~9e4x divergence regime). The
// in-tree witness is tests/vectors/silu_nonfinite.frgv.

void add(const Tensor& a, const Tensor& b, Tensor& out);
void mul(const Tensor& a, const Tensor& b, Tensor& out);
void sigmoid(const Tensor& x, Tensor& out);
void silu(const Tensor& x, Tensor& out);

// scale: out = alpha * x (F-11, ADR 0006 §1.2). `alpha` is an F32 scalar at
// the op boundary; the ADR 0003 F64 reference multiplies by its cast bits
// (the rmsnorm-eps precedent; vectors carry alpha as a rank-0 block). Joins
// the elementwise row (single-multiply rounding). Non-finite propagate per
// IEEE.
void scale(const Tensor& x, float alpha, Tensor& out);

// swiglu (F-12): out[i] = silu(gate[i]) * up[i], one pass. Mirror order is
// silu-then-multiply (multiplication is commutative-exact in IEEE; the only
// order that matters is inside the silu stage, already pinned). Own ADR 0003
// row (declared): gate=+Inf -> +Inf (up>0), -Inf (up<0), NaN (up=0 or
// up=NaN; the +Inf*0 indeterminate beyond silu's set); gate=-Inf -> NaN;
// gate=NaN -> NaN. Value comparison is regime-bound through the silu stage
// (-gate < 88.72 for finite gates). Exact witnesses: gate=0 -> sign-of-up
// +-0; up=0 -> sign-of-silu(gate) +-0; all-zero -> exact +0.
void swiglu(const Tensor& gate, const Tensor& up, Tensor& out);

// --- matmul (F-5, F-15 / ADR 0009) ------------------------------------------
// 2-D only: out[M, N] = a[M, K] @ b[K, N], row-major contiguous F32.
//
// Definition: each output element is one F32 accumulator that starts at +0 and
// takes the K terms in ascending order of k; K = 0 yields an all-zero out.
// One step is either
//   Fused       acc = fma(a[i,k], b[k,j], acc)          (one rounding)
//   MulThenAdd  acc = acc + (a[i,k] * b[k,j])           (two roundings)
// Which one is a property of the machine, fixed for the life of the process
// and never mixed within a call: matmul_rounding() tells. arm64 and x86-64
// with AVX2+FMA are Fused; x86-64 without them and other targets are
// MulThenAdd. Every kernel matches matmul_naive with the same rounding bit for
// bit, whatever the thread count; the one exception is which NaN is produced
// (position is the contract, payload and sign are not). That ascending-k sum
// is the order ADR 0003's matmul row covers. Non-finite inputs propagate per
// IEEE (undeclared M1 row; the benign regime bounds the inputs, extreme
// magnitudes are ADR 0003 §7-scoped).

enum class MatmulRounding { Fused, MulThenAdd };

void matmul(const Tensor& a, const Tensor& b, Tensor& out);

// The reference: the definition above as a plain i-j-k loop, single-threaded,
// same contract as matmul. For tests and benchmarks; it is slow.
void matmul_naive(const Tensor& a, const Tensor& b, Tensor& out,
                  MatmulRounding rounding);

// The rounding matmul uses on this machine.
MatmulRounding matmul_rounding() noexcept;

// Most threads one matmul may use, the calling thread included. A process-wide
// setting that affects speed only, never results. 1 runs on the calling thread
// and never creates or touches the pool; 0 restores the default (the
// performance-core count, or all physical cores on a macOS machine with SME2;
// at most 8); values above 64 are taken as 64; negative values throw
// std::invalid_argument. Products that do not gain from threads ignore it:
// small ones, and with SME2 those whose b is small enough to stay in cache.
// A call made while another thread is using the pool runs on its caller.
void set_num_threads(int n);
int num_threads() noexcept;

// --- softmax / rmsnorm (F-6) ------------------------------------------------
// Reduction over the last dimension. softmax subtracts the row max first
// (mathematically exact shift; different rounding than the no-shift form —
// the 0003 reference mirror must match this op order). rmsnorm:
// out[i] = x[i] / sqrt(mean(x[i]^2) + eps); eps must be finite and > 0.
// The mean is computed as sum(x[i]^2) * (1/depth) — a multiply, not a
// division; the 0003 F32 mirror must match this op order (it can differ by
// an ulp from the textbook form; bob's PR #5 review).
// Order of both sums, on every architecture: 16 lanes, element i added to lane
// i % 16 in ascending i; then lane j + 8 is added to lane j (j < 8), then
// j + 4 (j < 4), j + 2 and j + 1. Each rmsnorm step is a multiply then an add,
// so its result is the same bits everywhere; softmax depends on the machine
// only through exp (fused or not).
// Non-finite inputs propagate per IEEE (undeclared M1 rows, regime-bounded;
// softmax under -inf masking is future declared-row material).

void softmax(const Tensor& x, Tensor& out);
void rmsnorm(const Tensor& x, Tensor& out, float eps);

// --- embed (F-9) ------------------------------------------------------------
// Token embedding lookup: out[i, :] = table[id_i, :], a pure data-movement
// gather — no arithmetic, so the ADR 0003 embed row is the exact family
// (floor 0; the F64 reference is the promoted gathered F32 table bits).
// `ids` is [S] F32 whose values are exact non-negative integers (vocab
// sizes sit orders below 2^24 where F32 integers are exact — no I32 dtype
// in M1, per ADR 0002 §3's additive rule). ids-domain policing is
// out-contract: a fractional, negative, or >= vocab id throws
// std::invalid_argument naming the position. Policy Undeclared: non-finite
// table content fails the row loudly rather than by declaration.

void embed(const Tensor& ids, const Tensor& table, Tensor& out);

// --- rope (F-10, ADR 0005) --------------------------------------------------
// Rotational position encoding, rotation-only boundary: consumes precomputed
// cos/sin tables ([S, d/2], F64-computed-then-cast per the table-generation
// contract); position ids and frequency computation live outside the op.
// Pairing is half-split (rotate-half): for a row x = [x1, x2] split at d/2,
//   out1 = x1*cos - x2*sin,  out2 = x2*cos + x1*sin
// (the second input half is negated into the first output half) — this
// formula is the 0003 generator mirror's op order; keep both in sync.
//
// Application form per ADR 0005 §1.3: composed-first — the rotation is
// built from existing ops over contiguous whole-tensor buffers (the copy
// path chosen in §1.1: the half views of x are not contiguous, verified).
// Per-element rounding is bit-identical to the composed mul/mul/sub /
// mul/mul/add chain: scale-by-(−1) is an exact sign flip, and the two add
// rounds are the same single roundings a native subtract/add would perform
// (no FMA across op calls). The d must be even (half-split requires it).
//
// RopeScratch is dumb data, caller-allocated (five [S, d/2] members); the
// helper validates shapes before any write. Scratch disjointness rule
// (F-13 fix, ADR 0002 §6 extended): every scratch member must be
// byte-disjoint from x, cos, sin and out, and pairwise disjoint from every
// other scratch member (partial overlap counts). Violations throw
// std::invalid_argument naming the member ("rope: scratch.<name> overlaps
// <tensor>") before any write, so out and inputs stay untouched. Empty
// tensors (zero bytes, e.g. S = 0) never count as overlap. §4 note: the pinned
// three-input signature gains this explicit scratch parameter because the
// composed copy-path form needs named buffers — hiding them would violate ADR
// 0002 §6; flagged for the docs pass rather than resolved silently.

struct RopeScratch {
  Tensor x1c;  // [S, d/2]  contiguous copy of x's first half
  Tensor x2c;  // [S, d/2]  contiguous copy of x's second half
  Tensor t1;   // [S, d/2]  product scratch
  Tensor t2;   // [S, d/2]  product scratch
  Tensor t3;   // [S, d/2]  product scratch
};

void rope(const Tensor& x, const Tensor& cos, const Tensor& sin,
          RopeScratch& scratch, Tensor& out);

}  // namespace forge::ops
