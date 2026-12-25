#pragma once

// ADR 0003 §5 fixture surface: the tolerance table as constexpr code
// (canonical for enforcement), the §3 criterion, and the gtest-facing
// wrapper. Header-only. Row constants cite criterion revision 1; the ADR
// carries the schema and the derivation (floors, kernel-truth margins).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <forge/dtype.hpp>
#include <forge/tensor.hpp>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace forge::testing {

enum class ReductionClass : std::uint8_t { None, Shallow, Deep };
enum class NonFinitePolicy : std::uint8_t { Undeclared, Declared };

// ADR 0003 §2 rows (criterion revision 1). One entry per op whose
// declarations differ; ops sharing every field share a row.
struct ToleranceRow {
  const char* name;
  double atol_scale;
  double rtol;
  ReductionClass reduction;
  NonFinitePolicy nonfinite;
  const char* regime;  // validated data regime; documents where F32 and F64
                       // references qualitatively diverge
};

inline constexpr ToleranceRow kToleranceRows[] = {
    {"elementwise", 1e-6, 1e-5, ReductionClass::None,
     NonFinitePolicy::Undeclared, "benign N(0,1) inputs"},
    // silu declares its naive-kernel non-finite behaviour (ops.hpp): +Inf
    // identity, -Inf -> NaN (0*Inf indeterminate), NaN -> NaN; value
    // comparison is regime-bound to -x < 88.72 (F32 exp overflow boundary,
    // ln(F32max)): below it the F32 kernel saturates to -0 while the F64
    // reference stays finite.
    {"silu", 1e-6, 1e-5, ReductionClass::None, NonFinitePolicy::Declared,
     "benign N(0,1) inputs; value comparison only while -x < 88.72"},
    {"softmax", 4e-6, 1e-5, ReductionClass::Shallow,
     NonFinitePolicy::Undeclared, "benign N(0,1) inputs"},
    {"rmsnorm", 4e-6, 1e-5, ReductionClass::Shallow,
     NonFinitePolicy::Undeclared, "benign N(0,1) inputs"},
    {"matmul", 2e-5, 1e-5, ReductionClass::Deep, NonFinitePolicy::Undeclared,
     "benign N(0,1) inputs; K <= 16384 (validated)"},
    // Additive -Inf masks (ADR 0006): masked positions are -Inf identity
    // pairs by policy; unmasked positions are exact pass-through (x + 0 = x,
    // floor 0 — pure contract witness, no tolerance budget). Signed-zero
    // note for bitwise witnesses: a -0 score becomes +0 (-0 + 0 = +0),
    // numerically equal at zero budget.
    {"mask_stage", 1e-6, 1e-5, ReductionClass::None, NonFinitePolicy::Declared,
     "additive -Inf masks; masked = identity, unmasked = exact pass-through"},
    // Declared masked softmax (ADR 0006): masked positions are exactly 0.0
    // in both precisions (exp(-Inf - m) underflows exactly) — zero
    // tolerance budget; a fully-masked row goes all-NaN (max = -Inf,
    // -Inf - -Inf = NaN) and compares by identity — loud, not silent. The
    // finite-large-negative mask alternative is rejected on measurement
    // (ulp ~64 at -1e9 collapses real score deltas). Floor at S=512:
    // 2.80e-07, ~14x margin (row-0 one-hot witness).
    {"masked_softmax", 4e-6, 1e-5, ReductionClass::Shallow,
     NonFinitePolicy::Declared,
     "additive -Inf causal masks; no fully-masked rows in pipeline cases"},
    // swiglu (F-12): own row, elementwise constants. Declared enumeration
    // differs from silu's: +Inf gate with up=0 or up=NaN is NaN (+Inf*0
    // indeterminate); +Inf gate with up>0 is +Inf, up<0 is -Inf; -Inf or
    // NaN gate is NaN. Benign floor 1.02e-07 (~10x at 1e-6); regime-edge
    // 3.74e-08; silu's -88.72 bound inherits through the silu stage.
    {"swiglu", 1e-6, 1e-5, ReductionClass::None, NonFinitePolicy::Declared,
     "benign N(0,1) inputs; value comparison only while -gate < 88.72"},
    // Embedding lookup (ADR 0002 §6): pure data movement, no arithmetic —
    // exact family, floor 0 by construction (the F64 reference is the
    // promoted gathered F32 table bits, so kernel == reference bitwise).
    // Elementwise-class constants for table consistency; policy Undeclared
    // so non-finite table content fails loudly. ids-domain policing
    // (integral, in [0, vocab)) is the op's out-contract, not the row's.
    {"embed", 1e-6, 1e-5, ReductionClass::None, NonFinitePolicy::Undeclared,
     "gather semantics; exact family, floor 0"},
    // RoPE (ADR 0005): rotation-only, half-split, composed-first — per-element
    // rounding is bit-identical to the composed mul/−mul/add chain (exact
    // sign flip, no FMA across op calls). Own row at elementwise-class
    // constants per the row-not-reuse rule; floor is position-flat
    // (rotation-only boundary — the pos·theta F32 channel lives outside the
    // op by the §1.2 decision). Derivation cites the committed-bits floor
    // measured in the generator's certification run.
    {"rope", 1e-6, 1e-5, ReductionClass::None, NonFinitePolicy::Undeclared,
     "benign N(0,1) inputs; position-flat (rotation-only boundary)"},
    // The whole decoder, composed, against an F64 run from the ids (ADR 0003
    // §2 amendment, ADR 0010): error accumulated over every stage, so only
    // the final logits are scored by it.
    {"decoder_e2e", 2e-5, 1e-5, ReductionClass::Deep,
     NonFinitePolicy::Undeclared,
     "random weights N(0,1)/sqrt(fan_in), N(0,1) token matrix, gains near 1; "
     "layers <= 24, d <= 896, S <= 256"},
    // Trained weights (ADR 0003 §2 amendment, ADR 0014): both rows apply to
    // ONE position's vector at a time, so scale is that position's largest
    // value. model_hidden is applied to the whole vector and, because a few
    // huge channels would set the scale, again without the 16 largest.
    {"model_hidden", 5e-4, 1e-5, ReductionClass::Deep,
     NonFinitePolicy::Undeclared,
     "Qwen2.5-0.5B-Instruct hidden states per position, S <= 2048, vs F64"},
    {"model_logits", 2e-4, 1e-5, ReductionClass::Deep,
     NonFinitePolicy::Undeclared,
     "Qwen2.5-0.5B-Instruct logits per position, S <= 2048, vs F64"},
    // The same positions on the GPU (ADR 0004).
    {"metal_model_logits", 1e-4, 1e-5, ReductionClass::Deep,
     NonFinitePolicy::Undeclared,
     "Qwen2.5-0.5B-Instruct logits per position on Metal, S <= 2048, vs F64"},
};

// Unknown row tuple is a hard error (ADR 0003 §4 reader step 1/5).
inline const ToleranceRow& row_by_name(std::string_view name) {
  for (const ToleranceRow& r : kToleranceRows) {
    if (name == r.name) return r;
  }
  throw std::runtime_error(std::string("unknown tolerance row: ") +
                           std::string(name));
}

// Failure-report fields (ADR 0003 §3, contract — the Python generator's
// report must be field-identical): op, row + criterion revision, worst
// element (largest |d| - bound, first index on ties) with |d| and its
// bound, and first non-finite position with kind and side.
struct CloseReport {
  bool pass = false;
  std::string detail;
};

namespace detail {

enum class NonFiniteKind : std::uint8_t { Nan, PlusInf, MinusInf, Finite };

inline NonFiniteKind classify(double v) {
  if (std::isnan(v)) return NonFiniteKind::Nan;
  if (std::isinf(v))
    return v > 0 ? NonFiniteKind::PlusInf : NonFiniteKind::MinusInf;
  return NonFiniteKind::Finite;
}

inline const char* kind_name(NonFiniteKind k) {
  switch (k) {
    case NonFiniteKind::Nan:
      return "nan";
    case NonFiniteKind::PlusInf:
      return "+inf";
    case NonFiniteKind::MinusInf:
      return "-inf";
    case NonFiniteKind::Finite:
      return "finite";
  }
  return "?";
}

}  // namespace detail

// The §3 criterion. Both sides must already be F64 (the caller promotes the
// kernel's F32 output before calling — promotion is never done in F32).
// Pure: no gtest calls, so the sentinel/drift tests can assert verdicts.
inline CloseReport evaluate_close(const char* op, std::span<const double> got,
                                  std::span<const double> want,
                                  const ToleranceRow& row) {
  CloseReport r;
  const std::size_t n = want.size();
  if (got.size() != n) {
    r.detail = std::string("op=") + op + " row=" + row.name +
               " criterion_revision=1: element count mismatch got=" +
               std::to_string(got.size()) + " reference=" + std::to_string(n);
    return r;
  }
  // Empty output: pass vacuously, scale := 0; no max is computed (C++
  // max_element on an empty range dereferences end(); NumPy raises).
  if (n == 0) {
    r.pass = true;
    return r;
  }

  // Per-element classification first, before any tolerance math.
  // Declared rows compare non-finite values by identity (same kind, same
  // position); finite elements continue to the criterion and non-finite
  // elements are excluded from scale. Undeclared rows fail on any
  // non-finite value with the diagnostic naming the side — the guard
  // exists because ref-side +Inf makes atol itself infinite (silent pass)
  // and ref-side NaN poisons the diagnostic into "tolerance exceeded".
  enum class PairClass : std::uint8_t { Finite, IdentityNonFinite };
  std::vector<PairClass> cls(n, PairClass::Finite);
  for (std::size_t i = 0; i < n; ++i) {
    const detail::NonFiniteKind g = detail::classify(got[i]);
    const detail::NonFiniteKind w = detail::classify(want[i]);
    if (g == detail::NonFiniteKind::Finite &&
        w == detail::NonFiniteKind::Finite) {
      continue;
    }
    if (row.nonfinite == NonFinitePolicy::Undeclared) {
      const bool got_side = g != detail::NonFiniteKind::Finite;
      r.detail =
          std::string("op=") + op + " row=" + row.name +
          " criterion_revision=1: non-finite at idx=" + std::to_string(i) +
          " side=" + (got_side ? "got" : "reference") +
          " kind=" + detail::kind_name(got_side ? g : w);
      return r;
    }
    if (g != w) {
      r.detail = std::string("op=") + op + " row=" + row.name +
                 " criterion_revision=1: non-finite mismatch at idx=" +
                 std::to_string(i) + " got=" + detail::kind_name(g) +
                 " reference=" + detail::kind_name(w);
      return r;
    }
    cls[i] = PairClass::IdentityNonFinite;
  }

  // Criterion: scale over finite reference elements only; all-zero
  // reference reduces to exact-zero (never default scale to 1.0).
  double scale = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (cls[i] == PairClass::Finite) {
      scale = std::max(scale, std::abs(want[i]));
    }
  }
  const double atol = row.atol_scale * scale;

  r.pass = true;  // verdict polarity: only the d > bound test flips it
  double worst_slack = -1.0;
  std::size_t worst_i = 0;
  double worst_d = 0.0;
  double worst_bound = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (cls[i] == PairClass::IdentityNonFinite) continue;
    const double d = std::abs(got[i] - want[i]);
    const double bound = atol + row.rtol * std::abs(want[i]);
    // Tie is <=: exactly-at-bound passes.
    if (d > bound) r.pass = false;
    const double slack = d - bound;
    if (slack >
        worst_slack) {  // strictly greater keeps the first index on ties
      worst_slack = slack;
      worst_i = i;
      worst_d = d;
      worst_bound = bound;
    }
  }
  if (!r.pass) {
    r.detail =
        std::string("op=") + op + " row=" + row.name +
        " criterion_revision=1: worst element idx=" + std::to_string(worst_i) +
        " |d|=" + std::to_string(worst_d) +
        " bound=" + std::to_string(worst_bound) +
        " (slack=" + std::to_string(worst_slack) + ")" +
        " scale=" + std::to_string(scale) + " atol=" + std::to_string(atol) +
        " rtol=" + std::to_string(row.rtol);
  }
  return r;
}

// gtest-facing wrapper: promotes the kernel's F32 output to F64 *before*
// comparing (reads through the const accessor, so read-only tensors work),
// then evaluates the row and reports failure through gtest. Takes a row,
// never raw numbers — callers select, they do not invent (ADR 0003 §5).
inline void expect_close(const char* op, const Tensor& got,
                         std::span<const double> want,
                         const ToleranceRow& row) {
  if (got.dtype() != DType::F32) {
    ADD_FAILURE() << op << ": got tensor dtype is not F32";
    return;
  }
  if (!got.is_contiguous()) {
    ADD_FAILURE() << op << ": got tensor is not contiguous";
    return;
  }
  const auto* p = static_cast<const float*>(got.data());
  std::vector<double> got64(static_cast<std::size_t>(got.numel()));
  for (std::size_t i = 0; i < got64.size(); ++i) {
    got64[i] = static_cast<double>(p[i]);
  }
  const CloseReport r = evaluate_close(op, got64, want, row);
  if (!r.pass) {
    ADD_FAILURE() << r.detail;
  }
}

// Fixed-seed PRNG for directly-constructed cases (sentinel, §7 targeted
// cases). Seeded generation is never used to reconstruct file inputs
// (ADR 0003 §4: the file carries the input bits; the seed is provenance).
inline std::mt19937_64 seeded_rng(std::uint64_t seed) {
  return std::mt19937_64{seed};
}

}  // namespace forge::testing
