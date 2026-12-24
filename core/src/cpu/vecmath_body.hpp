// The exp-based ops, written once and included once per instruction set (no
// include guard on purpose). The including file opens a namespace and
// provides:
//
// - FORGE_TARGET: function attribute selecting the ISA (or empty).
// - Vec, kW: vector type and its float count.
// - vload, vstore, vdup, vadd, vsub, vmul, vdiv.
// - vmadd(a, b, c): a * b + c with this kernel's rounding.
// - vclamp(x, lo, hi): x limited to [lo, hi]; a NaN x stays NaN.
// - vldexp(p, z): p * 2^n, where z is n + kShifter as computed below; done in
//   two steps so that results reach the subnormals and infinity.
//
// There is no scalar path: a tail goes through a padded vector, so a value
// cannot depend on where it sits. Files including this are built with
// -ffp-contract=off.

// exp(x) = 2^n * exp(r) with n = round(x / ln 2) and |r| <= ln(2) / 2, and
// exp(r) = 1 + (r + r^2 q(r)). Coefficients: lab/exp_coeffs.py. Worst error
// measured over all F32 inputs: forge_exp_accuracy.
FORGE_TARGET inline Vec vexp(Vec x) noexcept {
  // Past these the result is 0 or +Inf already.
  x = vclamp(x, vdup(-104.0f), vdup(89.0f));
  const Vec z = vmadd(x, vdup(0x1.715476p+0f), vdup(kShifter));
  const Vec n = vsub(z, vdup(kShifter));
  // ln 2 in two parts, the first short enough that n * part is exact.
  Vec r = vmadd(n, vdup(-0x1.62e4p-1f), x);
  r = vmadd(n, vdup(-0x1.7f7d1cp-20f), r);
  Vec q = vdup(0x1.6a23dp-10f);
  q = vmadd(q, r, vdup(0x1.123a2p-7f));
  q = vmadd(q, r, vdup(0x1.5558f2p-5f));
  q = vmadd(q, r, vdup(0x1.555492p-3f));
  q = vmadd(q, r, vdup(0x1.fffffcp-2f));
  const Vec p = vadd(vdup(1.0f), vmadd(q, vmul(r, r), r));
  return vldexp(p, z);
}

enum class Op { Exp, Sigmoid, Silu, Swiglu };

// One op on one vector; y is read by Swiglu only. The order of the arithmetic
// is that of the scalar formulas in ops.hpp.
template <Op op>
FORGE_TARGET inline Vec apply(Vec x, Vec y) noexcept {
  if constexpr (op == Op::Exp) {
    return vexp(x);
  } else {
    const Vec d = vadd(vdup(1.0f), vexp(vsub(vdup(0.0f), x)));
    if constexpr (op == Op::Sigmoid) {
      return vdiv(vdup(1.0f), d);
    } else if constexpr (op == Op::Silu) {
      return vdiv(x, d);
    } else {
      return vmul(vdiv(x, d), y);
    }
  }
}

template <Op op>
FORGE_TARGET void map(const float* x, const float* y, float* out,
                      Dim n) noexcept {
  Dim i = 0;
  for (; i + kW <= n; i += kW) {
    const Vec vy = op == Op::Swiglu ? vload(y + i) : vdup(0.0f);
    vstore(out + i, apply<op>(vload(x + i), vy));
  }
  if (i == n) return;
  float bx[kW] = {}, by[kW] = {}, bo[kW];
  for (Dim j = 0; i + j < n; ++j) {
    bx[j] = x[i + j];
    if constexpr (op == Op::Swiglu) by[j] = y[i + j];
  }
  vstore(bo, apply<op>(vload(bx), vload(by)));
  for (Dim j = 0; i + j < n; ++j) out[i + j] = bo[j];
}

FORGE_TARGET void exp_n(const float* x, float* out, Dim n) noexcept {
  map<Op::Exp>(x, nullptr, out, n);
}
FORGE_TARGET void sigmoid_n(const float* x, float* out, Dim n) noexcept {
  map<Op::Sigmoid>(x, nullptr, out, n);
}
FORGE_TARGET void silu_n(const float* x, float* out, Dim n) noexcept {
  map<Op::Silu>(x, nullptr, out, n);
}
FORGE_TARGET void swiglu_n(const float* gate, const float* up, float* out,
                           Dim n) noexcept {
  map<Op::Swiglu>(gate, up, out, n);
}
