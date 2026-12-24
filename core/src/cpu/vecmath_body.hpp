// The exp-based ops, written once and included once per instruction set (no
// include guard on purpose). The including file opens a namespace and
// provides:
//
// - FORGE_TARGET: function attribute selecting the ISA (or empty).
// - Vec, kW: vector type and its float count.
// - vload, vstore, vdup, vadd, vsub, vmul, vdiv.
// - vmax: the larger of two lanes; which one a NaN lane gives is unspecified.
// - vmadd(a, b, c): a * b + c with this kernel's rounding.
// - vclamp(x, lo, hi): x limited to [lo, hi]; a NaN x stays NaN.
// - vldexp(p, z): p * 2^n, where z is n + kShifter as computed below; done in
//   two steps so that results reach the subnormals and infinity. The factors
//   are built from their bits: 2^-127 gives +0 and 2^128 gives +Inf.
//
// There is no scalar path: a tail goes through a padded vector, so a value
// cannot depend on where it sits. Files including this are built with
// -ffp-contract=off.

// exp(x) = 2^n * exp(r) with n = round(x / ln 2) and |r| <= ln(2) / 2, and
// exp(r) = 1 + (r + r^2 q(r)). Coefficients: lab/exp_coeffs.py. Worst error
// measured over all F32 inputs: forge_exp_accuracy.
FORGE_TARGET inline Vec vexp(Vec x) noexcept {
  // The bounds are -253.5 ln 2 and 255.5 ln 2, so that at either of them one
  // of vldexp's two factors is exactly +0 (2^-127 built from bits) or +Inf
  // (2^128), in every rounding mode. So exp(-Inf) is +0 and exp(+Inf) is +Inf
  // whatever the caller's mode; a bound that left a finite product would round
  // it to the smallest or largest finite number in a directed mode.
  x = vclamp(x, vdup(-175.7f), vdup(177.1f));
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

// The reductions (ops.hpp) accumulate in kLanes lanes, element i in lane
// i % kLanes, whatever the vector width. kV vectors hold the lanes.
inline constexpr Dim kV = kLanes / kW;

// The first n < kLanes values of x, then `fill` up to kLanes.
FORGE_TARGET inline void pad(const float* x, Dim n, float fill,
                             float (&out)[kLanes]) noexcept {
  for (Dim j = 0; j < kLanes; ++j) out[j] = j < n ? x[j] : fill;
}

// Lane j + w onto lane j for w = 8, 4, 2, 1.
template <class Combine>
FORGE_TARGET inline float reduce(const Vec (&acc)[kV],
                                 Combine combine) noexcept {
  float s[kLanes];
  for (Dim r = 0; r < kV; ++r) vstore(s + r * kW, acc[r]);
  for (Dim w = kLanes / 2; w > 0; w /= 2) {
    for (Dim j = 0; j < w; ++j) s[j] = combine(s[j], s[j + w]);
  }
  return s[0];
}

FORGE_TARGET float row_max(const float* x, Dim n) noexcept {
  constexpr float kLowest = -std::numeric_limits<float>::infinity();
  Vec acc[kV];
  for (Vec& a : acc) a = vdup(kLowest);
  const auto take = [&](const float* p) FORGE_TARGET {
    for (Dim r = 0; r < kV; ++r) acc[r] = vmax(acc[r], vload(p + r * kW));
  };
  Dim i = 0;
  for (; i + kLanes <= n; i += kLanes) take(x + i);
  if (i < n) {
    float tail[kLanes];
    pad(x + i, n - i, kLowest, tail);
    take(tail);
  }
  return reduce(acc, [](float a, float b) { return a > b ? a : b; });
}

// out[i] = exp(x[i] - max) / sum of those.
FORGE_TARGET void softmax_row(const float* x, float* out, Dim n) noexcept {
  const Vec m = vdup(row_max(x, n));
  Vec acc[kV];
  for (Vec& a : acc) a = vdup(0.0f);
  Dim i = 0;
  for (; i + kLanes <= n; i += kLanes) {
    for (Dim r = 0; r < kV; ++r) {
      const Vec e = vexp(vsub(vload(x + i + r * kW), m));
      vstore(out + i + r * kW, e);
      acc[r] = vadd(acc[r], e);
    }
  }
  if (i < n) {
    float tail[kLanes];
    pad(x + i, n - i, 0.0f, tail);
    for (Dim r = 0; r < kV; ++r) {
      vstore(tail + r * kW, vexp(vsub(vload(tail + r * kW), m)));
    }
    for (Dim j = 0; i + j < n; ++j) out[i + j] = tail[j];
    for (Dim j = n - i; j < kLanes; ++j) tail[j] = 0.0f;
    for (Dim r = 0; r < kV; ++r) acc[r] = vadd(acc[r], vload(tail + r * kW));
  }
  const float sum = reduce(acc, [](float a, float b) { return a + b; });
  // Division is correctly rounded, so the compiler may vectorize this.
  for (Dim j = 0; j < n; ++j) out[j] /= sum;
}

// out[i] = x[i] / sqrt(sum(x^2) * (1/n) + eps). Every step of the sum is a
// multiply then an add on every kernel, so all kernels give the same bits.
FORGE_TARGET void rmsnorm_row(const float* x, float* out, Dim n,
                              float eps) noexcept {
  Vec acc[kV];
  for (Vec& a : acc) a = vdup(0.0f);
  const auto take = [&](const float* p) FORGE_TARGET {
    for (Dim r = 0; r < kV; ++r) {
      const Vec v = vload(p + r * kW);
      acc[r] = vadd(acc[r], vmul(v, v));
    }
  };
  Dim i = 0;
  for (; i + kLanes <= n; i += kLanes) take(x + i);
  if (i < n) {
    float tail[kLanes];
    pad(x + i, n - i, 0.0f, tail);
    take(tail);
  }
  const float sum = reduce(acc, [](float a, float b) { return a + b; });
  const float denom = std::sqrt(sum * (1.0f / static_cast<float>(n)) + eps);
  for (Dim j = 0; j < n; ++j) out[j] = x[j] / denom;
}
