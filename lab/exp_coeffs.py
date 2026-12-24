#!/usr/bin/env python3
"""Derives the polynomial used by core/src/cpu/vecmath.

exp(r) ~= 1 + r + r^2 * q(r) on |r| <= ln(2)/2, with q chosen to minimise the
largest RELATIVE error of the whole expression (Lawson's iteration: weighted
least squares whose weights grow where the error is large). The coefficients
are printed as F32 hex floats, with the error they give when evaluated in F64.
The F32 accuracy of the whole function, rounding included, is measured
exhaustively by forge_exp_accuracy, not here.

Usage: python3 lab/exp_coeffs.py [degree of q]     (needs numpy)
"""

import sys

import numpy as np


def fit(degree, rounds=400):
    half = np.log(2.0) / 2 * 1.0005  # a hair wider: reduction rounds too
    # Chebyshev nodes: dense at the ends, where the error peaks.
    n = 6000
    r = half * np.cos(np.pi * (np.arange(n) + 0.5) / n)
    r = r[np.abs(r) > 1e-4]
    target = (np.expm1(r) - r) / (r * r)
    # relative error of 1 + r + r^2 q  ==  r^2 (q - target) / exp(r)
    scale = r * r / np.exp(r)
    powers = np.vander(r, degree + 1, increasing=True)
    weight = np.ones_like(r)
    for _ in range(rounds):
        w = np.sqrt(weight) * scale
        coeffs = np.linalg.lstsq(powers * w[:, None], target * w, rcond=None)[0]
        error = np.abs(scale * (powers @ coeffs - target))
        weight *= error / error.max() + 1e-12
        weight /= weight.sum()
    return coeffs, r, scale, powers, target


def main():
    degree = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    coeffs, r, scale, powers, target = fit(degree)
    rounded = coeffs.astype(np.float32)
    for name, c in (("F64 coefficients", coeffs), ("rounded to F32", rounded)):
        error = np.abs(scale * (powers @ c.astype(np.float64) - target)).max()
        print(f"{name}: max relative error {error:.3e} "
              f"({error / 2.0 ** -24:.3f} x 2^-24)")
    for i, c in enumerate(rounded):
        print(f"  q{i} = {float(c).hex()}f  // {float(c):.9g}")


if __name__ == "__main__":
    main()
