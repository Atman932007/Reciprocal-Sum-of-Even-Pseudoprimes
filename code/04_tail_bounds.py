"""
04_tail_bounds.py - the A2 sum, the analytic terms B3, B4, B5, and Theorem 1's total.

What this checks from the paper
  * A2 (direct computation, needs ell_2(p) for p <= Y0 = 6.5e7):
        sum_{36<=k<=38} sum_{y_k < p <= z_k, ell odd} 1/(4 p ell)
      + sum_{39<=k<=130} sum_{y_k < p <= Y0, ell odd} 1/(4 p ell)            < 0.000070
  * B3(z) = M log2 ( -2 a1 Ei((2a1-1) log z) + z^{2a1-1} / log z )            Eq. (10)
    B4(z) = (1+a1) M / ((1+a1-2a2) z^{1+a1-2a2})                              Eq. (11)
    B5(z) = -(1 + 1/log z)/(z^{a2} log z) + (1+a2) int_z^inf (1/log t + 1.2762/log^2 t) dt/t^{1+a2}
    (each closed form is cross-checked against direct numerical integration)
  * the three sums in the final display:
        sum_{39<=k<=130} (c_k B3 + d_k B4 + 0.25 B5)(Y0)     -> 0.000925
        sum_{k>=131}     (c_k B3 + d_k B4 + 0.25 B5)(y_k)    -> 0.000535
        sum_{k>=36}      2 (B3 + B4 + B5)(z_k)               -> 0.001185
  * Theorem 1: total < 0.0059 and > 0.000011

Usage
  python 04_tail_bounds.py
  python 04_tail_bounds.py --A1 0.000137   # plug in your own A1 value (e.g. from script 03)
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.integrate import quad
from scipy.special import expi  # Ei(x), also for x < 0

from common import (A1, A2, DUSART_C, M_CONST, PAPER, Y0, c_k, compare, d_k,
                    odd_order_primes, y_k, z_k)

LOG2 = math.log(2)


# ---------------------------------------------------------------------------
# B3, B4, B5 in closed form (vectorised over z)
# ---------------------------------------------------------------------------
def B3(z):
    L = np.log(z)
    return M_CONST * LOG2 * (-2 * A1 * expi((2 * A1 - 1) * L) + z ** (2 * A1 - 1) / L)


def B4(z):
    e = 1 + A1 - 2 * A2
    return (1 + A1) * M_CONST / (e * z**e)


def B5(z):
    L = np.log(z)
    integral = -expi(-A2 * L) + DUSART_C * (A2 * expi(-A2 * L) + 1 / (z**A2 * L))
    return -(1 + 1 / L) / (z**A2 * L) + (1 + A2) * integral


# Same three functions by brute-force numerical integration (substitute t = e^v)
def B3_numeric(z):
    f = lambda v: (1 + v) / v**2 * math.exp(-(1 - 2 * A1) * v)
    return M_CONST * LOG2 * quad(f, math.log(z), np.inf)[0]


def B4_numeric(z):
    f = lambda v: math.exp(-(1 + A1 - 2 * A2) * v)
    return (1 + A1) * M_CONST * quad(f, math.log(z), np.inf)[0]


def B5_numeric(z):
    L = math.log(z)
    f = lambda v: (1 / v + DUSART_C / v**2) * math.exp(-A2 * v)
    return -(1 + 1 / L) / (z**A2 * L) + (1 + A2) * quad(f, L, np.inf)[0]


# ---------------------------------------------------------------------------
def A2_direct() -> float:
    data = odd_order_primes(Y0)
    P, ell = data["p"].astype(float), data["ell"].astype(float)
    w = 1 / (4 * P * ell)
    cum = np.concatenate(([0.0], np.cumsum(w)))       # cum[j] = sum of first j weights

    def S(lo, hi):  # sum of w over lo < p <= hi
        return cum[np.searchsorted(P, hi, side="right")] - cum[np.searchsorted(P, lo, side="right")]

    part1 = sum(S(y_k(k), z_k(k)) for k in range(36, 39))
    part2 = sum(S(y_k(k), Y0) for k in range(39, 131))
    return part1 + part2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--A1", type=float, default=PAPER["A1_total"], help="value used for A1 (default: paper's)")
    ap.add_argument("--kmax", type=int, default=200_000,
                    help="truncation of the infinite k sums (y_k overflows float64 past ~2e5)")
    args = ap.parse_args()

    print("=" * 72)
    print("Closed forms vs numerical integration")
    print("=" * 72)
    for z in (y_k(131), Y0, z_k(36), z_k(60)):
        print(f"  z = {z:10.4g}:  B3 {B3(z):.6e} / {B3_numeric(z):.6e}   "
              f"B4 {B4(z):.6e} / {B4_numeric(z):.6e}   B5 {B5(z):.6e} / {B5_numeric(z):.6e}")

    print("\n" + "=" * 72)
    print("The three analytic sums")
    print("=" * 72)
    k = np.arange(39, 131)
    s_Y0 = float(np.sum(c_k(k) * B3(Y0) + d_k(k) * B4(Y0) + 0.25 * B5(Y0)))

    k = np.arange(131, args.kmax + 1, dtype=float)
    y = y_k(k)
    terms = c_k(k) * B3(y) + d_k(k) * B4(y) + 0.25 * B5(y)
    s_yk = float(np.sum(terms))

    k = np.arange(36, 400, dtype=float)  # z_k grows like e^{k/2}: converges very fast
    z = z_k(k)
    s_zk = float(np.sum(2 * (B3(z) + B4(z) + B5(z))))

    compare("sum_{39..130} (c B3 + d B4 + B5/4)(Y0)", s_Y0, PAPER["Y0_terms"])
    compare("sum_{k>=131}  (c B3 + d B4 + B5/4)(y_k)", s_yk, PAPER["yk_terms"])
    print(f"     (last term kept, k = {args.kmax:,}: {terms[-1]:.2e}; the y_k sum converges slowly)")
    compare("sum_{k>=36}   2 (B3 + B4 + B5)(z_k)", s_zk, PAPER["zk_terms"])
    shares = {"B3": float(np.sum(2 * B3(z))), "B4": float(np.sum(2 * B4(z))), "B5": float(np.sum(2 * B5(z)))}
    print("     split of the z_k sum: " + ", ".join(f"{a} {b:.6f}" for a, b in shares.items()))

    print("\n" + "=" * 72)
    print("A2 by direct computation over primes <= Y0")
    print("=" * 72)
    a2 = A2_direct()
    compare("A2", a2, PAPER["A2"])

    print("\n" + "=" * 72)
    print("Theorem 1")
    print("=" * 72)
    small = PAPER["small_range_sum"]
    total = 0.000012 + args.A1 + a2 + s_Y0 + s_yk + s_zk
    compare("small range N <= 1e16 (Eq. (7), rounded up)", 0.000012)
    compare("A1 (value used)", args.A1)
    compare("A2 (ours)", a2)
    compare("analytic sums (ours)", s_Y0 + s_yk + s_zk)
    compare("upper bound for the full sum", total, PAPER["upper"])
    print(f"  upper bound < 0.0059 ? {total < PAPER['upper']}")
    print(f"  lower bound: sum over N <= 1e16 = {small} > 0.000011 ? {small > PAPER['lower']}")
    print(f"  so the reciprocal sum lies in ({PAPER['lower']}, {total:.6f})")


if __name__ == "__main__":
    main()
