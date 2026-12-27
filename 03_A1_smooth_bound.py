"""
03_A1_smooth_bound.py - the smooth part A1 (largest prime factor p <= y_k).

A1 = { N = 2n even psp : P(N) <= y_{floor(log N)} },  y_k = e^{1.56 sqrt k}.
For N in (e^k, e^{k+1}] we have n in (e^k/2, e^{k+1}/2], and n is

  * odd,
  * built only from primes p <= y_k with ell_2(p) odd (Lemma 2),
  * squarefree with respect to primes < 3511 (Lemma 5).

Rankin's trick (Lemma 8, Eq. (3), with Remark 9) then gives, for any 0 < s < 1,

  sum_{n > x, n as above} 1/n  <=  x^{-s} * prod_{3 <= p <= y, ell_2(p) odd} f_s(p)

  f_s(p) = 1 + p^{s-1}             for p < 3511       (squarefree there)
  f_s(p) = 1 + 1/(p^{1-s} - 1)     for p >= 3511      (powers allowed)

The paper uses  s = log(e^{0.8} u log u) / log y,   u = log x / log y,  x = e^k/2, y = y_k,
and reports  sum_{36<=k<=120} <= 0.004024,  the range k > 120 <= 0.002251  (Eq. (4)),
so  sum over A1 <= (0.004024 + 0.002251)/2 < 0.003138.

What this script does
  1. k = 36..120: the exact Euler product above with the paper's s, and with the best s.
  2. k > 120: (a) Eq. (4) evaluated literally (it is a bound for ALL y-smooth n,
                  without the Remark 9 restrictions),
              (b) the restricted product: exact for p <= Y0, plus a rigorous Dusart-based
                  bound for primes in (Y0, y_k] (which ignores the odd-order restriction there),
              (c) the same with the primes above Y0 scaled by 7/24 (heuristic only).
"""
from __future__ import annotations

import argparse
import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from common import DUSART_C, EPS_NP, PAPER, WIEFERICH_MIN, Y0, compare, odd_order_primes, y_k

LOG2 = math.log(2)


def paper_s(logx: float, logy: float) -> float:
    u = logx / logy
    return (0.8 + math.log(u * math.log(u))) / logy


def log_euler_product(s: float, logp: np.ndarray, small: np.ndarray) -> float:
    """sum of log f_s(p) over the given primes. small[i] is True when p_i < 3511."""
    t = np.exp((s - 1) * logp)                       # p^{s-1}
    return float(np.sum(np.where(small, np.log1p(t), -np.log1p(-t))))
    # note: log(1 + 1/(p^{1-s}-1)) = log(1/(1 - p^{s-1})) = -log(1 - t)


def dusart_tail(s: float, P0: float, pi_P0: int, logy: float) -> float:
    """
    Rigorous upper bound for  sum_{P0 < p <= y} -log(1 - p^{s-1})   over ALL primes.
    -log(1-t) <= t/(1-t) <= t / (1 - P0^{s-1}),  and  sum_{P0<p<=y} p^{s-1}  is bounded by
    partial summation with  pi(t) <= t/log t (1 + 1.2762/log t)  and the exact pi(P0).
    """
    y = math.exp(logy)
    if y <= P0:
        return 0.0
    pi_up = lambda t: t / math.log(t) * (1 + DUSART_C / math.log(t))
    boundary = pi_up(y) * y ** (s - 1) - pi_P0 * P0 ** (s - 1)
    # integral of pi_up(t) (1-s) t^{s-2} dt, substituted t = e^v
    integrand = lambda v: (1 - s) * math.exp(s * v) / v * (1 + DUSART_C / v)
    integral, _ = quad(integrand, math.log(P0), logy, limit=200)
    return (boundary + integral) / (1 - P0 ** (s - 1))


def eq4_bound(logx: float, logy: float) -> float | None:
    """Right side of Eq. (4); None when its conditions u >= 3, s <= 1/3 fail."""
    u = logx / logy
    if u < 3:
        return None
    s = math.log(u * math.log(u)) / logy
    if s > 1 / 3:
        return None
    return 25 * math.exp((1 + EPS_NP) * u - u * math.log(u * math.log(u))) / (2**s - 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kmax", type=int, default=3000, help="last k summed for the k > 120 range")
    args = ap.parse_args()

    data = odd_order_primes(Y0)
    P, pi_P0 = data["p"].astype(float), data["pi_limit"]
    logp_all = np.log(P)
    small_all = P < WIEFERICH_MIN

    # ------------------------------------------------------------------ k = 36..120
    print("=" * 72)
    print("A1, 36 <= k <= 120: x^{-s} * restricted Euler product (Eq. (3) + Remark 9)")
    print("=" * 72)
    print(f"  {'k':>4} {'y_k':>11} {'u':>6} {'s_paper':>8} {'bound(s_paper)':>15} {'s_best':>7} {'bound(s_best)':>14}")
    tot_paper = tot_best = 0.0
    for k in range(36, 121):
        logx, logy = k - LOG2, 1.56 * math.sqrt(k)
        j = int(np.searchsorted(P, math.exp(logy), side="right"))
        lp, sm = logp_all[:j], small_all[:j]
        f = lambda s: -s * logx + log_euler_product(s, lp, sm)
        s0 = paper_s(logx, logy)
        b0 = math.exp(f(s0))
        best = minimize_scalar(f, bounds=(1e-4, 0.95), method="bounded")
        b1 = math.exp(best.fun)
        tot_paper += b0
        tot_best += b1
        if k % 6 == 0 or k in (36, 120):
            print(f"  {k:>4} {math.exp(logy):>11.4g} {logx / logy:>6.2f} {s0:>8.4f} {b0:>15.4e} {best.x:>7.4f} {b1:>14.4e}")
    print()
    compare("sum, paper's s", tot_paper, PAPER["A1_k36_120"])
    compare("sum, best s for each k", tot_best)

    # ------------------------------------------------------------------ k > 120
    print("\n" + "=" * 72)
    print(f"A1, k > 120 (summed up to k = {args.kmax})")
    print("=" * 72)
    eq4_sum, rig_sum, heur_sum = 0.0, 0.0, 0.0
    rows = []
    for k in range(121, args.kmax + 1):
        logx, logy = k - LOG2, 1.56 * math.sqrt(k)
        e4 = eq4_bound(logx, logy)
        eq4_sum += e4 or 0.0

        j = int(np.searchsorted(P, math.exp(logy), side="right"))
        lp, sm = logp_all[:j], small_all[:j]

        def g(s, w):  # log of bound; w = weight on the primes above Y0 (1 = rigorous)
            return -s * logx + log_euler_product(s, lp, sm) + w * dusart_tail(s, Y0, pi_P0, logy)

        rig = math.exp(minimize_scalar(lambda s: g(s, 1.0), bounds=(1e-3, 0.9), method="bounded").fun)
        heu = math.exp(minimize_scalar(lambda s: g(s, 7 / 24), bounds=(1e-3, 0.9), method="bounded").fun)
        rig_sum += rig
        heur_sum += heu
        if k in (121, 125, 130, 140, 160, 200, 300, 500, 1000) or k == args.kmax:
            rows.append((k, math.exp(logy), e4, rig, heu))
        if k > 400 and max(e4 or 0, rig, heu) < 1e-14 * max(eq4_sum, rig_sum, 1e-300):
            break
    print(f"  {'k':>5} {'y_k':>11} {'Eq.(4)':>12} {'restricted':>12} {'heur. 7/24':>12}")
    for k, y, e4, rig, heu in rows:
        print(f"  {k:>5} {y:>11.4g} {e4 if e4 else float('nan'):>12.4e} {rig:>12.4e} {heu:>12.4e}")
    print()
    compare("(a) Eq. (4) literally", eq4_sum, PAPER["A1_k121_up"])
    compare("(b) restricted product, rigorous", rig_sum, PAPER["A1_k121_up"])
    compare("(c) restricted product, 7/24 heuristic", heur_sum)

    print("\n" + "=" * 72)
    print("A1 total = (sum k<=120 + sum k>120) / 2")
    print("=" * 72)
    compare("paper's s  + (b)", (tot_paper + rig_sum) / 2, PAPER["A1_total"])
    compare("best s     + (b)", (tot_best + rig_sum) / 2, PAPER["A1_total"])
    compare("best s     + (c)  [heuristic]", (tot_best + heur_sum) / 2)


if __name__ == "__main__":
    main()
