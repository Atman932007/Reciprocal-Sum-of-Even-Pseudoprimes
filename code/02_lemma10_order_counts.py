"""
02_lemma10_order_counts.py - primes with small odd order of 2 (Lemma 10).

Q_{a,b} = { p > 2 : ell_2(p) odd and p^a < ell_2(p) <= p^b },   Q_{a,b}(x) = #(Q_{a,b} up to x)

What this checks from the paper (for all primes up to --limit, default Y0 = 6.5e7)
  * Lemma 10 : Q_{0,0.4}(x)    < M x^0.8   for all x
               Q_{0.4,0.48}(x) < M x^0.96  for x >= 337,      M = 0.00754
  * Ineq. (6): log( product of p in Q_{0,0.4}, p <= x ) <= 0.17333 x^0.8
  * Background: the share of primes with ell_2(p) odd tends to 7/24 (Hasse's theorem);
    only these primes can divide an even pseudoprime (Lemma 2).

The paper verified Lemma 10 by computer up to e^23 (about 9.7e9) with Pari/GP; plain
Python reaches ~1e8 comfortably, so we test a smaller range and show the trend.

Usage
  python 02_lemma10_order_counts.py              # primes <= 6.5e7 (first run ~1 min, then cached)
  python 02_lemma10_order_counts.py --limit 1e7
"""
from __future__ import annotations

import argparse

import numpy as np

from common import A1, A2, M_CONST, PAPER, Y0, odd_order_primes, plot_dir


def worst_ratio(p_sorted: np.ndarray, exponent: float, x_min: float = 0.0):
    """
    Q(x) jumps by 1 at each prime p_i of the set, and M x^e is increasing,
    so max_x Q(x) / (M x^e) is reached at some p_i, where Q(p_i) = i.
    Returns (max ratio, the prime where it happens). Only x >= x_min is considered.
    """
    counts = np.arange(1, len(p_sorted) + 1)
    sel = p_sorted >= x_min
    if not sel.any():
        return 0.0, None
    ratio = counts[sel] / (M_CONST * p_sorted[sel].astype(float) ** exponent)
    i = int(np.argmax(ratio))
    return float(ratio[i]), int(p_sorted[sel][i])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=float, default=Y0)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    data = odd_order_primes(int(args.limit))
    P, ell, pi_lim, lim = data["p"], data["ell"], data["pi_limit"], data["limit"]
    logp, logl = np.log(P.astype(float)), np.log(ell.astype(float))

    print("=" * 72)
    print(f"Primes p <= {lim:,} with odd order ell_2(p)")
    print("=" * 72)
    print(f"  pi({lim:,}) = {pi_lim:,};  odd order: {len(P):,}  ->  share {len(P) / pi_lim:.5f}"
          f"  (Hasse density 7/24 = {7 / 24:.5f})")
    mod8 = np.bincount(P % 8, minlength=8)
    print(f"  residues mod 8 of these primes: 1 -> {mod8[1]:,}, 7 -> {mod8[7]:,}, others -> "
          f"{len(P) - mod8[1] - mod8[7]}   (Lemma 2: only +-1 mod 8 possible)")

    in_Q0 = logl <= A1 * logp                         # ell <= p^0.4
    in_Q1 = (logl > A1 * logp) & (logl <= A2 * logp)  # p^0.4 < ell <= p^0.48
    Q0, Q1 = P[in_Q0], P[in_Q1]

    print("\n  Lemma 10")
    print(f"    Q_(0,0.4)({lim:.2e})    = {len(Q0):>6}   M x^0.8  = {M_CONST * lim ** 0.8:12.1f}")
    print(f"    Q_(0.4,0.48)({lim:.2e}) = {len(Q1):>6}   M x^0.96 = {M_CONST * lim ** 0.96:12.1f}")
    r0, at0 = worst_ratio(Q0, 2 * A1)
    r1, at1 = worst_ratio(Q1, 2 * A2, x_min=337)
    print(f"    max Q_(0,0.4)(x) / (M x^0.8)         = {r0:.4f} at x = {at0}   (must be < 1)")
    print(f"    max Q_(0.4,0.48)(x) / (M x^0.96), x>=337 = {r1:.4f} at x = {at1}   (must be < 1)")
    small = Q1[Q1 < 337]
    if len(small):
        print(f"    (Q_(0.4,0.48) below 337 contains {small.tolist()} - why the lemma needs x >= 337)")

    print("\n  Members of Q_(0,0.4) (p, ell_2(p)):")
    pairs = list(zip(Q0.tolist(), ell[in_Q0].tolist()))
    print("   ", ", ".join(f"({p}, {l})" for p, l in pairs[:20]), "..." if len(pairs) > 20 else "")

    log_prod = float(np.cumsum(np.log(Q0.astype(float)))[-1]) if len(Q0) else 0.0
    print("\n  Inequality (6)")
    print(f"    log prod_(p in Q_(0,0.4), p <= x) p = {log_prod:.1f}  vs  0.17333 x^0.8 = {0.17333 * lim ** 0.8:.1f}")
    print(f"    paper, at x = e^23: Q_(0,0.4)(e^23) = {PAPER['Q0a1_e23']}, log product > D = {PAPER['D']}"
          f"  (needs primes up to 9.7e9, out of reach here)")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        for ax, Q, e, name in ((axes[0], Q0, 2 * A1, r"$Q_{0,0.4}(x)$"),
                               (axes[1], Q1, 2 * A2, r"$Q_{0.4,0.48}(x)$")):
            if len(Q):
                ax.step(Q, np.arange(1, len(Q) + 1), where="post", lw=2, color="#3b6fb6", label=name)
            xs = np.logspace(1, np.log10(lim), 200)
            ax.plot(xs, M_CONST * xs ** e, color="#d1495b", ls="--", lw=1.5, label=rf"$M x^{{{e:g}}}$")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("x")
            ax.legend(frameon=False)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0].set_title("Lemma 10, first bound")
        axes[1].set_title("Lemma 10, second bound")
        fig.tight_layout()
        out = plot_dir() / "02_lemma10.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"\n  plot saved: {out}")


if __name__ == "__main__":
    main()
