"""
01_find_even_pseudoprimes.py - find even pseudoprimes and test the lemmas on them.

An even pseudoprime is an even N > 2 with 2^N = 2 (mod N).

What this checks from the paper
  * Section 1   : the smallest one is 161038; the list starts 161038, 215326, 2568226, ...
  * Corollary 4 : every even pseudoprime is 2 or 14 (mod 16)
  * Lemma 2     : for every odd prime p | N
                    ell_2(p) is odd,  p = +-1 (mod 8),  p <= N/14,  N = p (mod p*ell_2(p))
  * Lemma 5     : if p^2 | N then p is a Wieferich prime (2^(p-1) = 1 mod p^2), so p >= 3511
  * Eq. (7)     : the reciprocal sum over N <= 1e16 is 0.0000118853...
  * Theorem 1   : lower bound 0.000011

Usage
  python 01_find_even_pseudoprimes.py                     # search N <= 1e8   (seconds)
  python 01_find_even_pseudoprimes.py --limit 1e9         # search N <= 1e9   (about a minute)
  python 01_find_even_pseudoprimes.py --check-filter 2e7  # test ALL even N <= 2e7, no mod-16 shortcut
  python 01_find_even_pseudoprimes.py --bfile b006935.txt # also use the OEIS list (N <= 2e15)

The OEIS list: download https://oeis.org/A006935/b006935.txt into this folder.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np

from common import (INT64_SAFE_MODULUS, KNOWN_FIRST, PAPER, WIEFERICH_MIN, compare,
                    factorize, ord2, plot_dir, pow2_mod)


# ---------------------------------------------------------------------------
# 1. Search
# ---------------------------------------------------------------------------
def search_even_psp(limit: int, use_mod16_filter: bool = True, chunk: int = 8_000_000) -> list[int]:
    """
    All even pseudoprimes N <= limit.
    With the filter we only test N = 2 or 14 (mod 16) (Corollary 4): 8x fewer candidates.
    """
    if limit >= INT64_SAFE_MODULUS:
        raise SystemExit("limit must be < 3.03e9 for the NumPy search; use --bfile for bigger N")
    chunk -= chunk % 16
    found: list[int] = []
    for lo in range(0, limit + 1, chunk):
        hi = min(lo + chunk, limit + 1)
        if use_mod16_filter:
            base = np.arange(lo, hi, 16, dtype=np.int64)
            cand = np.sort(np.concatenate((base + 2, base + 14)))
        else:
            cand = np.arange(lo, hi, 2, dtype=np.int64)
        cand = cand[(cand > 2) & (cand <= limit)]
        hits = cand[pow2_mod(cand, cand) == 2]
        found.extend(int(x) for x in hits)
    return found


# ---------------------------------------------------------------------------
# 2. Check the paper's structural lemmas on one N
# ---------------------------------------------------------------------------
def check_lemmas(N: int) -> dict:
    fac = factorize(N)
    res = {
        "N": N,
        "fac": fac,
        "is_psp": N > 2 and N % 2 == 0 and pow(2, N, N) == 2,
        "cor4_mod16": N % 16 in (2, 14),
        "lemma2_ell_odd": True,
        "lemma2_pm1_mod8": True,
        "lemma2_p_le_N_over_14": True,
        "lemma2_congruence": True,
        "lemma5_wieferich": True,
        "two_exactly_once": fac.get(2, 0) == 1,
    }
    for p, e in fac.items():
        if p == 2:
            continue
        ell = ord2(p)
        res["lemma2_ell_odd"] &= ell % 2 == 1
        res["lemma2_pm1_mod8"] &= p % 8 in (1, 7)
        res["lemma2_p_le_N_over_14"] &= 14 * p <= N
        res["lemma2_congruence"] &= (N - p) % (p * ell) == 0
        if e >= 2:  # repeated prime: must be Wieferich
            res["lemma5_wieferich"] &= pow(2, p - 1, p * p) == 1 and p >= WIEFERICH_MIN
    return res


CHECK_KEYS = ["is_psp", "two_exactly_once", "cor4_mod16", "lemma2_ell_odd", "lemma2_pm1_mod8",
              "lemma2_p_le_N_over_14", "lemma2_congruence", "lemma5_wieferich"]


def fac_str(fac: dict[int, int]) -> str:
    return " * ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in fac.items())


def summarize_checks(results: list[dict]) -> None:
    print("\n  Lemma checks (how many terms pass):")
    for key in CHECK_KEYS:
        ok = sum(r[key] for r in results)
        flag = "OK" if ok == len(results) else "FAILED"
        print(f"    {key:<24} {ok}/{len(results)}  {flag}")
    squares = [r for r in results if any(e > 1 for p, e in r["fac"].items() if p != 2)]
    print(f"    terms with a repeated odd prime factor (Lemma 5 cases): {len(squares)}")
    for r in squares[:10]:
        print(f"      {r['N']} = {fac_str(r['fac'])}")
    if results:
        worst = max(results, key=lambda r: max(p for p in r["fac"]) / r["N"])
        ratio = worst["N"] / max(worst["fac"])
        print(f"    smallest N / P(N) seen: {ratio:.2f}  (Lemma 2 says >= 14), at N = {worst['N']}")


# ---------------------------------------------------------------------------
# 3. OEIS b-file
# ---------------------------------------------------------------------------
def read_bfile(path: str) -> list[int]:
    terms = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            terms.append(int(line.split()[1]))
    return terms


def plot_cumulative(terms: list[int], title: str, fname: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    terms = sorted(terms)
    cum = np.cumsum([1 / n for n in terms])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.step(terms, cum, where="post", lw=2, color="#3b6fb6", label="partial sum of 1/N")
    ax.axhline(PAPER["small_range_sum"], color="#d1495b", ls="--", lw=1.5,
               label="Eq. (7): sum over N <= 1e16")
    ax.axhline(PAPER["lower"], color="#66a182", ls=":", lw=1.5, label="Theorem 1 lower bound")
    ax.set_xscale("log")
    ax.set_xlabel("N")
    ax.set_ylabel("sum of 1/N over even pseudoprimes <= N")
    ax.set_title(title)
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = plot_dir() / fname
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  plot saved: {out}")


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=float, default=1e8, help="search even N <= limit (default 1e8)")
    ap.add_argument("--check-filter", type=float, default=0,
                    help="also brute-force ALL even N <= this value to confirm Corollary 4 loses nothing")
    ap.add_argument("--bfile", type=str, default=None, help="path to OEIS b006935.txt")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    limit = int(args.limit)

    print("=" * 72)
    print(f"1) Search for even pseudoprimes N <= {limit:,} (only N = 2, 14 mod 16)")
    print("=" * 72)
    t = time.time()
    found = search_even_psp(limit)
    print(f"  found {len(found)} in {time.time() - t:.1f} s")
    results = [check_lemmas(N) for N in found]
    print(f"\n  {'N':>12}  {'N mod 16':>8}  factorisation")
    for r in results:
        print(f"  {r['N']:>12}  {r['N'] % 16:>8}  {fac_str(r['fac'])}")
    summarize_checks(results)

    known = [n for n in KNOWN_FIRST if n <= limit]
    print(f"\n  matches first OEIS terms {known}: {found[:len(known)] == known}")

    s = math.fsum(1 / n for n in found)
    print("\n  Reciprocal sums")
    compare(f"sum of 1/N, N <= {limit:.0e}", s)
    compare("share of Eq. (7) value", s / PAPER["small_range_sum"])

    if args.check_filter:
        lim2 = int(args.check_filter)
        print("\n" + "=" * 72)
        print(f"2) Brute force over ALL even N <= {lim2:,} (no mod-16 shortcut)")
        print("=" * 72)
        t = time.time()
        brute = search_even_psp(lim2, use_mod16_filter=False)
        filt = [n for n in found if n <= lim2] if lim2 <= limit else search_even_psp(lim2)
        print(f"  brute force found {len(brute)} in {time.time() - t:.1f} s; filtered search: {len(filt)}")
        print(f"  identical lists (Corollary 4 loses nothing): {brute == filt}")

    terms_for_plot = found
    if args.bfile:
        print("\n" + "=" * 72)
        print(f"3) OEIS list {args.bfile}")
        print("=" * 72)
        terms = read_bfile(args.bfile)
        print(f"  {len(terms)} terms, largest {max(terms):.3e}")
        t = time.time()
        bres = [check_lemmas(N) for N in terms]
        print(f"  factored and checked all terms in {time.time() - t:.1f} s")
        summarize_checks(bres)
        sb = math.fsum(1 / n for n in terms)
        gap = 727 / 2e15  # 727 more terms in (2e15, 1e16] (Pomerance-Wagstaff), each 1/N < 1/2e15
        print("\n  Eq. (7)")
        compare("sum over the b-file terms", sb)
        compare("  + 727/(2e15) for the terms in (2e15, 1e16]", sb + gap)
        compare("paper's value for N <= 1e16", PAPER["small_range_sum"])
        # the paper prints 0.0000118853... (truncated), so allow 1e-10 of rounding
        inside = sb - 1e-10 <= PAPER["small_range_sum"] <= sb + gap
        print(f"  paper value agrees with [b-file sum, b-file sum + 727/2e15]: {inside}")
        print(f"  > Theorem 1 lower bound 0.000011: {sb > PAPER['lower']}")
        terms_for_plot = sorted(set(terms) | set(found))

    if not args.no_plot and terms_for_plot:
        plot_cumulative(terms_for_plot, "Reciprocal sum of even pseudoprimes", "01_reciprocal_sum.png")


if __name__ == "__main__":
    main()
