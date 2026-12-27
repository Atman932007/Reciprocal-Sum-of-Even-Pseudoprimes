# Even Pseudoprimes: Reciprocal Sum Simulations

Python code that checks, by numerical computation, the paper

> X. Cheng, P. Kinlaw, D. Nguyen, *The Reciprocal Sum of Even Pseudoprimes*,
> Journal of Integer Sequences 29 (2026), Article 26.1.3.

An **even pseudoprime** is an even number N > 2 with 2^N ≡ 2 (mod N). The smallest is 161038.
The paper's main result (Theorem 1) is

```
0.000011  <  sum of 1/N over all even pseudoprimes  <  0.0059
```

The proof treats small N (up to 10^16) by direct computation. Larger N are split into five
groups A1–A5, and each group gets an upper bound. These scripts recompute every number the
proof uses and check its lemmas.

## Requirements

Python 3 with `numpy`, `scipy` and `matplotlib`.

## How to run

```bash
python run_all.py           # all scripts, about 2–3 minutes
python run_all.py --quick   # smaller limits, under a minute
```

Each script can also be run on its own, for example:

```bash
python 01_find_even_pseudoprimes.py --limit 1e9
python 03_A1_smooth_bound.py
```

The first run computes the order of 2 modulo every prime up to 6.5·10^7 and saves it in
`cache/`; later runs load it instantly. Plots are saved in `plots/`.

## Files

| File | What it does |
|---|---|
| `common.py` | Shared code: the paper's constants and formulas, a prime sieve, fast vectorised 2^e mod m, Miller–Rabin primality test, Pollard rho factoring, and ℓ₂(p) (the order of 2 mod p) for all primes up to 6.5·10^7. |
| `01_find_even_pseudoprimes.py` | Searches for even pseudoprimes up to a limit, factors each one, and checks Lemma 2, Corollary 4 and Lemma 5 on it. Prints the sum of 1/N and plots it. |
| `02_lemma10_order_counts.py` | Counts primes whose order of 2 is odd and small, and checks them against the bounds of Lemma 10 and inequality (6). Plots the counts against the bounds. |
| `03_A1_smooth_bound.py` | Recomputes the bound for group A1 (N whose prime factors are all small) using Rankin's method: with the paper's choice of s, with the best s for each k, and for k > 120. |
| `04_tail_bounds.py` | Computes A2 directly, evaluates the closed forms B3, B4, B5 (checked against numerical integration), the three tail sums, and the final total of Theorem 1. |
| `run_all.py` | Runs scripts 01 to 04 in order. |

## Results

| Check | This code | Paper |
|---|---|---|
| Even pseudoprimes up to 10^9 | 20 found; all satisfy Lemma 2, Corollary 4, Lemma 5 | — |
| Share of primes with odd order of 2 (up to 6.5·10^7) | 0.29171 | 7/24 = 0.29167 (Hasse's theorem) |
| Lemma 10: largest count / bound (must be < 1) | 0.13 and 0.34 | — |
| A1, k = 36 … 120 | 0.0040236 | 0.004024 |
| A1, k > 120 | see below | 0.002251 |
| A2 | 0.0000697 | < 0.000070 |
| Tail sum at Y0 | 0.000924 | 0.000925 |
| Tail sum at y_k | 0.000534 | 0.000535 |
| Tail sum at z_k | 0.001185 | 0.001185 |
| Final upper bound (using the paper's A1) | 0.005862 | < 0.0059 |

Every number agrees with the paper except the A1 bound for k > 120.

## The A1 bound for k > 120

The paper says 0.002251 comes from its Eq. (4). Evaluating Eq. (4) as printed gives:

- **0.0027348 for k = 121 alone**, already more than 0.002251;
- **0.0326 for the sum over all k > 120.**

So 0.002251 does not follow from Eq. (4) as written. The paper also cites Remark 9 (keep only
odd n, built from primes with odd order of 2, squarefree for primes below 3511), but it does not
show how Remark 9 enters Eq. (4).

`03_A1_smooth_bound.py` uses Remark 9 directly instead. It computes the restricted Euler
product exactly for primes up to 6.5·10^7, and bounds the larger primes using Dusart's bound on
the number of primes. This gives about **3·10^-9** for k > 120. Most of the drop happens because
only about 7/24 of primes have odd order of 2, and most small primes (3, 5, 11, 13, 17, 19, …)
are among those excluded.

**What this means:**

- The paper's claim (A1 for k > 120 is at most 0.002251) is true, since the actual bound is far smaller.
- The reason given for it (Eq. (4)) does not produce that number.
- Using our value for A1, the total upper bound becomes about **0.0047**, still below 0.0059.
  If the best s is also used for k ≤ 120, it drops to about **0.0029**.

## Limitations

- The paper checks Lemma 10 by computer up to e^23 ≈ 9.7·10^9. Plain Python stops here at 6.5·10^7.
- The NumPy search in script 01 works for N below about 3·10^9.
- The analytic bounds use floating-point arithmetic. A fully rigorous proof would also need
  interval arithmetic; the margins here are far larger than any rounding error.
