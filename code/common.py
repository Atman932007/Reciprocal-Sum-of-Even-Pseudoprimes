"""
common.py - shared tools for the even-pseudoprime simulations.

Paper: X. Cheng, P. Kinlaw, D. Nguyen,
       "The Reciprocal Sum of Even Pseudoprimes",
       Journal of Integer Sequences 29 (2026), Article 26.1.3.

Only the Python standard library, NumPy (and SciPy in the analytic scripts) are used.
"""
from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants from Sections 2-3 of the paper
# ---------------------------------------------------------------------------
LOG_X0 = 36                  # x0 = e^36, start of the "large range"
Y0 = 65_000_000              # Y0 = 6.5 * 10^7
A1, A2 = 0.4, 0.48           # the exponents a1, a2
M_CONST = 0.00754            # M in Lemma 10
WIEFERICH_MIN = 3511         # Lemma 5: a repeated prime factor must be >= 3511
EPS_NP = 2.3e-8              # epsilon in Lemma 8, Eq. (4)
DUSART_C = 1.2762            # constant in the Dusart upper bound (Lemma 6)

# Numbers the paper reports, so every script can print "ours vs paper".
PAPER = {
    "small_range_sum": 0.0000118853,  # Eq. (7): sum of 1/N over even psp N <= 1e16
    "A1_k36_120": 0.004024,           # A1, 36 <= k <= 120 (Eq. (3) + Remark 9)
    "A1_k121_up": 0.002251,           # A1, k > 120 (Eq. (4) + Remark 9)
    "A1_total": 0.003138,             # (0.004024 + 0.002251) / 2
    "A2": 0.000070,
    "Y0_terms": 0.000925,             # sum_{39<=k<=130} (c_k B3 + d_k B4 + 0.25 B5)(Y0)
    "yk_terms": 0.000535,             # sum_{k>=131}     (c_k B3 + d_k B4 + 0.25 B5)(y_k)
    "zk_terms": 0.001185,             # sum_{k>=36}      2 (B3 + B4 + B5)(z_k)
    "upper": 0.0059,                  # Theorem 1 upper bound
    "lower": 0.000011,                # Theorem 1 lower bound
    "Q0a1_e23": 638,                  # Q_{0,a1}(e^23), Lemma 10 proof
    "D": 12895,                       # log of product of p in Q_{0,a1}, p <= e^23, exceeds D
}

# First even pseudoprimes as listed in OEIS A006935 (used as a sanity check).
KNOWN_FIRST = [161038, 215326, 2568226, 3020626, 7866046, 9115426]


def y_k(k):
    """y_k = e^{1.56 sqrt(k)}"""
    return np.exp(1.56 * np.sqrt(k))


def z_k(k):
    """z_k = e^{k/2} / (2 sqrt 2)"""
    return np.exp(np.asarray(k, dtype=float) / 2) / (2 * math.sqrt(2))


def c_k(k):
    """c_k from Proposition 12 (used for A3)."""
    return 1 / 8 + (4 / 8**0.7) * np.exp(-0.3 * np.asarray(k, dtype=float))


def d_k(k):
    """d_k from Proposition 12 (used for A4)."""
    return 1 / 8 + (4 / 8**0.74) * np.exp(-0.26 * np.asarray(k, dtype=float))


# ---------------------------------------------------------------------------
# Folders for cached data and plots (override with env vars if you like)
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent


def cache_dir() -> Path:
    d = Path(os.environ.get("PSP_CACHE_DIR", HERE / "cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def plot_dir() -> Path:
    d = Path(os.environ.get("PSP_PLOT_DIR", HERE / "plots"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def compare(label: str, ours: float, paper: float | None = None, width: int = 46) -> None:
    """Print one 'ours vs paper' line."""
    val = f"{ours:.9f}" if abs(ours) >= 1e-6 or ours == 0 else f"{ours:.4e}"
    if paper is None:
        print(f"  {label:<{width}} {val:>12}")
    else:
        print(f"  {label:<{width}} {val:>12}   (paper: {paper})")


# ---------------------------------------------------------------------------
# Primality and factoring for single (big) integers
# ---------------------------------------------------------------------------
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)  # deterministic below 3.3e24


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3 * 10^24."""
    if n < 2:
        return False
    for p in _MR_BASES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for a in _MR_BASES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n: int) -> int:
    """Return a non-trivial factor of the odd composite n (Brent's variant of Pollard rho)."""
    if n % 2 == 0:
        return 2
    while True:
        y, c, m = random.randrange(1, n), random.randrange(1, n), 128
        g = r = q = 1
        x = ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = math.gcd(q, n)
                k += m
            r *= 2
        if g == n:  # overshoot: step one at a time
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
        if g != n:
            return g


def factorize(n: int) -> dict[int, int]:
    """Prime factorisation {p: exponent}, fast for n up to ~1e20."""
    factors: dict[int, int] = {}
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        while n % p == 0:
            factors[p] = factors.get(p, 0) + 1
            n //= p
    stack = [n] if n > 1 else []
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        if is_prime(m):
            factors[m] = factors.get(m, 0) + 1
            continue
        d = _pollard_brent(m)
        stack += [d, m // d]
    return dict(sorted(factors.items()))


def ord2(p: int) -> int:
    """ell_2(p): multiplicative order of 2 modulo an odd prime p."""
    ell = p - 1
    for q in factorize(p - 1):
        while ell % q == 0 and pow(2, ell // q, p) == 1:
            ell //= q
    return ell


# ---------------------------------------------------------------------------
# Vectorised tools (NumPy) for many numbers at once
# ---------------------------------------------------------------------------
INT64_SAFE_MODULUS = 3_037_000_499  # (m-1)^2 must fit in int64


def primes_up_to(n: int) -> np.ndarray:
    """All primes <= n (sieve of Eratosthenes on odd numbers only)."""
    n = int(n)
    if n < 2:
        return np.array([], dtype=np.int64)
    sieve = np.ones(n // 2 + 1, dtype=bool)  # index i  <->  number 2i+1
    sieve[0] = False                          # 1 is not prime
    for i in range(1, math.isqrt(n) // 2 + 1):
        if sieve[i]:
            p = 2 * i + 1
            sieve[p * p // 2 :: p] = False
    odd = 2 * np.nonzero(sieve)[0].astype(np.int64) + 1
    odd = odd[odd <= n]
    return np.concatenate(([2], odd)).astype(np.int64)


def pow2_mod(exponents, moduli) -> np.ndarray:
    """Element-wise 2^e mod m with square-and-multiply. Needs every m < 3.03e9."""
    e = np.array(exponents, dtype=np.int64, copy=True)
    m = np.asarray(moduli, dtype=np.int64)
    if m.size and int(m.max()) >= INT64_SAFE_MODULUS:
        raise ValueError("pow2_mod: modulus too large for int64 arithmetic")
    result = np.ones_like(m) % m
    base = np.full_like(m, 2) % m
    while e.any():
        odd_bit = (e & 1).astype(bool)
        result = np.where(odd_bit, result * base % m, result)
        base = base * base % m
        e >>= 1
    return result


def odd_part(a: np.ndarray) -> np.ndarray:
    """Remove all factors 2: a / 2^{v2(a)}  (a & -a is the lowest set bit)."""
    return a // (a & -a)


def _odd_spf_table(n: int) -> np.ndarray:
    """spf[i] = smallest prime factor of the odd number 2i+1 (0 when 2i+1 is prime or 1)."""
    spf = np.zeros(n // 2 + 1, dtype=np.int32)
    for q in primes_up_to(math.isqrt(n))[1:]:
        block = spf[q * q // 2 :: q]   # a view: odd multiples of q starting at q^2
        block[block == 0] = q
    return spf


def odd_order_primes(limit: int = Y0, verbose: bool = True) -> dict:
    """
    All odd primes p <= limit with ell_2(p) odd, together with ell_2(p).

    Trick: ell_2(p) is odd  <=>  2^{odd part of (p-1)} == 1 (mod p).
    For those p, ell_2(p) divides m = oddpart(p-1); we strip prime factors of m
    with a smallest-prime-factor table.

    Result is cached in cache/odd_order_primes_<limit>.npz
    Returns dict with keys: p, ell (arrays), pi_limit (= pi(limit)), limit.
    """
    limit = int(limit)
    path = cache_dir() / f"odd_order_primes_{limit}.npz"
    if path.exists():
        d = np.load(path)
        return {"p": d["p"], "ell": d["ell"], "pi_limit": int(d["pi_limit"]), "limit": limit}

    if verbose:
        print(f"[cache] computing ell_2(p) for primes <= {limit:,} (one time, then cached) ...")
    primes = primes_up_to(limit)
    odd_primes = primes[1:]
    m_odd = odd_part(odd_primes - 1)
    keep = pow2_mod(m_odd, odd_primes) == 1
    P, Modd = odd_primes[keep], m_odd[keep]

    spf = _odd_spf_table(int(Modd.max()))
    ell = np.empty_like(P)
    for i, (p, m) in enumerate(zip(P.tolist(), Modd.tolist())):
        l, rest = m, m
        while rest > 1:                       # loop over distinct prime factors q of m
            q = int(spf[rest // 2]) or rest
            while rest % q == 0:
                rest //= q
            while l % q == 0 and pow(2, l // q, p) == 1:
                l //= q
        ell[i] = l

    # spot-check against the slow, independent ord2()
    for i in random.sample(range(len(P)), min(200, len(P))):
        assert ell[i] == ord2(int(P[i])), (P[i], ell[i])

    np.savez(path, p=P, ell=ell, pi_limit=len(primes))
    if verbose:
        print(f"[cache] {len(P):,} of {len(primes):,} primes have odd ell_2(p); saved to {path}")
    return {"p": P, "ell": ell, "pi_limit": len(primes), "limit": limit}
