#!/usr/bin/env python3
"""
mobius_clock_prime.py
=====================

Random large prime generator:
  · Möbius sieve          O(K log log K)     small-prime filter
  · Muon/tau clock        O(K)               RNG entropy source
  · piepy_512 constants   —                 512-bit precision floor
  · Miller-Rabin          O(log³ n)          primality confirmation

The Möbius sieve plays two roles:
  1. yields small primes for trial division
  2. yields μ(k) which feeds the muon/tau clock coefficients

The clock convolution  M[k] = S_μ[k]·S_τ[k]  and its speed
|dM/dk| form a deterministic but chaotic signal, hashed with
SHA-512 and mixed via the 512-bit α constant to give a
target_bits-bit candidate. Trial division by the sieve primes
pre-filters the window; Miller-Rabin confirms.
"""

from __future__ import annotations

import hashlib
import math
import struct
import time
from decimal import Decimal, localcontext
from typing import List, Optional, Tuple

import numpy as np

from OK_conv_tau_muon_512 import OKRealClock, ALPHA, A_STEP
from piepy_512 import alpha_512bit, pi_512bit, e_512bit, DEC_DIGITS


# ============================================================
#  Möbius + prime sieve   (Eratosthenes, O(K log log K))
# ============================================================
def mobius_prime_sieve(K: int) -> Tuple[np.ndarray, np.ndarray]:
    mu       = np.ones(K + 1, dtype=np.int8)
    is_prime = np.ones(K + 1, dtype=bool)
    is_prime[0] = is_prime[1] = False
    mu[0] = 0
    if K >= 1:
        mu[1] = 1
    for i in range(2, K + 1):
        if is_prime[i]:
            for j in range(i, K + 1, i):
                mu[j] *= -1
                if j != i:
                    is_prime[j] = False
            i2 = i * i
            if i2 <= K:
                for j in range(i2, K + 1, i2):
                    mu[j] = 0
    return mu, np.where(is_prime)[0]


# ============================================================
#  Miller-Rabin   (O(log³ n) per candidate)
# ============================================================
_MR_BASES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
             47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]


def miller_rabin(n: int, bases: Optional[List[int]] = None) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p: return True
        if n % p == 0: return False
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2; r += 1
    if bases is None:
        bases = _MR_BASES
    for a in bases:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


# ============================================================
#  Generator
# ============================================================
class MobiusClockPrimeGenerator:
    """
    Random large prime generator.

    Parameters
    ----------
    K            : sieve limit (prime / μ table size)
    target_bits  : bit length of output prime
    seed         : optional user salt (bytes)
    window       : segmented sieve window per candidate
    """

    def __init__(self,
                 K:           int  = 4000,
                 target_bits: int  = 512,
                 seed:        Optional[bytes] = None,
                 window:      int  = 5000):
        if target_bits < 16:
            raise ValueError("target_bits must be ≥ 16")
        self.K           = int(K)
        self.target_bits = int(target_bits)
        self.window      = int(window) | 1
        self.seed        = seed if seed is not None else b"mobius-clock-prime"

        # 1. Möbius sieve — O(K log log K)
        t0 = time.perf_counter()
        self.mu, self.small_primes = mobius_prime_sieve(self.K)
        self.t_sieve = time.perf_counter() - t0

        # 2. Muon/tau clock — O(K)
        t0 = time.perf_counter()
        self.clock = OKRealClock(K=self.K, J_C=1.0,
                                 smooth=True, use_fft=False)
        self.M     = self.clock.M
        self.speed = self.clock.conv_speed
        self.t_clock = time.perf_counter() - t0

        # 3. Entropy pool (bytes)
        self._entropy_pool = self._build_entropy_pool()

        # 4. 512-bit diffusion constant
        self._alpha_512 = alpha_512bit()

    # ---------- entropy ----------
    def _build_entropy_pool(self) -> bytes:
        return b"".join([
            self.M.astype(np.float64).tobytes(),
            self.speed.astype(np.float64).tobytes(),
            self.clock.K_sum.astype(np.float64).tobytes(),
            self.mu.astype(np.int8).tobytes(),
            struct.pack("<d", self.clock.clock_speed()),
            struct.pack("<d", self.clock.tick_rate()),
        ])

    # ---------- candidate ----------
    def _random_candidate(self, counter: int) -> int:
        """
        target_bits-bit odd candidate with MSB forced.
        Uses SHA-512 for the raw bits and 512-bit α for diffusion.
        """
        h = hashlib.sha512()
        h.update(self._entropy_pool)
        h.update(self.seed)
        h.update(counter.to_bytes(8, "big"))
        seed512 = h.digest()

        if self.target_bits <= 512:
            n = int.from_bytes(seed512, "big")
            if self.target_bits < 512:
                n >>= (512 - self.target_bits)
        else:
            n, bits, c = 0, 0, 0
            while bits < self.target_bits:
                hh = hashlib.sha512(seed512 + c.to_bytes(8, "big"))
                n = (n << 512) | int.from_bytes(hh.digest(), "big")
                bits += 512
                c += 1
            n >>= (bits - self.target_bits)

        # force MSB + odd
        n |= (1 << (self.target_bits - 1)) | 1

        # 512-bit α diffusion (full Decimal precision)
        with localcontext() as ctx:
            ctx.prec = DEC_DIGITS
            mixed = (Decimal(n) * self._alpha_512
                     + Decimal(1)) % (Decimal(2) ** self.target_bits)
            n = int(mixed)

        n |= (1 << (self.target_bits - 1)) | 1
        return n

    # ---------- window sieve ----------
    def _window_survivors(self, n0: int) -> List[int]:
        """
        Odd candidates n0 + 2·i (i ∈ [0, W/2)) that have no
        small-prime divisor.  O(W · log log K) via numpy marking.
        """
        half  = self.window // 2
        alive = np.ones(half, dtype=bool)

        for p in self.small_primes[1:]:        # skip 2 — n0 is odd
            p_int = int(p)
            inv2  = pow(2, p_int - 2, p_int)   # 2^{-1} mod p  (Fermat)
            start = (-n0 * inv2) % p_int
            alive[start::p_int] = False

        return [n0 + 2 * int(i) for i in np.where(alive)[0]]

    # ---------- clock-indexed select ----------
    def _clock_index(self, n_candidates: int, counter: int) -> int:
        h = hashlib.sha256()
        h.update(self._entropy_pool[:1024])
        h.update(b"::select::")
        h.update(counter.to_bytes(8, "big"))
        return int.from_bytes(h.digest(), "big") % max(n_candidates, 1)

    # ---------- public ----------
    def next_prime(self, max_attempts: int = 200
                   ) -> Tuple[int, dict]:
        t0 = time.perf_counter()
        n_mr_total = n_surv_total = n_windows = 0

        for attempt in range(max_attempts):
            n0 = self._random_candidate(counter=attempt)
            n_windows += 1

            survivors = self._window_survivors(n0)
            n_surv_total += len(survivors)
            if not survivors:
                continue

            idx0 = self._clock_index(len(survivors), counter=attempt)
            ordered = survivors[idx0:] + survivors[:idx0]

            for cand in ordered:
                n_mr_total += 1
                if miller_rabin(cand):
                    return cand, dict(
                        target_bits=self.target_bits,
                        attempts=attempt + 1,
                        n_windows=n_windows,
                        n_survivors_total=n_surv_total,
                        n_mr_total=n_mr_total,
                        t_sieve_ms=self.t_sieve * 1e3,
                        t_clock_ms=self.t_clock * 1e3,
                        t_total_ms=(time.perf_counter() - t0) * 1e3,
                    )

        raise RuntimeError(
            f"no prime found in {max_attempts} attempts "
            f"(target_bits={self.target_bits})")

    # ---------- report ----------
    def report(self) -> str:
        gate_dens = np.count_nonzero(self.mu[1:]) / self.K
        L = ["=" * 78,
             "Möbius clock prime generator",
             "=" * 78,
             f"  K (sieve)             = {self.K}",
             f"  target_bits           = {self.target_bits}",
             f"  window                = {self.window}",
             f"  small primes          = {len(self.small_primes)}",
             f"  μ-gate density        = {gate_dens:.4f}  "
             f"(6/π² = {6 / math.pi ** 2:.4f})",
             f"  clock speed (mean)    = {self.clock.clock_speed():.6f}",
             f"  tick rate             = {self.clock.tick_rate():.4f}",
             f"  entropy pool bytes    = {len(self._entropy_pool)}",
             f"  α_512 decimal digits  = {DEC_DIGITS}",
             "",
             "  Complexity:",
             "    Möbius sieve       O(K log log K)",
             "    clock build        O(K)",
             "    entropy hash       O(K)  (fixed-size digest)",
             "    trial divide       O(W · log log K)",
             "    Miller-Rabin       O(log³ n)  per candidate",
             "    ────────────────────────────────────────────",
             "    total (sieve)      O(K log log K)",
             "    total (per prime)  O(K log log K + W log log K + log³ n)",
             ]
        return "\n".join(L)


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Möbius clock prime generator")
    print("=" * 78)
    print(f"  α       = 1/(π − e)  = {ALPHA:.6f}")
    print(f"  A_STEP                = {A_STEP:.6f}")
    print(f"  6/π²                  = {6 / math.pi ** 2:.6f}")
    print()

    gen = MobiusClockPrimeGenerator(
        K=1000, target_bits=512,
        seed=b"mobius-clock-prime-demo",
        window=5000,
    )
    print(gen.report())
    print()

    # ---- 3 × 512-bit primes ----
    print("=" * 78)
    print("1  ·  generate 3 × 512-bit primes")
    print("=" * 78)
    for k in range(3):
        p, meta = gen.next_prime()
        print(f"  prime {k+1}:  {p.bit_length()} bits  "
              f"({meta['attempts']} window(s), "
              f"{meta['n_mr_total']} MR test(s))")
        print(f"           top: {hex(p)[:34]}…")
        print(f"           bot: …{hex(p)[-16:]}")
        print(f"           time: {meta['t_total_ms']:6.1f} ms  "
              f"(sieve {meta['t_sieve_ms']:.1f}, "
              f"clock {meta['t_clock_ms']:.1f})")
        print(f"           verified: {miller_rabin(p)}")
        print()

    # ---- smaller-target sanity ----
    print("=" * 78)
    print("2  ·  sanity check — smaller target_bits")
    print("=" * 78)
    print(f"  {'bits':>5}  {'prime':>24}  {'MR':>5}  {'time ms':>8}")
    print("  " + "-" * 46)
    for bits in (32, 64, 128, 256):
        g = MobiusClockPrimeGenerator(
            K=500, target_bits=bits,
            seed=b"mobius-small", window=2000,
        )
        p, m = g.next_prime()
        print(f"  {bits:>5}  {p:>24}  "
              f"{str(miller_rabin(p)):>5}  {m['t_total_ms']:>8.1f}")

    # ---- 512-bit constants ----
    print()
    print("=" * 78)
    print("3  ·  512-bit precision in use")
    print("=" * 78)
    with localcontext() as ctx:
        ctx.prec = 40
        print(f"  π₅₁₂ (40 digits)  = {pi_512bit()}")
        print(f"  e₅₁₂ (40 digits)  = {e_512bit()}")
        print(f"  α₅₁₂ (40 digits)  = {alpha_512bit()}")
    print(f"  α₅₁₂ full digits  = {DEC_DIGITS}")
    print()

    # ---- summary ----
    print("=" * 78)
    print("Summary")
    print("=" * 78)
    print("  Stage                       Module")
    print("  ─────────────────────────────────────────────────────")
    print("  Möbius sieve → μ, primes    mobius_prime_sieve     (this file)")
    print("  M[k], |dM/dk|               OKRealClock            (OK_conv_tau_muon_512)")
    print("  512-bit α, π, e             piepy_512              (piepy_512)")
    print("  Miller-Rabin                miller_rabin           (this file)")
    print()
    print("  Prime generation is  O(K log log K + W log log K + log³ n).")
    print("  The Möbius sieve is the candidate filter.")
    print("  The muon/tau clock is the entropy pool (deterministic but chaotic).")
    print("  piepy_512 provides the 512-bit precision floor for the")
    print("  α-diffusion mixing step that keeps exactness when K grows")
    print("  past the float64 boundary (≈ 2^26).")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()