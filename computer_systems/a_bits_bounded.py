#!/usr/bin/env python3
"""
bit_decimal_bounded.py
======================

Bit-decimal system bounded between two alphas:

    α_min = 0.3628               (asymmetric, lower)
    α_max = 1/(π − e) ≈ 2.362    (symmetric, upper)

Positions:
    i = −K, ..., 0, ..., K       (2K+1 bits)
    α_i = α_min + (α_max − α_min) · |i| / K

    α_0     = α_min  (asymmetric, lower)
    α_{±K}  = α_max  (symmetric, upper)

Bits:
    b_i ∈ {0, 1}
    b_i = 0  →  bounded by α_min  (asymmetric, lower)
    b_i = 1  →  bounded by α_max  (symmetric, upper)

Regimes:
    SYMMETRIC   (palindrome  b_i = b_{−i}):
        value = e_K = N_K / K!    ∈ ℚ
        N_K = Σ_{n=0}^{K} K!/n!   ∈ ℤ

    ASYMMETRIC  (non-palindrome):
        transcendental encoding, bounded in [α_min, α_max]
        τ_i = log(|i|+2) + sin(α_i)·(π − e)
"""

from __future__ import annotations
import math
from typing import Tuple, Optional

import numpy as np

# ---- constants ----
PI = math.pi
E = math.e
ALPHA_MIN = 0.3628
ALPHA_MAX = 1.0 / (PI - E)


class BitDecimalSystem:
    """
    Bit-decimal system bounded between α_min and α_max.
    """

    def __init__(self, K: int = 20,
                 alpha_min: float = ALPHA_MIN,
                 alpha_max: float = ALPHA_MAX):
        self.K = int(K)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self._e_K: Optional[Tuple[int, int]] = None

    # ============================================================
    #  Position weights
    # ============================================================
    def alpha(self, i: int) -> float:
        """α_i = α_min + (α_max − α_min)·|i|/K  (clipped)."""
        t = min(abs(i) / max(self.K, 1), 1.0)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * t

    # ============================================================
    #  Bit-value bounds
    # ============================================================
    def bit_bound(self, b: int) -> float:
        """0 → α_min (asymmetric, lower),  1 → α_max (symmetric, upper)."""
        return self.alpha_min if b == 0 else self.alpha_max

    # ============================================================
    #  Rational approximation to e
    # ============================================================
    def e_K(self) -> Tuple[int, int]:
        """Return (N_K, K!) with e_K = N_K / K!."""
        if self._e_K is None:
            K = self.K
            factK = math.factorial(K)
            N_K = sum(factK // math.factorial(n) for n in range(K + 1))
            self._e_K = (N_K, factK)
        return self._e_K

    def e_K_float(self) -> float:
        N, D = self.e_K()
        return N / D

    # ============================================================
    #  Symmetry
    # ============================================================
    def is_symmetric(self, bits) -> bool:
        """True iff bits is a palindrome (b_i = b_{−i})."""
        bits = tuple(bits)
        return bits == bits[::-1]

    # ============================================================
    #  Transcendental weight
    # ============================================================
    def tau(self, i: int) -> float:
        """
        τ_i = log(|i| + 2) + sin(α_i) · (π − e)

        log(|i|+2) is transcendental for integer |i|+2 ≥ 2
        (Lindemann–Weierstrass: log of algebraic ≠ 1 is transcendental).
        """
        return math.log(abs(i) + 2.0) + math.sin(self.alpha(i)) * (PI - E)

    # ============================================================
    #  Evaluation
    # ============================================================
    def value_bounded(self, bits) -> float:
        """
        Always return the transcendental-bounded value in [α_min, α_max],
        regardless of symmetry.

            v = Σ_i w_i · bit_bound(b_i) / Σ_i w_i
            w_i = α_i · |τ_i|
        """
        bits = tuple(int(b) for b in bits)
        num = den = 0.0
        for idx, b in enumerate(bits):
            i = idx - self.K
            w = self.alpha(i) * abs(self.tau(i))
            if w == 0.0:
                continue
            den += w
            num += w * self.bit_bound(b)
        if den == 0.0:
            return 0.5 * (self.alpha_min + self.alpha_max)
        return num / den

    def value(self, bits) -> Tuple[float, str]:
        """
        Evaluate bit-decimal.

            SYMMETRIC  (palindrome) →  rational e_K = N_K / K!
            ASYMMETRIC              →  transcendental bounded in [α_min, α_max]
        """
        bits = tuple(int(b) for b in bits)
        expected = 2 * self.K + 1
        if len(bits) != expected:
            raise ValueError(f"expected {expected} bits, got {len(bits)}")
        if any(b not in (0, 1) for b in bits):
            raise ValueError("bits must be 0 or 1")

        if self.is_symmetric(bits):
            return self.e_K_float(), "symmetric-e"
        return self.value_bounded(bits), "asymmetric-transcendental"

    # ============================================================
    #  Convenience patterns
    # ============================================================
    def all_zeros(self) -> Tuple[int, ...]:
        return tuple(0 for _ in range(2 * self.K + 1))

    def all_ones(self) -> Tuple[int, ...]:
        return tuple(1 for _ in range(2 * self.K + 1))

    def alternating(self) -> Tuple[int, ...]:
        return tuple(idx % 2 for idx in range(2 * self.K + 1))

    # ============================================================
    #  Report
    # ============================================================
    def report(self) -> str:
        N, D = self.e_K()
        lines = [
            "=" * 76,
            "Bit-decimal system bounded between α_min and α_max",
            "=" * 76,
            f"  K              = {self.K}",
            f"  bits           = {2 * self.K + 1}   (positions −K..K)",
            f"  α_min          = {self.alpha_min:.6f}   (asymmetric, lower)",
            f"  α_max          = {self.alpha_max:.6f}   (symmetric, upper)",
            "",
            f"  e_K = N_K/K!   = {N}/{D} = {N/D:.12f}",
            f"  e              = {math.e:.12f}",
            f"  |e_K − e|      = {abs(N/D - math.e):.3e}",
            "",
            "  position weights α_i (linear interpolation):",
            f"    α_0     = {self.alpha(0):.6f}",
            f"    α_{{K/2}} = {self.alpha(self.K // 2):.6f}",
            f"    α_K     = {self.alpha(self.K):.6f}",
            "",
            "  bit bounds:",
            f"    bit 0  →  α_min = {self.bit_bound(0):.6f}  (asymmetric)",
            f"    bit 1  →  α_max = {self.bit_bound(1):.6f}  (symmetric)",
            "",
            "  transcendental weight τ_i = log(|i|+2) + sin(α_i)·(π−e):",
            f"    τ_0     = {self.tau(0):+.6f}",
            f"    τ_{{K/2}} = {self.tau(self.K // 2):+.6f}",
            f"    τ_K     = {self.tau(self.K):+.6f}",
        ]
        return "\n".join(lines)


def demo():
    K = 20
    sys = BitDecimalSystem(K=K)
    print(sys.report())
    print()

    # ---- symmetric: e_K ----
    print("=" * 78)
    print("SYMMETRIC patterns (palindrome) → e_K = N_K / K!")
    print("=" * 78)
    for label, bits in [
        ("all 0", sys.all_zeros()),
        ("all 1", sys.all_ones()),
        ("alt  ", sys.alternating()),
    ]:
        v, kind = sys.value(bits)
        print(f"  {label}:  {v:.12f}   [{kind}]")
    print(f"  e_K = {sys.e_K_float():.12f},  e = {math.e:.12f}")
    print(f"  |e_K − e| = {abs(sys.e_K_float() - math.e):.3e}")
    print()

    # ---- bounded: all patterns ----
    print("=" * 78)
    print("BOUNDED values (value_bounded) — every pattern lies in [α_min, α_max]")
    print("=" * 78)
    print(f"  all-0  →  {sys.value_bounded(sys.all_zeros()):.6f}   (= α_min)")
    print(f"  all-1  →  {sys.value_bounded(sys.all_ones()):.6f}   (= α_max)")
    print()

    # random asymmetric patterns
    rng = np.random.default_rng(7)
    vals = []
    for _ in range(12):
        bits = tuple(int(b) for b in rng.integers(0, 2, size=2 * K + 1))
        if sys.is_symmetric(bits):
            continue
        v, kind = sys.value(bits)
        vals.append(v)
        print(f"  {v:.6f}   [{kind}]")

    if vals:
        print(f"\n  sample min = {min(vals):.6f},  max = {max(vals):.6f}")
        print(f"  α range    = [{ALPHA_MIN:.6f}, {ALPHA_MAX:.6f}]")
        assert all(ALPHA_MIN <= v <= ALPHA_MAX for v in vals), "out of range!"
    print()

    # ---- convergence of e_K ----
    print("=" * 78)
    print("Convergence of e_K = N_K / K! → e")
    print("=" * 78)
    print(f"  {'K':>3s}  {'e_K':>18s}  {'|e_K − e|':>14s}")
    print("  " + "-" * 40)
    for KK in [1, 2, 3, 5, 8, 12, 16, 20]:
        s = BitDecimalSystem(K=KK)
        N, D = s.e_K()
        eK = N / D
        print(f"  {KK:>3d}  {eK:>18.12f}  {abs(eK - math.e):>14.3e}")
    print()

    # ---- full e_K at K=20 ----
    N, D = sys.e_K()
    print("  For K = 20:")
    print(f"    N_K = {N}     (∈ ℤ)")
    print(f"    K!  = {D}")
    print(f"    e_K = N_K/K! = {N/D:.15f}")
    print(f"    e            = {math.e:.15f}")
    print(f"    diff         = {N/D - math.e:+.3e}")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()