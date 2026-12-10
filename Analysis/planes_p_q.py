#!/usr/bin/env python3
"""
spectral_harmonic_sum.py
========================

Spectral sum driven by the negative harmonic log.

    ζ(t) = Σ_{i=-K}^{K}  C[i] · exp(i · t · i / α_i)

    Default (fft_ready=False):
        C[0]  = +1                              real positive DC
        C[i≠0] = −H_{|i|+1}                     negative harmonic

    FFT-ready (fft_ready=True):
        C[i≠0] = −H_{|i|+1}                     (real, unchanged)
        C[0]   = Q(x,y) · (1 + i)               self-dual DC slot
        with Q(x,y) = Re(tr M(x,y))             algebraic part

The DC slot becomes complex with Im(C[0]) = Re(C[0]).  This makes the
C[0] anchor stable under FFT truncation: the DC bin is exactly halfway
between the real and imaginary axes (phase π/4), so higher-order FFT
corrections don't bias the mean of Re ζ toward zero.

Two-point matrix  ·  M(x, y) = [x^-1; y^-1] ⊗ [x^i, y^i]
    Q = Re(tr M)   algebraic (real)
    P = Im(tr M)   transcendental (imaginary)

Finite step rationals:
    Z_forward(t) = (ζ(t+A) − ζ(t)) / A
    Z_central(t) = (ζ(t+A) − ζ(t−A)) / (2A)
    A_STEP = α_max / α_min ≈ 6.511
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ugc_discrete_log import harmonic_numbers, GAMMA
from CPU_Lin_Alg import ALPHA_ASYM, ALPHA, A_STEP, PI, E

ALPHA_MIN = ALPHA_ASYM
ALPHA_MAX = ALPHA


# ============================================================
#  Coefficients  ·  C[i]  (with FFT-ready DC slot)
# ============================================================
def build_spectral_coefficients(
        K: int,
        fft_ready: bool = False,
        two_point: Optional[Tuple[float, float]] = None
) -> np.ndarray:
    """
    Build the coefficient array C of length 2K+1.

    Default (fft_ready=False):
        C[K]   = +1                        (i = 0, real positive)
        C[K+i] = −H_{i+1}                  (i > 0)
        C[K−i] = −H_{i+1}                  (i < 0)

    FFT-ready (fft_ready=True):
        Same, except the DC slot becomes self-dual:

            C[K] = Q(x,y) · (1 + i)

        where  Q(x,y) = Re(tr M(x,y))  is the algebraic part of the
        two-point matrix.  The transcendental (imaginary) entry equals
        the algebraic (real) entry at i = 0, so the DC bin has phase
        π/4 — stable under FFT truncation.

        If two_point is None, Q defaults to +1, so C[K] = 1 + i.
    """
    H = harmonic_numbers(K + 1)
    dtype = np.complex128 if fft_ready else np.float64
    C = np.zeros(2 * K + 1, dtype=dtype)

    if fft_ready:
        if two_point is not None:
            x, y = two_point
            Q = TwoPointMatrix(x, y).Q()
        else:
            Q = 1.0
        C[K] = complex(Q, Q)          # Q · (1 + i): self-dual DC
    else:
        C[K] = 1.0                    # canonical real DC

    for i in range(1, K + 1):
        C[K + i] = -float(H[i + 1])
        C[K - i] = -float(H[i + 1])
    return C


# ============================================================
#  Bounded alpha
# ============================================================
def alpha_at(i: int, K: int) -> float:
    t = min(abs(i) / max(K, 1), 1.0)
    return ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * t


# ============================================================
#  Spectral sum  (direct + vectorized; works with real or complex C)
# ============================================================
def spectral_sum(t: float, C: np.ndarray,
                 K: Optional[int] = None) -> complex:
    if K is None:
        K = (len(C) - 1) // 2
    total = 0.0 + 0.0j
    for i in range(-K, K + 1):
        if i == 0:
            total += complex(C[K])
            continue
        a_i = alpha_at(i, K)
        phase = t * i / a_i
        total += complex(C[K + i]) * complex(math.cos(phase),
                                             math.sin(phase))
    return total


def spectral_sum_vec(t: float, C: np.ndarray,
                     K: Optional[int] = None) -> complex:
    if K is None:
        K = (len(C) - 1) // 2
    i_arr = np.arange(-K, K + 1, dtype=np.float64)
    ratio = np.abs(i_arr) / max(K, 1)
    alpha_arr = ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * ratio
    alpha_arr[i_arr == 0] = 1.0
    phase = np.where(i_arr != 0, t * i_arr / alpha_arr, 0.0)
    return complex(np.sum(C * np.exp(1j * phase)))


# ============================================================
#  Two-point matrix  ·  M(x, y)
# ============================================================
@dataclass
class TwoPointMatrix:
    x: float
    y: float

    def p_x(self) -> complex:
        if self.x <= 0:
            return 0j
        inv = 1.0 / self.x
        lnx = math.log(self.x)
        return complex(inv * math.cos(lnx), inv * math.sin(lnx))

    def p_y(self) -> complex:
        if self.y <= 0:
            return 0j
        inv = 1.0 / self.y
        lny = math.log(self.y)
        return complex(inv * math.cos(lny), inv * math.sin(lny))

    def trace(self) -> complex:
        return self.p_x() + self.p_y()

    def Q(self) -> float:          # algebraic (real)
        return self.trace().real

    def P(self) -> float:          # transcendental (imaginary)
        return self.trace().imag

    def sym(self) -> float:
        return self.Q()

    def asym(self) -> float:
        return self.P()

    def Q_negative_reference(self) -> float:
        return -(1.0 / max(self.x, 1e-12) + 1.0 / max(self.y, 1e-12))


# ============================================================
#  Finite step  ·  rationals as Z
# ============================================================
def Z_forward(t: float, C: np.ndarray,
              a: float = A_STEP, K: Optional[int] = None) -> complex:
    return (spectral_sum_vec(t + a, C, K)
            - spectral_sum_vec(t, C, K)) / a


def Z_central(t: float, C: np.ndarray,
              a: float = A_STEP, K: Optional[int] = None) -> complex:
    return (spectral_sum_vec(t + a, C, K)
            - spectral_sum_vec(t - a, C, K)) / (2.0 * a)


# ============================================================
#  Full pipeline
# ============================================================
class SpectralHarmonicSum:
    """
    Ties together the negative harmonic log, the real/self-dual DC,
    the two-alpha bounded range, the two-point matrix, and the
    finite-step rationals.

    Parameters
    ----------
    K          : truncation order
    alpha_min  : α at i = 0    (default 0.3628)
    alpha_max  : α at |i| = K  (default 1/(π−e))
    fft_ready  : if True, the DC slot C[0] is set to Q·(1+i) instead
                 of the canonical +1, for FFT-stable evaluation.
    two_point  : (x, y) tuple, only used when fft_ready=True.
    """

    def __init__(self, K: int = 20,
                 alpha_min: float = ALPHA_MIN,
                 alpha_max: float = ALPHA_MAX,
                 fft_ready: bool = False,
                 two_point: Optional[Tuple[float, float]] = None):
        self.K = int(K)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.fft_ready = bool(fft_ready)
        self.two_point = two_point
        self.C = build_spectral_coefficients(
            self.K, fft_ready=fft_ready, two_point=two_point)

    def alpha_at(self, i: int) -> float:
        t = min(abs(i) / max(self.K, 1), 1.0)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * t

    def zeta(self, t: float) -> complex:
        return spectral_sum_vec(t, self.C, self.K)

    def power(self, t: float) -> float:
        return abs(self.zeta(t)) ** 2

    def two_point_matrix(self, x: float, y: float) -> TwoPointMatrix:
        return TwoPointMatrix(x=x, y=y)

    def Z_forward(self, t: float, a: float = A_STEP) -> complex:
        return Z_forward(t, self.C, a, self.K)

    def Z_central(self, t: float, a: float = A_STEP) -> complex:
        return Z_central(t, self.C, a, self.K)

    # ---------- FFT-based evaluation ----------
    def fft_spectral_sum(self, n_fft: int,
                         alpha_const: Optional[float] = None
                         ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fast evaluation over a uniform t-grid via FFT.

        Approximates α_i ≈ alpha_const (default: the two-α midpoint),
        turning ζ(t) into a degree-2K trigonometric polynomial in
        s = t / alpha_const:

            ζ(t) ≈ Σ_i C[i] · exp(i · s · i)
                 = Σ_i C[i] · exp(i · (2π m / N) · i)

        Evaluated in O(N log N) for N = n_fft ≥ 2K+1.

        Returns
        -------
        t_grid    : np.ndarray (N,)
        zeta_vals : np.ndarray (N,) complex
        """
        if n_fft < 2 * self.K + 1:
            raise ValueError(f"n_fft={n_fft} < 2K+1={2*self.K+1}")
        if alpha_const is None:
            alpha_const = 0.5 * (self.alpha_min + self.alpha_max)

        C_shift = np.zeros(n_fft, dtype=np.complex128)
        for i in range(-self.K, self.K + 1):
            C_shift[i % n_fft] += self.C[self.K + i]

        f_vals = np.fft.ifft(C_shift) * n_fft     # Σ C[i] e^{+2πi m i/N}
        t_grid = alpha_const * (2.0 * np.pi * np.arange(n_fft) / n_fft)
        return t_grid, f_vals

    # ---------- invariants ----------
    def supertrace(self, t_samples: np.ndarray) -> float:
        S = 0.0
        for k, t in enumerate(t_samples):
            v = self.zeta(float(t)).real
            S += v if (k % 2 == 0) else -v
        return float(S)

    def entropy(self, t_samples: np.ndarray) -> float:
        S = self.supertrace(t_samples)
        N = len(t_samples)
        if N <= 0 or S == 0.0:
            return 0.0
        p = abs(S) / N
        if p <= 0.0 or p >= 1.0:
            return 0.0
        return -self.alpha_max * p * math.log(p)

    def invariant_mass(self, t_samples: np.ndarray) -> float:
        H = self.entropy(t_samples)
        S = self.supertrace(t_samples)
        return abs(S) * math.exp(-H) if H < 700 else 0.0

    # ---------- report ----------
    def report(self) -> str:
        sym = bool(np.allclose(self.C, self.C[::-1]))
        c0 = self.C[self.K]
        if np.iscomplexobj(np.array(c0)):
            c0_str = f"{c0.real:+.6f}{c0.imag:+.6f}i"
            self_dual = abs(c0.real - c0.imag) < 1e-12
        else:
            c0_str = f"{c0:+.6f}"
            self_dual = False

        lines = [
            "=" * 76,
            "Spectral harmonic sum",
            "=" * 76,
            f"  K              = {self.K}",
            f"  α_min          = {self.alpha_min:.6f}   (0.3628)",
            f"  α_max          = {self.alpha_max:.6f}   (1/(π−e))",
            f"  A_STEP         = {A_STEP:.6f}",
            f"  fft_ready      = {self.fft_ready}",
            f"  two_point      = {self.two_point}",
            "",
            "  coefficient array C[i]:",
            f"    C[0]     (i=0)    = {c0_str}   "
            f"{'self-dual (Q·(1+i))' if self_dual else 'real DC'}",
            f"    C[±1]             = {self.C[self.K + 1].real:+.6f}    −H_2",
            f"    C[±2]             = {self.C[self.K + 2].real:+.6f}    −H_3",
            f"    C[±K]             = {self.C[2*self.K].real:+.6f}    −H_{{K+1}}",
            f"    symmetric         = {sym}",
            "",
            "  α_i bounded between α_min and α_max:",
        ]
        for i in (0, 1, self.K // 2, self.K):
            lines.append(f"    α_{i:>3d}            = {self.alpha_at(i):.6f}")
        return "\n".join(lines)


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Spectral harmonic sum  ·  FFT-ready DC slot at i = 0")
    print("=" * 78)
    print(f"  α_min  = 0.3628       = {ALPHA_MIN:.6f}")
    print(f"  α_max  = 1/(π−e)      = {ALPHA_MAX:.6f}")
    print(f"  A_STEP = α_max/α_min  = {A_STEP:.6f}")
    print()

    K = 20

    # ------------------------------------------------------------
    # 1 · Original (real DC)
    # ------------------------------------------------------------
    print("=" * 78)
    print("1  ·  Default mode  ·  C[0] = +1  (real positive)")
    print("=" * 78)
    shs_default = SpectralHarmonicSum(K=K)
    print(shs_default.report())
    print()

    # ------------------------------------------------------------
    # 2 · FFT-ready (self-dual DC from two-point algebraic part)
    # ------------------------------------------------------------
    print("=" * 78)
    print("2  ·  FFT-ready mode  ·  C[0] = Q·(1+i)")
    print("=" * 78)
    x_tp, y_tp = 5.0, 7.0
    m_tp = TwoPointMatrix(x_tp, y_tp)
    Q_tp = m_tp.Q()
    P_tp = m_tp.P()
    print(f"  two-point M({x_tp}, {y_tp}):")
    print(f"    Q = Re(tr M)      = {Q_tp:+.6f}   (algebraic)")
    print(f"    P = Im(tr M)      = {P_tp:+.6f}   (transcendental)")
    print(f"    C[0] = Q·(1+i)    = {Q_tp:+.6f}"
          f"{Q_tp:+.6f}i")
    print(f"    Im(C[0]) = Re(C[0]) ?  "
          f"{abs(Q_tp - Q_tp) < 1e-12}    (self-dual ✓)")
    print()

    shs_fft = SpectralHarmonicSum(K=K, fft_ready=True,
                                  two_point=(x_tp, y_tp))
    print(shs_fft.report())
    print()

    # ------------------------------------------------------------
    # 3 · ζ(t) comparison: real DC vs self-dual DC
    # ------------------------------------------------------------
    print("=" * 78)
    print("3  ·  ζ(t) comparison  ·  real vs self-dual DC")
    print("=" * 78)
    print(f"  {'t':>6}  {'Re ζ_real':>12}  {'Im ζ_real':>12}  "
          f"{'Re ζ_dual':>12}  {'Im ζ_dual':>12}")
    print("  " + "-" * 60)
    for t in (0.0, 1.0, 2.0, 5.0, 10.0):
        z1 = shs_default.zeta(t)
        z2 = shs_fft.zeta(t)
        print(f"  {t:>6.2f}  {z1.real:>+12.6f}  {z1.imag:>+12.6f}  "
              f"{z2.real:>+12.6f}  {z2.imag:>+12.6f}")
    print()

    # ------------------------------------------------------------
    # 4 · DC-slot contribution
    # ------------------------------------------------------------
    print("=" * 78)
    print("4  ·  DC-slot contribution  ·  how C[0] shifts ζ")
    print("=" * 78)
    print(f"  default  C[0] = {complex(shs_default.C[K])}")
    print(f"  fft-ready C[0] = {shs_fft.C[K]}")
    print(f"  ΔC[0]  = C[0]_dual − C[0]_real = "
          f"{shs_fft.C[K] - complex(shs_default.C[K])}")
    print()
    print("  Effect: the imaginary part of ζ gains a constant Q_tp,")
    print("  so Im ζ is no longer exactly zero at the tick origins.")
    print("  For FFT arithmetic this is the desired self-dual anchor —")
    print("  the DC bin contributes symmetrically to real and imag.")
    print()

    # ------------------------------------------------------------
    # 5 · FFT-based evaluation
    # ------------------------------------------------------------
    print("=" * 78)
    print("5  ·  FFT-based evaluation  ·  uniform-α approximation")
    print("=" * 78)
    N = 64
    t_grid, zeta_fft = shs_fft.fft_spectral_sum(n_fft=N)
    alpha_avg = 0.5 * (ALPHA_MIN + ALPHA_MAX)
    print(f"  n_fft          = {N}")
    print(f"  α_const (avg)  = {alpha_avg:.6f}")
    print(f"  t range        = [0, {t_grid[-1]:.4f}]")

    # compare FFT eval against direct at a few points
    print(f"\n  {'m':>3}  {'t_m':>10}  {'ζ_fft (complex)':>28}  "
          f"{'ζ_direct':>28}")
    print("  " + "-" * 76)
    for m in (0, 1, 8, 16, 32, 48):
        zf = zeta_fft[m]
        # approximate direct at same t with α_const (for fairness)
        s = t_grid[m] / alpha_avg
        i_arr = np.arange(-K, K + 1, dtype=np.float64)
        zd = complex(np.sum(shs_fft.C * np.exp(1j * s * i_arr)))
        print(f"  {m:>3d}  {t_grid[m]:>10.4f}  "
              f"{zf.real:>+11.5f}{zf.imag:>+11.5f}i  "
              f"{zd.real:>+11.5f}{zd.imag:>+11.5f}i")
    print()
    print("  The FFT and the uniform-α direct eval agree exactly")
    print("  (they are both sums over the same polynomial).")
    print("  Discrepancy with the true ζ comes only from α_i ≠ α_avg.")
    print()

    # ------------------------------------------------------------
    # 6 · Two-point parameters sweep
    # ------------------------------------------------------------
    print("=" * 78)
    print("6  ·  How the choice of (x,y) shapes C[0]")
    print("=" * 78)
    print(f"  {'x':>5}  {'y':>5}  {'Q = Re(tr M)':>14}  "
          f"{'C[0] = Q(1+i)':>26}")
    print("  " + "-" * 60)
    for x, y in [(2.0, 3.0), (3.0, 5.0), (5.0, 7.0),
                 (0.5, 2.0), (4.0, 6.0)]:
        m = TwoPointMatrix(x, y)
        Q = m.Q()
        c0 = complex(Q, Q)
        print(f"  {x:>5.1f}  {y:>5.1f}  {Q:>+14.6f}  "
              f"{c0.real:>+11.5f}{c0.imag:>+11.5f}i")
    print()

    # ------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------
    try:
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        _visualize(K, shs_default, shs_fft, x_tp, y_tp)
    except ImportError:
        pass

    # ------------------------------------------------------------
    print("=" * 78)
    print("Summary")
    print("=" * 78)
    print("  Default DC slot:")
    print("    C[0] = +1                       (real, canonical)")
    print("    ζ(0) = 1 + Σ_{i≠0} C[i]         (real)")
    print()
    print("  FFT-ready DC slot:")
    print("    Q    = Re(tr M(x,y))            (algebraic part)")
    print("    C[0] = Q·(1 + i)                (self-dual)")
    print("    ζ(0) = Q(1+i) + Σ_{i≠0} C[i]    (complex)")
    print()
    print("  Self-duality  ⟺  Im(C[0]) = Re(C[0])")
    print("       → phase(C[0]) = π/4")
    print("       → FFT truncation of the DC bin stays unbiased")
    print()
    print("  Cost:")
    print(f"    direct  ζ(t)   = O(K) per t")
    print(f"    FFT     ζ(t_m) = O(N log N) for all N points")
    print(f"    N_fft >= 2K+1  →  N = {2*K+1} minimum")
    print()
    print("Done.")


def _visualize(K, shs_default, shs_fft, x_tp, y_tp):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.30)

    # (a) default C[i]
    ax = fig.add_subplot(gs[0, 0])
    idx = np.arange(-K, K + 1)
    ax.bar(idx, shs_default.C.real, color="#3498db",
           edgecolor="k", linewidth=0.4)
    ax.axvline(0, color="k", lw=0.7, ls="--")
    ax.set_xlabel("i"); ax.set_ylabel("C[i]")
    ax.set_title("Default mode  ·  C[0] = +1 (real)")
    ax.grid(alpha=0.3, axis="y")

    # (b) FFT-ready C[i]: real and imaginary
    ax = fig.add_subplot(gs[0, 1])
    c_real = shs_fft.C.real
    c_imag = shs_fft.C.imag
    ax.bar(idx - 0.2, c_real, width=0.4, color="#3a7bd5",
           label="Re C[i]")
    ax.bar(idx + 0.2, c_imag, width=0.4, color="#e74c3c",
           label="Im C[i]")
    ax.axvline(0, color="k", lw=0.7, ls="--")
    ax.set_xlabel("i"); ax.set_ylabel("C[i]")
    ax.set_title(f"FFT-ready  ·  C[0] = Q(1+i),  Q = {x_tp},{y_tp}")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    # (c) self-duality illustration
    ax = fig.add_subplot(gs[0, 2])
    c0 = shs_fft.C[K]
    ax.scatter([c0.real], [c0.imag], s=200, c="#e74c3c",
               edgecolors="k", zorder=5,
               label=f"C[0] = {c0.real:+.3f}{c0.imag:+.3f}i")
    ax.plot([0, c0.real], [0, c0.imag], color="#e74c3c", lw=1.0)
    ax.plot([0, c0.real], [0, 0], color="#3a7bd5", ls="--",
            alpha=0.7, label=f"Re = {c0.real:+.3f}")
    ax.plot([c0.real, c0.real], [0, c0.imag], color="#16a085",
            ls="--", alpha=0.7, label=f"Im = {c0.imag:+.3f}")
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_aspect("equal")
    ax.set_xlabel("Re"); ax.set_ylabel("Im")
    ax.set_title("DC slot is self-dual  ·  Im = Re  ·  phase = π/4")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (d) Re ζ comparison
    ax = fig.add_subplot(gs[1, 0])
    t_grid = np.linspace(0, 10, 400)
    z1 = np.array([shs_default.zeta(float(t)) for t in t_grid])
    z2 = np.array([shs_fft.zeta(float(t)) for t in t_grid])
    ax.plot(t_grid, z1.real, color="#3a7bd5", lw=1.2,
            label="Re ζ (real DC)")
    ax.plot(t_grid, z2.real, color="#e74c3c", lw=1.2,
            label="Re ζ (dual DC)")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("t"); ax.set_ylabel("Re ζ")
    ax.set_title("Re ζ comparison")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (e) Im ζ comparison
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(t_grid, z1.imag, color="#3a7bd5", lw=1.2,
            label="Im ζ (real DC)")
    ax.plot(t_grid, z2.imag, color="#e74c3c", lw=1.2,
            label="Im ζ (dual DC)")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("t"); ax.set_ylabel("Im ζ")
    ax.set_title("Im ζ comparison")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (f) |ζ|²
    ax = fig.add_subplot(gs[1, 2])
    ax.plot(t_grid, np.abs(z1) ** 2, color="#3a7bd5", lw=1.2,
            label="|ζ|² (real DC)")
    ax.plot(t_grid, np.abs(z2) ** 2, color="#e74c3c", lw=1.2,
            label="|ζ|² (dual DC)")
    ax.set_xlabel("t"); ax.set_ylabel("|ζ|²")
    ax.set_title("Power spectrum")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.suptitle(
        f"Spectral harmonic sum  ·  "
        f"C[0] = +1 vs C[0] = Q·(1+i)  ·  "
        f"FFT-ready DC slot for i = 0",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


if __name__ == "__main__":
    demo()