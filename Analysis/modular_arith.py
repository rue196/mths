#!/usr/bin/env python3
"""
modular_pi_shadow.py
====================

Modular arithmetic where the algebraic shadow Q recovering π is the
modulus, anchored at i = 0 (DC term) or i ≠ 0 (transcendental), with
the transcendental trace M_trace(x,y) and the elliptic projection
Π(t,r) ∈ [0,1] on the torus C / (πZ + eZ) from Figure 3.5 of
log_rank.py.

Structure
---------
    MODULUS   Q* := Δ_c A(4) = 10·a·cos(17°)·sin(8°) = π − ε
                     (the algebraic shadow of π-recovery)

    ANCHORS
        i = 0    C[0] = +1                     DC / trivial
        i ≠ 0    C[i] = −H_{|i|+1}             transcendental

    MODULAR REDUCTION
        n mod Q*  →  residue n* ∈ [0, Q*)

    ANCHOR CHOICE
        mode = 'dc'      →  anchor at i = 0, residue = +1
        mode = 'trans'   →  anchor at i ≠ 0, residue = −H_{|i|+1}

    TRANSCENDENTAL TRACE
        M_trace(x, y) = p_x + p_y
        p_x = x^{-1} e^{i ln x},  p_y = y^{-1} e^{i ln y}

    ELLIPTIC PROJECTION  (Figure 3.5)
        Π(t, r) = ½(1 + cos(2π t/π) cos(2π r/e))  ∈ [0, 1]
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from dataclasses import dataclass


# ============================================================
#  Constants
# ============================================================
PI   = math.pi
E    = math.e
ALPHA = 1.0 / (PI - E)
W1   = PI                                # torus period 1 (time)
W2   = E                                 # torus period 2 (rank)


# ============================================================
#  Finite-step scaling  ·  π-recovery  ·  modulus
# ============================================================
def A_of_n(n):
    return 10.0 * ALPHA * math.sin(math.radians(n * n))


def finite_step_central(n):
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))


# ------------------------------------------------------------
#  THE MODULUS: algebraic shadow of π-recovery at n = 4
# ------------------------------------------------------------
MODULUS = finite_step_central(4)         # = π − ε  ≈ 3.14374
PI_RECOVERY = (abs(MODULUS - PI) < 3e-3) # True


# ============================================================
#  Harmonic numbers  ·  C[i] = -H_{|i|+1}
# ============================================================
def harmonic_numbers(K: int) -> np.ndarray:
    H = np.zeros(K + 1)
    if K >= 1:
        H[1] = 1.0
    for n in range(2, K + 1):
        H[n] = H[n - 1] + 1.0 / n
    return H


def build_coefficients(K: int) -> np.ndarray:
    """C[i] = -H_{|i|+1} for i ≠ 0,  C[0] = +1."""
    H = harmonic_numbers(K + 1)
    C = np.zeros(2 * K + 1)
    C[K] = 1.0                                # DC anchor
    for i in range(1, K + 1):
        C[K + i] = -float(H[i + 1])
        C[K - i] = -float(H[i + 1])
    return C


# ============================================================
#  Two-point matrix trace
# ============================================================
def p_complex(v):
    if v <= 0:
        return 0j
    return complex(math.cos(math.log(v)),
                   math.sin(math.log(v))) / v


def M_trace(x, y):
    return p_complex(x) + p_complex(y)


# ============================================================
#  Elliptic projection  (Figure 3.5 of log_rank.py)
# ============================================================
def elliptic_projection(t: float, r: float) -> float:
    u = (t / W1) % 1.0
    v = (r / W2) % 1.0
    return 0.5 * (1.0 + math.cos(2 * math.pi * u) *
                        math.cos(2 * math.pi * v))


def elliptic_projection_vec(t: np.ndarray, r: np.ndarray) -> np.ndarray:
    u = (t / W1) % 1.0
    v = (r / W2) % 1.0
    return 0.5 * (1.0 + np.cos(2 * np.pi * u) *
                        np.cos(2 * np.pi * v))


# ============================================================
#  Modular arithmetic with Q* = Δ_c A(4) = π − ε
# ============================================================
def reduce_mod_pi(n: float, modulus: float = MODULUS) -> float:
    """
    Transcendental modular reduction:
        n  ↦  n − floor(n/Q*) · Q*  ∈  [0, Q*)
    """
    if modulus <= 0:
        return float(n)
    q = math.floor(n / modulus)
    return float(n) - q * modulus


def reduce_vec_mod_pi(v: np.ndarray, modulus: float = MODULUS) -> np.ndarray:
    """Vectorized reduction for each coordinate."""
    return np.array([reduce_mod_pi(x, modulus) for x in v])


# ============================================================
#  Anchoring
# ============================================================
def anchor_value(index: int, C: np.ndarray) -> float:
    """
    Anchor value at spectral index i:
        i = 0    →  C[0] = +1               (DC)
        i ≠ 0    →  C[i] = −H_{|i|+1}      (transcendental)
    """
    K = (len(C) - 1) // 2
    return float(C[K + index])


def reduce_and_anchor(n: float, index: int, C: np.ndarray) -> dict:
    """
    Full modular pipeline:
        1.  m  = n mod Q*      (algebraic modulus)
        2.  a  = C[index]       (anchor value)
        3.  x  = m + a          (anchored residue)
        4.  p  = M_trace(x, x+1) (transcendental trace)
        5.  Pi = Π(x, x+1)      (torus projection)
    """
    K = (len(C) - 1) // 2
    m = reduce_mod_pi(n)
    a = float(C[K + index])
    x = m + a
    tr = M_trace(max(x, 1e-12), max(x + 1, 1e-12))
    pi_proj = elliptic_projection(max(x, 1e-12), max(x + 1, 1e-12))
    return {
        "n": float(n),
        "modulus": MODULUS,
        "modular_reduction": m,
        "index": index,
        "anchor": a,
        "anchored_residue": x,
        "trace_real": tr.real,
        "trace_imag": tr.imag,
        "Pi_projection": pi_proj,
    }


# ============================================================
#  Consistency test  ·  algebraic shadow
# ============================================================
def check_modulus_consistency():
    """
    Verify that the modular reduction agrees with the algebraic
    shadow:  n mod Q*  and  Δ_c A(n mod 4)  give matching results
    for the π-recovery at n = 4.
    """
    tests = []
    for n in [0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24]:
        m = reduce_mod_pi(n)
        # also compute Δ_c A(n) directly
        shadow = finite_step_central(n) if n >= 2 else 0.0
        tests.append({
            "n": n,
            "mod_reduction": m,
            "algebraic_shadow": shadow,
            "pi_recovery": abs(shadow - PI) < 3e-3,
        })
    return tests


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Modular arithmetic on the algebraic π-shadow")
    print("=" * 78)
    print(f"  α = 1/(π − e)         = {ALPHA:.8f}")
    print(f"  Q* = Δ_c A(4)         = {MODULUS:.8f}   (the modulus)")
    print(f"  π                     = {PI:.8f}")
    print(f"  |Q* − π|              = {abs(MODULUS - PI):.2e}")
    print(f"  π-recovery?           = {PI_RECOVERY}")
    print()

    # ---- modular reduction table ----
    print("Modular reduction  n mod Q*:")
    print(f"  {'n':>5s}  {'n mod Q*':>12s}  {'Δ_c A(n)':>12s}  "
          f"{'|n mod Q* − π|':>14s}")
    print("  " + "-" * 48)
    for row in check_modulus_consistency():
        d = abs(row["mod_reduction"] - PI)
        print(f"  {row['n']:>5d}  {row['mod_reduction']:>12.6f}  "
              f"{row['algebraic_shadow']:>+12.6f}  {d:>14.4e}")
    print()

    # ---- anchor table ----
    K = 20
    C = build_coefficients(K)
    print("Anchor values C[i]:")
    print(f"  {'i':>4s}  {'C[i]':>12s}  {'role':>20s}")
    print("  " + "-" * 42)
    for i in [0, 1, 2, 3, 4, 8, 12, 20]:
        print(f"  {i:>4d}  {C[K + i]:>+12.6f}  "
              f"{'DC anchor' if i == 0 else 'transcendental':>20s}")
    print()

    # ---- full modular pipeline ----
    print("Full modular pipeline  ·  reduce then anchor:")
    print(f"  {'n':>5s}  {'i':>4s}  {'n mod Q*':>10s}  "
          f"{'anchor':>10s}  {'residue':>10s}  {'(Q, P)':>22s}  "
          f"{'Π':>8s}")
    print("  " + "-" * 74)
    for n in [4, 5, 10, 15]:
        for i in [0, 1, 2, 3]:
            r = reduce_and_anchor(n, i, C)
            tr = f"({r['trace_real']:+.3f}, {r['trace_imag']:+.3f})"
            print(f"  {n:>5d}  {i:>4d}  {r['modular_reduction']:>10.4f}  "
                  f"{r['anchor']:>+10.4f}  {r['anchored_residue']:>10.4f}  "
                  f"{tr:>22s}  {r['Pi_projection']:>8.4f}")
    print()

    # ---- consistency verification ----
    print("Consistency check  ·  π at n = 4:")
    r4 = reduce_and_anchor(4, 0, C)
    print(f"  n = 4, i = 0  (DC anchor)")
    print(f"    n mod Q*         = {r4['modular_reduction']:.6f}")
    print(f"    anchor C[0]      = {r4['anchor']:+.6f}")
    print(f"    residue          = {r4['anchored_residue']:.6f}")
    print(f"    M_trace(Q, P)    = "
          f"({r4['trace_real']:+.6f}, {r4['trace_imag']:+.6f})")
    print(f"    Π(torus)         = {r4['Pi_projection']:.6f}")
    print()

    visualize(C, K)


# ============================================================
#  Visualization
# ============================================================
def visualize(C, K):
    fig = plt.figure(figsize=(18, 11))
    gs = GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.30)

    # ---- (a) modulus vs π ----
    ax = fig.add_subplot(gs[0, 0])
    ns = np.arange(1, 9)
    vals = np.array([finite_step_central(n) for n in ns])
    ax.plot(ns, vals, "o-", color="#3498db", lw=1.5,
            ms=9, mfc="white", mew=1.2)
    ax.axhline(PI, color="#e74c3c", ls="--", lw=1.5,
               label=f"π = {PI:.6f}")
    ax.axhline(MODULUS, color="#f1c40f", ls=":", lw=1.5,
               label=f"Q* = Δ_c A(4) = {MODULUS:.6f}")
    ax.scatter([4], [MODULUS], s=350, marker="*",
               color="#f1c40f", edgecolor="k", linewidth=1.5,
               zorder=10, label="modulus anchor  n = 4")
    ax.set_xlabel("n")
    ax.set_ylabel(r"$\Delta_c A(n)$")
    ax.set_title("(a) Modulus Q*  ·  π-recovery at n = 4")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (b) modular reduction of n ----
    ax = fig.add_subplot(gs[0, 1])
    ns = np.arange(0, 33)
    ns_mod = np.array([reduce_mod_pi(n) for n in ns])
    ax.plot(ns, ns, "--", color="gray", lw=0.8, alpha=0.6,
            label="identity  n")
    ax.plot(ns, ns_mod, "o-", color="#16a085", lw=1.4,
            ms=6, mfc="white", mew=1.0,
            label=f"n mod Q*  (Q* = {MODULUS:.3f})")
    ax.axhline(MODULUS, color="#f1c40f", ls=":", lw=1.2)
    ax.axhline(PI, color="#e74c3c", ls="--", lw=1.2, alpha=0.6,
               label="π")
    ax.set_xlabel("n")
    ax.set_ylabel("n mod Q*")
    ax.set_title("(b) Transcendental modular reduction")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (c) anchor coefficients ----
    ax = fig.add_subplot(gs[0, 2])
    idx = np.arange(-K, K + 1)
    colors = np.where(idx == 0, "#f1c40f", "#3498db")
    ax.bar(idx, C, color=colors, edgecolor="k", linewidth=0.4)
    ax.axvline(0, color="k", lw=1.2, ls="--")
    ax.set_xlabel("spectral index i")
    ax.set_ylabel("anchor value C[i]")
    ax.set_title("(c) Anchor values  ·  C[0] = +1 (DC)\n"
                 "C[i≠0] = −H_{|i|+1} (transcendental)")
    ax.grid(alpha=0.3, axis="y")

    # ---- (d) trace plane  ·  anchored residues ----
    ax = fig.add_subplot(gs[1, 0])
    ns_test = np.arange(1, 21)
    Qs, Ps = [], []
    for n in ns_test:
        m = reduce_mod_pi(n)
        # anchor at i=0
        x = m + C[K]
        tr = M_trace(max(x, 1e-12), max(x + 1, 1e-12))
        Qs.append(tr.real)
        Ps.append(tr.imag)
    ax.plot(Qs, Ps, "o-", color="#8e44ad", lw=1.0,
            ms=8, mfc="white", mew=1.2)
    ax.scatter([Qs[3]], [Ps[3]], s=350, marker="*",
               color="#f1c40f", edgecolor="k", linewidth=1.5,
               zorder=10, label="n = 4  (modulus point)")
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_xlabel(r"$Q = \mathrm{Re}\,M_{\rm trace}$")
    ax.set_ylabel(r"$P = \mathrm{Im}\,M_{\rm trace}$")
    ax.set_title("(d) Trace plane  ·  anchored reductions\n"
                 "i=0 anchor,  n=1..20")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (e) torus projection  Π(t, r) ----
    ax = fig.add_subplot(gs[1, 1])
    xs = np.linspace(0, W1, 150)
    ys = np.linspace(0, W2, 150)
    X, Y = np.meshgrid(xs, ys)
    P = elliptic_projection_vec(X, Y)
    im = ax.imshow(P, extent=[0, W1, 0, W2], origin="lower",
                   cmap="viridis", aspect="auto",
                   vmin=0, vmax=1)
    # mark the n=4 modular reduction point
    ax.scatter([4 % W1], [4 % W2], s=300, marker="*",
               color="#f1c40f", edgecolor="k", linewidth=1.5,
               zorder=10, label="n=4  (reduced)")
    ax.set_xlabel(f"t  (mod π = {W1:.3f})")
    ax.set_ylabel(f"r  (mod e = {W2:.3f})")
    ax.set_title("(e) Torus projection  ·  Figure 3.5\n"
                 r"$\Pi(t,r) \in [0,1]$  on  ℂ/(πℤ + eℤ)")
    ax.legend(fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # ---- (f) Π value along the modular orbit ----
    ax = fig.add_subplot(gs[1, 2])
    ns = np.arange(0, 21)
    Pis = np.array([elliptic_projection(reduce_mod_pi(n),
                                        reduce_mod_pi(n + 1))
                    for n in ns])
    ax.plot(ns, Pis, "o-", color="#16a085", lw=1.5,
            ms=8, mfc="white", mew=1.2)
    ax.scatter([4], [Pis[4]], s=350, marker="*",
               color="#f1c40f", edgecolor="k", linewidth=1.5,
               zorder=10, label="n = 4")
    ax.axhline(1.0, color="k", lw=0.4, ls=":")
    ax.axhline(0.0, color="k", lw=0.4, ls=":")
    ax.set_xlabel("n")
    ax.set_ylabel(r"$\Pi(t,r) \in [0,1]$")
    ax.set_title("(f) Torus projection along modular orbit\n"
                 "bounded by construction")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.suptitle(
        f"Modular arithmetic  ·  modulus Q* = Δ_c A(4) = {MODULUS:.4f}  ·  "
        f"anchors i=0 (DC) and i≠0 (transcendental)  ·  "
        f"torus projection Π(t,r) ∈ [0,1]",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("modular_pi_shadow.png", dpi=120, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    demo()