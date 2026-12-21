#!/usr/bin/env python3
"""
quantum_lattice_resolution.py
=============================

Quantum lattice problem resolution via the stereographic π-shadow.

    Anchor:   v = 0  (i = 0, DC term)      (Q, P) = (0, 0)
    Basis:    b_1, ..., b_d ∈ Z^d
    Lattice:  L = span_Z {b_k}
    Index:    n(v) = ||v||_1                (L1 norm in ambient Z^d)
    Trace:    (Q, P) = (Δ_c A(n),  Im tr M(A(n), A(n+1)))
    π-point:  v* with n(v*) = 4,  Q(v*) = π - ε

Resolution problem
------------------
    Given a quantum state |ψ⟩ = Σ c_v |v⟩  (amplitudes c_v),
    resolve to the lattice vector v* whose algebraic shadow Q
    is closest to π.

    The trace plane is where the measurement happens:
        · algebraic axis     Q = Δ_c A(n)  → π at n = 4
        · transcendental axis P = Im tr M
"""

from __future__ import annotations
import math
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
#  Constants
# ============================================================
PI      = math.pi
E       = math.e
ALPHA   = 1.0 / (PI - E)
A_STEP  = ALPHA / 0.3628


# ============================================================
#  Finite-step scaling
# ============================================================
def A_of_n(n):
    return 10.0 * ALPHA * math.sin(math.radians(n * n))


def finite_step_central(n):
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))


# ============================================================
#  Two-point matrix trace  (transcendental winding)
# ============================================================
def p_complex(v):
    if v <= 0:
        return 0j
    return complex(math.cos(math.log(v)),
                   math.sin(math.log(v))) / v


def M_trace(x, y):
    return p_complex(x) + p_complex(y)


# ============================================================
#  Quantum lattice
# ============================================================
class QuantumLattice:
    """
    Quantum lattice with:
        · anchor v = 0  (i = 0, DC term)
        · basis points  b_1, ..., b_d
        · trace plane   (Q, P) = (algebraic shadow, transcendental)
        · π-resolution  at n = 4
    """

    def __init__(self, basis, K: int = 500):
        self.B = np.array(basis, dtype=int)
        self.d = self.B.shape[0]
        self.K = K
        self.anchor = np.zeros(self.d, dtype=int)

    # --------------------------------------------------------
    def index_of(self, v):
        """Lattice index  n(v) = ||v||_1."""
        return int(np.sum(np.abs(v)))

    def algebraic_shadow(self, n):
        """Q(n) = Δ_c A(n)  for n ≥ 2,  else 0."""
        if n < 2:
            return 0.0
        return finite_step_central(n)

    def transcendental_shadow(self, n):
        """P(n) = Im tr M(A(n), A(n+1))."""
        if n < 1:
            return 0.0
        return M_trace(A_of_n(n), A_of_n(n + 1)).imag

    def trace_plane(self, v):
        n = self.index_of(v)
        return (self.algebraic_shadow(n),
                self.transcendental_shadow(n))

    # --------------------------------------------------------
    def enumerate_points(self, max_norm):
        """All lattice points with ||v||₁ ≤ max_norm (in ambient Z^d)."""
        pts = []
        R = max_norm
        for coords in product(range(-R, R + 1), repeat=self.d):
            v = np.array(coords)
            if self.index_of(v) <= R:
                pts.append(v)
        return pts

    def resolve(self, target=PI, max_norm=20):
        """
        Find v* minimizing |Q(v) - π|.

        The π-recovery resolution: v* is the lattice vector whose
        algebraic shadow equals π (up to ε ~ 2.2×10⁻³).
        """
        points = self.enumerate_points(max_norm)
        best = None
        best_dist = float("inf")
        for v in points:
            Q, P = self.trace_plane(v)
            dist = abs(Q - target)
            if dist < best_dist:
                best_dist = dist
                best = {
                    "v": v,
                    "Q": Q,
                    "P": P,
                    "n": self.index_of(v),
                    "distance": dist,
                }
        return best

    def basis_images(self):
        """Trace plane image of each basis vector."""
        imgs = []
        for k in range(self.d):
            b = self.B[k]
            imgs.append({
                "k": k,
                "basis": b,
                "n": self.index_of(b),
                "QP": self.trace_plane(b),
            })
        return imgs

    def quantum_state(self, target=PI, sigma=0.5, max_norm=20):
        """
        Build a quantum superposition |ψ⟩ = Σ c_v |v⟩.

        Amplitudes:  c_v ∝ exp(−||Q(v) − target||² / (2σ²))

        States whose algebraic shadow is close to π have large amplitude.
        """
        points = self.enumerate_points(max_norm)
        amps = []
        for v in points:
            Q, _ = self.trace_plane(v)
            amps.append(math.exp(-(Q - target) ** 2 / (2 * sigma ** 2)))
        total = sum(amps) + 1e-30
        amps = [a / total for a in amps]
        probs = [a * a for a in amps]
        return {"points": points, "amplitudes": amps, "probabilities": probs}


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Quantum lattice resolution  ·  i=0 anchor  ·  π-recovery")
    print("=" * 78)
    print(f"  α = 1/(π − e)         = {ALPHA:.8f}")
    print(f"  A_STEP = α/0.3628     = {A_STEP:.6f}")
    print(f"  π                     = {PI:.8f}")
    print(f"  Δ_c A(4)              = {finite_step_central(4):.8f}")
    print(f"  |Δ_c A(4) − π|        = "
          f"{abs(finite_step_central(4) - PI):.2e}")
    print()

    # ---- 4D lattice  ·  triangular basis ----
    basis = [
        [1, 0, 0, 0],   # b_1  → n = 1
        [1, 1, 0, 0],   # b_2  → n = 2
        [1, 1, 1, 0],   # b_3  → n = 3
        [1, 1, 1, 1],   # b_4  → n = 4   → π-recovery
    ]
    lattice = QuantumLattice(basis, K=500)

    print("4D quantum lattice  ·  triangular basis")
    print(f"  anchor (i=0)           = {lattice.anchor}")
    print(f"  anchor trace plane     = "
          f"(Q, P) = {lattice.trace_plane(lattice.anchor)}")
    print()

    # ---- basis points ----
    print("Basis points on the trace plane:")
    print(f"  {'k':>2s}  {'b_k':>16s}  {'n':>3s}  "
          f"{'Q (algebraic)':>14s}  {'P (transcendental)':>18s}")
    print("  " + "-" * 60)
    for img in lattice.basis_images():
        Q, P = img["QP"]
        print(f"  {img['k']:>2d}  {str(img['basis']):>16s}  "
              f"{img['n']:>3d}  {Q:>+14.6f}  {P:>+18.6f}")
    print()

    # ---- resolution ----
    print("Resolution  ·  find v* minimizing |Q(v) − π|:")
    res = lattice.resolve(target=PI, max_norm=20)
    print(f"  resolution vector      = {res['v']}")
    print(f"  index n                = {res['n']}")
    print(f"  Q (algebraic shadow)   = {res['Q']:+.8f}")
    print(f"  P (transcendental)     = {res['P']:+.8f}")
    print(f"  |Q − π|                = {res['distance']:.6f}")
    print(f"  π-recovery?            = {res['distance'] < 3e-3}")
    print()

    # ---- 1D lattice table ----
    lattice_1d = QuantumLattice([[1]], K=500)
    print("1D lattice  ·  trace plane table for n = 0..8:")
    print(f"  {'n':>3s}  {'Q (algebraic)':>14s}  "
          f"{'P (transcendental)':>18s}  {'|Q − π|':>10s}")
    print("  " + "-" * 52)
    for n in range(0, 9):
        Q, P = lattice_1d.trace_plane(np.array([n]))
        print(f"  {n:>3d}  {Q:>+14.6f}  {P:>+18.6f}  "
              f"{abs(Q - PI):>10.6f}")
    print()

    # ---- quantum state |ψ⟩ ----
    print("Quantum superposition |ψ⟩ encoding π:")
    state = lattice_1d.quantum_state(target=PI, sigma=0.5, max_norm=20)
    ranked = sorted(zip(state["points"], state["amplitudes"],
                        state["probabilities"]),
                    key=lambda t: -t[1])
    print(f"  {'v':>6s}  {'amplitude':>12s}  {'probability':>12s}")
    print("  " + "-" * 34)
    for p, a, pr in ranked[:8]:
        print(f"  {str(p):>6s}  {a:>12.6f}  {pr:>12.6f}")
    print()

    visualize(lattice, res, lattice_1d)


# ============================================================
#  Visualization
# ============================================================
def visualize(lattice, res, lattice_1d):
    fig = plt.figure(figsize=(18, 11))
    gs = GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.30)

    # ---- (a) Trace plane for the 1D lattice ----
    ax = fig.add_subplot(gs[0, 0])
    ns = np.arange(0, 21)
    Qs = np.array([lattice_1d.algebraic_shadow(n) for n in ns])
    Ps = np.array([lattice_1d.transcendental_shadow(n) for n in ns])
    ax.plot(Qs, Ps, "o-", color="#3498db", lw=1.0, ms=8,
            mfc="white", mew=1.2, label="lattice trace")
    ax.scatter([0], [0], s=250, marker="X", color="#e74c3c",
               edgecolor="k", linewidth=1.5, zorder=10,
               label="anchor i=0  (DC)")
    ax.scatter([Qs[4]], [Ps[4]], s=420, marker="*",
               color="#f1c40f", edgecolor="k", linewidth=1.5,
               zorder=15, label="n=4  (π-recovery)")
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(PI, color="#e74c3c", ls="--", lw=1.0, alpha=0.5,
               label=f"Q = π = {PI:.4f}")
    ax.set_xlabel(r"$Q = \Delta_c A(n)$  (algebraic shadow)")
    ax.set_ylabel(r"$P = \mathrm{Im}\,\mathrm{tr}\,M$  (transcendental)")
    ax.set_title("(a) Trace plane  ·  1D lattice\n"
                 "i=0 anchor  ·  π-point at n=4")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    # ---- (b) algebraic shadow vs n ----
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(ns, Qs, "o-", color="#16a085", lw=1.4, ms=7,
            mfc="white", mew=1.0)
    ax.axhline(PI, color="#e74c3c", ls="--", lw=1.2,
               label=f"π = {PI:.4f}")
    ax.axhspan(PI - 3e-3, PI + 3e-3, color="#e74c3c", alpha=0.18,
               label=r"$\pi \pm 3\times10^{-3}$")
    ax.scatter([4], [Qs[4]], s=350, marker="*",
               color="#f1c40f", edgecolor="k", linewidth=1.5,
               zorder=10, label="n=4  (π-recovery)")
    ax.axvline(4, color="#f1c40f", ls=":", lw=1.2)
    ax.set_xlabel("lattice index  n")
    ax.set_ylabel(r"$Q(n) = \Delta_c A(n)$")
    ax.set_title("(b) Algebraic shadow  ·  π-recovery at n = 4")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (c) 4D basis points on the trace plane ----
    ax = fig.add_subplot(gs[0, 2])
    ax.scatter([0], [0], s=250, marker="X", color="#e74c3c",
               edgecolor="k", linewidth=1.5, zorder=10,
               label="anchor i=0")
    for img in lattice.basis_images():
        Q, P = img["QP"]
        ax.scatter([Q], [P], s=200, marker="o",
                   color="#3498db", edgecolor="k",
                   linewidth=1.0, zorder=8)
        ax.annotate(f"b$_{img['k']+1}$ (n={img['n']})",
                    (Q, P), xytext=(Q + 0.25, P + 0.35),
                    fontsize=9, color="#2c3e50")
    ax.scatter([res["Q"]], [res["P"]],
               s=450, marker="*", color="#f1c40f",
               edgecolor="k", linewidth=1.5, zorder=15,
               label=f"resolution v*  (n={res['n']})")
    ax.axvline(PI, color="#e74c3c", ls="--", lw=1.0, alpha=0.5,
               label="Q = π")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel(r"$Q$  (algebraic shadow)")
    ax.set_ylabel(r"$P$  (transcendental)")
    ax.set_title("(c) 4D lattice  ·  basis + resolution\n"
                 "anchor · basis · π-point")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    # ---- (d) 3D lattice slice ----
    ax = fig.add_subplot(gs[1, 0], projection="3d")
    pts = lattice.enumerate_points(6)
    pts = [p for p in pts if p[3] == 0]
    if pts:
        arr = np.array(pts)
        ax.scatter(arr[:, 0], arr[:, 1], arr[:, 2],
                   s=22, color="#3498db", alpha=0.55,
                   edgecolor="k", linewidth=0.3)
    ax.scatter([0], [0], [0], s=250, marker="X",
               color="#e74c3c", edgecolor="k", linewidth=1.5,
               zorder=10, label="anchor i=0")
    for k in range(3):
        b = lattice.B[k]
        ax.quiver(0, 0, 0, b[0], b[1], b[2],
                  color="#16a085", arrow_length_ratio=0.15,
                  linewidth=2.0)
        ax.text(b[0] * 1.25, b[1] * 1.25, b[2] * 1.25,
                f"b$_{k+1}$", color="#16a085", fontsize=10,
                fontweight="bold")
    rv = res["v"]
    ax.scatter([rv[0]], [rv[1]], [rv[2]], s=400, marker="*",
               color="#f1c40f", edgecolor="k",
               linewidth=1.5, zorder=15,
               label="resolution v*")
    ax.set_xlabel("x₁"); ax.set_ylabel("x₂"); ax.set_zlabel("x₃")
    ax.set_title("(d) 4D lattice slice (x₄ = 0)\n"
                 "anchor + basis + resolution")
    ax.legend(fontsize=8, loc="best")
    ax.set_box_aspect((1, 1, 1))

    # ---- (e) quantum state |ψ⟩ amplitudes ----
    ax = fig.add_subplot(gs[1, 1])
    state = lattice_1d.quantum_state(target=PI, sigma=0.5,
                                     max_norm=20)
    ns_s, a_s = [], []
    for p, a in zip(state["points"], state["amplitudes"]):
        n = int(p[0])
        if 0 <= n <= 20:
            ns_s.append(n); a_s.append(a)
    order = np.argsort(ns_s)
    ns_s = np.array(ns_s)[order]
    a_s  = np.array(a_s)[order]
    ax.bar(ns_s, a_s, color="#8e44ad", edgecolor="k", width=0.7)
    ax.axvline(4, color="#f1c40f", ls="--", lw=1.5,
               label="n=4  (π-point)")
    ax.set_xlabel("lattice index  n")
    ax.set_ylabel("amplitude  |c$_n$|")
    ax.set_title("(e) Quantum superposition |ψ⟩\n"
                 "amplitudes peak at n=4")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    # ---- (f) μ/τ channels  ·  the anchor's channel structure ----
    ax = fig.add_subplot(gs[1, 2])
    from OK_muon_tau_Qubit import MuonTauQubit
    qb = MuonTauQubit(K=200, J_C=1.0, c_0=-2.0)
    ks = np.arange(min(20, qb.K + 1))
    ax.plot(ks, qb.S_mu[ks], color="#3498db", lw=1.4,
            label=r"$S_\mu$ (algebraic, μ)")
    ax.plot(ks, qb.S_tau[ks], color="#e74c3c", lw=1.4,
            label=r"$S_\tau$ (transcendental, τ)")
    ax.plot(ks, qb.K_sum[ks], color="#16a085", lw=1.4,
            label=r"$K_{sum}$  (tick at 0)")
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(4, color="#f1c40f", ls=":", lw=1.5,
               label="n=4")
    ax.set_xlabel("k")
    ax.set_ylabel("channel value")
    ax.set_title("(f) μ/τ channels  ·  K_sum ticks\n"
                 "anchor at k=0  ·  π at k=4")
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)

    plt.suptitle(
        f"Quantum lattice resolution  ·  i=0 anchor  ·  "
        f"π-recovery via trace plane  ·  α = {ALPHA:.4f}",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("quantum_lattice_resolution.png", dpi=120,
                bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    demo()