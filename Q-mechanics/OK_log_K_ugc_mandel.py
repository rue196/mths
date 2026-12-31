#!/usr/bin/env python3
"""
quantum_ugc_bloch_oklogk.py
===========================

O(K log K) quantum UGC graph using the Bloch sphere representation
with L/R plane split from n_k_div_finitestep_convergence.py.

Structure
---------
Discrete log positions x ∈ {0, ..., n−1}
    h_x = g^x mod p

Möbius convolution (O(K log K)):
    F(n) = (μ * H)(n)

Per-vertex values:
    n = x + 1

    L-plane (complex):  v(+n) = −H_{n+1} + i·α·F(n)
    R-plane (real):     v(−n) = −H_{n+1}

    UGC edge:  Re(v(+n)) = v(−n)

Bloch sphere (per vertex):
    a_x = v(−n)                [algebraic, real negative]
    b_x = i·α·F(n)             [transcendental, pure imaginary]

    |ψ_x⟩ = (a_x|0⟩ + b_x|1⟩) / √(|a_x|² + |b_x|²)

    Bloch vector lies in the yz-plane (a real, b imaginary):
        x_b = 0
        y_b = −2·a_x·b_x / (a²+b²)
        z_b = (a² − b²) / (a²+b²)

    z_b > 0  →  algebraic dominates  (|0⟩ = P sector)
    z_b < 0  →  transcendental dominates  (|1⟩ = Q sector)

Quantum state:
    c_x = π_weight(x) × √(algebraic probability) × √(harmonic norm)
    P(x) = |c_x|² / Σ |c_y|²

π-recovery: x* = 3 (n = 4), Q(4) = Δ_c A(4) ≈ π

Baby/giant split:
    baby  (algebraic O(1))      : x < n_keep
    giant (transcendental BSGS) : x ≥ n_keep

Mandelbrot boundary: x ≥ n_keep
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ============================================================
#  Constants
# ============================================================
PI     = math.pi
E      = math.e
ALPHA  = 1.0 / (PI - E)
A_STEP = ALPHA / 0.3628
GAMMA  = 0.5772156649015329


# ============================================================
#  O(K log K) Möbius convolution  F = μ * H
# ============================================================
def mobius_sieve(K: int) -> np.ndarray:
    mu = np.zeros(K + 1, dtype=np.int8)
    if K >= 1:
        mu[1] = 1
    primes, comp = [], np.zeros(K + 1, dtype=bool)
    for i in range(2, K + 1):
        if not comp[i]:
            primes.append(i); mu[i] = -1
        for p in primes:
            if i * p > K: break
            comp[i * p] = True
            if i % p == 0: mu[i * p] = 0; break
            mu[i * p] = -mu[i]
    return mu


def harmonic_numbers(K: int) -> np.ndarray:
    H = np.zeros(K + 1)
    if K >= 1: H[1] = 1.0
    for n in range(2, K + 1):
        H[n] = H[n-1] + 1.0/n
    return H


def mu_convolution_H(K: int):
    """F = μ * H in O(K log K)."""
    mu = mobius_sieve(K)
    H = harmonic_numbers(K)
    F = np.zeros(K + 1)
    for d in range(1, K + 1):
        if mu[d] == 0: continue
        md = int(mu[d])
        for m in range(1, K // d + 1):
            F[d * m] += md * H[m]
    return F, mu, H


# ============================================================
#  Finite step  ·  π-recovery
# ============================================================
def A_of_n(n: float) -> float:
    return 10.0 * ALPHA * math.sin(math.radians(n * n))


def finite_step_central(n: int) -> float:
    if n < 2:
        return 0.0
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))


def p_complex(v: float) -> complex:
    if v <= 0: return 0j
    return complex(math.cos(math.log(v)),
                   math.sin(math.log(v))) / v


def M_trace(x: float, y: float) -> complex:
    return p_complex(x) + p_complex(y)


# ============================================================
#  Quantum UGC Bloch  ·  O(K log K)
# ============================================================
class QuantumUGCBlochOKlogK:
    """
    O(K log K) quantum UGC graph with Bloch sphere per vertex.

    Transcendental content comes from F = μ * H (O(K log K)).
    Bloch sphere lies in the yz-plane (a real, b imaginary).
    """

    def __init__(self, p: int = 89, g: int = 2,
                 precompute_fraction: float = 0.9, sigma: float = 0.1):
        self.p = int(p)
        self.g = int(g)
        self.precompute_fraction = float(precompute_fraction)
        self.sigma = float(sigma)

        # Multiplicative order → number of vertices
        self.n = self._mult_order(g, p)
        self.n_keep = max(1, int(self.n * precompute_fraction))

        # O(K log K) Möbius convolution
        self.F, self.mu, self.H = mu_convolution_H(self.n + 3)

        # Powers g^x mod p
        self.powers = [1] * self.n
        for x in range(1, self.n):
            self.powers[x] = (self.powers[x-1] * g) % p

        # Build vertices
        self.vertices = [self._make_vertex(x) for x in range(self.n)]

        # Quantum state
        self._compute_state()

    def _mult_order(self, g: int, p: int) -> int:
        h = 1
        for k in range(1, p):
            h = (h * g) % p
            if h == 1:
                return k
        return p - 1

    def _make_vertex(self, x: int) -> dict:
        n = x + 1
        H_n = float(self.H[n]) if n < len(self.H) else math.log(n) + GAMMA
        F_n = float(self.F[n]) if n < len(self.F) else 0.0

        # L/R plane split  ·  Bloch amplitudes
        #   v(+n) = −H + i·α·F    [L-plane, complex]
        #   v(−n) = −H            [R-plane, real]
        a = -H_n                      # R-plane value (algebraic)
        b = ALPHA * F_n               # transcendental coefficient (real)

        # Bloch vector: state |ψ⟩ = a|0⟩ + i·b|1⟩
        # a is real, b is imaginary → state in yz-plane
        n2 = a*a + b*b
        if n2 > 0:
            y_b = -2.0 * a * b / n2       # transverse (in yz-plane)
            z_b = (a*a - b*b) / n2        # vertical (algebraic vs trans)
        else:
            y_b, z_b = 0.0, 1.0

        # Algebraic probability P(0) = (1 + z_b)/2
        p_alg = (1.0 + z_b) / 2.0

        # π-recovery and transcendental winding
        Q = finite_step_central(n) if n >= 2 else 0.0
        P_trans = M_trace(A_of_n(n), A_of_n(n+1)).imag if n >= 1 else 0.0

        is_baby = x < self.n_keep

        return dict(
            x=x, n=n, h=self.powers[x],
            H_n=H_n, F_n=F_n, alpha_F=ALPHA * F_n,
            a=a, b=b,
            y_b=y_b, z_b=z_b, p_alg=p_alg,
            v_pos=complex(a, b),      # L-plane complex value
            v_neg=a,                  # R-plane real value
            Q=Q, P=P_trans,
            is_baby=is_baby,
        )

    def _compute_state(self) -> None:
        """Quantum amplitudes combining Bloch + π-recovery + harmonic norm."""
        H_max = max(abs(v['H_n']) for v in self.vertices)

        amps = np.zeros(self.n)
        for x in range(self.n):
            v = self.vertices[x]
            # π-recovery filter
            w_pi = math.exp(-(v['Q'] - PI)**2 / (2.0 * self.sigma**2))
            # Algebraic probability amplitude from Bloch z_b
            w_bloch = math.sqrt(max(v['p_alg'], 0.0))
            # Harmonic scaling
            w_H = math.sqrt(abs(v['H_n']) / H_max) if H_max > 0 else 0.0

            amps[x] = w_pi * w_bloch * w_H

        probs = amps**2
        s = probs.sum()
        if s > 1e-30:
            probs = probs / s
        else:
            probs = np.ones(self.n) / self.n

        self.amplitudes = amps
        self.probabilities = probs
        self.H_max = H_max

    # ---- query methods ----
    def pi_recovery(self) -> int:
        return min(range(self.n),
                   key=lambda x: abs(self.vertices[x]['Q'] - PI))

    def probability_peak(self) -> int:
        return int(np.argmax(self.probabilities))

    def baby_giant_split(self):
        baby = [x for x in range(self.n) if self.vertices[x]['is_baby']]
        giant = [x for x in range(self.n) if not self.vertices[x]['is_baby']]
        return baby, giant

    def trace_plane(self):
        Qs = np.array([v['Q'] for v in self.vertices])
        Ps = np.array([v['P'] for v in self.vertices])
        return Qs, Ps

    def bloch_curve(self):
        ys = np.array([v['y_b'] for v in self.vertices])
        zs = np.array([v['z_b'] for v in self.vertices])
        return ys, zs


# ============================================================
#  Bloch sphere wireframe helper
# ============================================================
def _bloch_wireframe(ax):
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, color='lightgray',
                      alpha=0.25, linewidth=0.5)

    ax.plot([-1.2, 1.2], [0, 0], [0, 0], 'k-', alpha=0.3, lw=0.8)
    ax.plot([0, 0], [-1.2, 1.2], [0, 0], 'k-', alpha=0.3, lw=0.8)
    ax.plot([0, 0], [0, 0], [-1.2, 1.2], 'k-', alpha=0.3, lw=0.8)

    # Poles: |0⟩ north = algebraic, |1⟩ south = transcendental
    ax.scatter([0], [0], [1], s=200, marker='^',
               color='#16a085', edgecolor='k',
               linewidth=1.2, zorder=10)
    ax.scatter([0], [0], [-1], s=200, marker='v',
               color='#e74c3c', edgecolor='k',
               linewidth=1.2, zorder=10)

    ax.text(0, 0, 1.35, '|0⟩ = alg', ha='center', fontsize=9,
            fontweight='bold', color='#16a085')
    ax.text(0, 0, -1.35, '|1⟩ = trans', ha='center', fontsize=9,
            fontweight='bold', color='#e74c3c')

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_zlim(-1.3, 1.3)


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Quantum UGC  ·  Bloch sphere  ·  O(K log K) via μ*H")
    print("=" * 78)
    print(f"  α = 1/(π−e)     = {ALPHA:.6f}")
    print(f"  A_STEP          = {A_STEP:.6f}")
    print(f"  π               = {PI:.8f}")
    print(f"  Q(4) = Δ_c A(4) = {finite_step_central(4):.8f}")
    print(f"  |Q(4) − π|      = {abs(finite_step_central(4) - PI):.2e}")
    print()

    graph = QuantumUGCBlochOKlogK(
        p=89, g=2, precompute_fraction=0.9, sigma=0.1)

    print(f"UGC graph:  p = {graph.p},  g = {graph.g}")
    print(f"  n              = {graph.n}")
    print(f"  n_keep         = {graph.n_keep}")
    print(f"  σ              = {graph.sigma}")
    print()

    x_star = graph.pi_recovery()
    v_star = graph.vertices[x_star]
    print(f"π-recovery vertex:")
    print(f"  x*             = {x_star}")
    print(f"  n* = x*+1      = {v_star['n']}")
    print(f"  Q(n*)          = {v_star['Q']:+.8f}")
    print(f"  |Q − π|        = {abs(v_star['Q'] - PI):.2e}")
    print(f"  a = v(−n)      = {v_star['a']:+.6f}   (R-plane)")
    print(f"  b = α·F(n)     = {v_star['b']:+.6f}   (transcendental)")
    print(f"  z_b            = {v_star['z_b']:+.6f}")
    print(f"  p_alg          = {v_star['p_alg']:.4f}")
    print(f"  is_baby        = {v_star['is_baby']}")
    print()

    x_peak = graph.probability_peak()
    print(f"Probability peak:")
    print(f"  x_peak         = {x_peak}")
    print(f"  P(x_peak)      = {graph.probabilities[x_peak]:.6f}")
    print()

    baby, giant = graph.baby_giant_split()
    print(f"Baby/giant split:")
    print(f"  baby           = {len(baby)}  (algebraic O(1))")
    print(f"  giant          = {len(giant)}  (BSGS)")
    print(f"  boundary       = x = {graph.n_keep}")
    print()

    # Correspondence table
    print("Per-vertex values  (L/R plane split  ·  Bloch):")
    print(f"  {'x':>3s}  {'n':>3s}  {'H_n':>7s}  {'F_n':>7s}  "
          f"{'a=v(−n)':>9s}  {'b=α·F':>9s}  {'z_b':>8s}  "
          f"{'P(x)':>10s}")
    print("  " + "-" * 64)
    for x in range(min(15, graph.n)):
        v = graph.vertices[x]
        print(f"  {x:>3d}  {v['n']:>3d}  {v['H_n']:>+7.4f}  "
              f"{v['F_n']:>+7.4f}  {v['a']:>+9.4f}  "
              f"{v['b']:>+9.4f}  {v['z_b']:>+8.4f}  "
              f"{graph.probabilities[x]:>10.6f}")
    print()

    visualize(graph, x_star, x_peak, baby, giant)
    print("Done.")


def visualize(graph, x_star, x_peak, baby, giant):
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    xs = np.arange(graph.n)
    Qs, Ps = graph.trace_plane()
    ys_b, zs_b = graph.bloch_curve()
    H_arr = np.array([abs(v['H_n']) for v in graph.vertices])
    F_arr = np.array([v['F_n'] for v in graph.vertices])
    ns = np.array([v['n'] for v in graph.vertices])

    # ---- (a) Bloch sphere (3D) with yz-plane curve ----
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    _bloch_wireframe(ax)
    sc = ax.scatter(np.zeros_like(xs), ys_b, zs_b,
                    c=xs, cmap='viridis', s=35,
                    edgecolor='k', linewidth=0.4)
    ax.plot(np.zeros_like(xs), ys_b, zs_b,
            color='#8e44ad', lw=0.6, alpha=0.4)
    ax.scatter([0], [ys_b[x_star]], [zs_b[x_star]],
               s=400, marker='*', color='#f1c40f',
               edgecolor='k', linewidth=1.5, zorder=10,
               label=f'π-recovery x={x_star}')
    ax.set_xlabel('x_b'); ax.set_ylabel('y_b'); ax.set_zlabel('z_b')
    ax.set_title('(a) Bloch sphere  ·  per-vertex trajectory\n'
                 '|0⟩ = algebraic  ·  |1⟩ = transcendental')
    ax.legend(fontsize=8, loc='upper left')
    ax.set_box_aspect((1, 1, 1))
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.10, label='x')

    # ---- (b) Probability distribution ----
    ax = fig.add_subplot(gs[0, 1])
    colors = ['#16a085' if graph.vertices[x]['is_baby'] else '#e74c3c'
              for x in range(graph.n)]
    ax.bar(xs, graph.probabilities, color=colors, width=1.0,
           edgecolor='none')
    ax.axvline(x_star, color='#f1c40f', ls='--', lw=2,
               label=f'π-recovery x={x_star}')
    ax.axvline(graph.n_keep, color='#e74c3c', ls=':', lw=1.5,
               label=f'baby/giant boundary x={graph.n_keep}')
    ax.set_xlabel('x  (discrete log position)')
    ax.set_ylabel('P(x)')
    ax.set_title('(b) Quantum probability\n'
                 'teal = baby (O(1))  ·  red = giant (BSGS)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (c) Trace plane ----
    ax = fig.add_subplot(gs[0, 2])
    sizes = 20 + 150 * H_arr / graph.H_max
    sc = ax.scatter(Qs, Ps, c=graph.probabilities, s=sizes,
                    cmap='viridis', edgecolor='k', linewidth=0.3)
    ax.scatter([Qs[x_star]], [Ps[x_star]], s=400, marker='*',
               color='#f1c40f', edgecolor='k', linewidth=1.5,
               zorder=10, label=f'π-recovery x={x_star}')
    ax.axvline(PI, color='#e74c3c', ls='--', lw=1, alpha=0.5,
               label='Q = π')
    ax.set_xlabel('Q = Δ_c A(n)  (algebraic shadow)')
    ax.set_ylabel('P = Im tr M  (transcendental winding)')
    ax.set_title('(c) Trace plane  ·  node size ∝ |H_n|')
    ax.legend(fontsize=8)
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='P(x)')
    ax.grid(alpha=0.3)

    # ---- (d) F(n) = μ*H source ----
    ax = fig.add_subplot(gs[1, 0])
    k_show = min(40, graph.n)
    ax.stem(ns[:k_show], F_arr[:k_show],
            linefmt='C0-', markerfmt='C0.', basefmt='k-')
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(4, color='#f1c40f', ls='--', lw=1.5, alpha=0.7,
               label='n=4 (π-recovery)')
    ax.set_xlabel('n = x + 1')
    ax.set_ylabel('F(n) = (μ*H)(n)')
    ax.set_title('(d) F = μ*H  ·  O(K log K) transcendental source')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (e) Q(n) vs n ----
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(ns[:k_show], Qs[:k_show], 'o-', color='#3498db',
            ms=3, lw=0.8, alpha=0.7)
    ax.axhline(PI, color='#e74c3c', ls='--', lw=1.5, label='π')
    ax.axhspan(PI - 3e-3, PI + 3e-3, color='#e74c3c', alpha=0.15)
    ax.scatter([4], [finite_step_central(4)], s=400, marker='*',
               color='#f1c40f', edgecolor='k', linewidth=1.5,
               zorder=10, label='π-recovery n=4')
    ax.set_xlabel('n = x + 1')
    ax.set_ylabel('Q(n) = Δ_c A(n)')
    ax.set_title('(e) Algebraic shadow Q(n)  ·  π-recovery')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (f) Baby/giant transition + Bloch z_b ----
    ax = fig.add_subplot(gs[1, 2])
    lo = max(0, graph.n_keep - 15)
    hi = min(graph.n, graph.n_keep + 15)
    colors_z = ['#16a085' if graph.vertices[x]['is_baby'] else '#e74c3c'
                for x in xs[lo:hi]]
    ax.bar(xs[lo:hi], graph.probabilities[lo:hi], color=colors_z,
           width=1.0, edgecolor='none', alpha=0.6)
    ax.axvline(graph.n_keep, color='k', ls=':', lw=1.5,
               label=f'boundary x={graph.n_keep}')
    ax2 = ax.twinx()
    ax2.plot(xs[lo:hi], zs_b[lo:hi], color='#8e44ad', lw=1.4,
             marker='o', ms=3, label='z_b (Bloch)')
    ax2.axhline(0, color='k', lw=0.4)
    ax2.set_ylabel('z_b = (a²−b²)/(a²+b²)', color='#8e44ad')
    ax.set_xlabel('x')
    ax.set_ylabel('P(x)')
    ax.set_title(f'(f) Baby/giant transition + Bloch z_b\n'
                 f'boundary x={graph.n_keep}')
    ax.legend(fontsize=8, loc='upper left')
    ax2.legend(fontsize=8, loc='upper right')
    ax.grid(alpha=0.3)

    plt.suptitle(
        f"Quantum UGC Bloch O(K log K)  ·  π-recovery x*={x_star}  ·  "
        f"Mandelbrot boundary x≥{graph.n_keep}  ·  α={ALPHA:.4f}",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('quantum_ugc_bloch_oklogk.png', dpi=120,
                bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    demo()