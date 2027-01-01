#!/usr/bin/env python3
"""
quantum_ugc_mandelbrot.py
=========================

Quantum version of the UGC graph with Mandelbrot boundary.

Vertices: discrete log positions  x ∈ {0, ..., n-1}

    h_x       = g^x mod p                    (target for weight mapping)
    n         = x + 1                        (for Q/P computation)
    Q(x)      = Δ_c A(n)                     (algebraic shadow)
    P(x)      = Im tr M(A(n), A(n+1))        (transcendental winding)
    H_scalar  = −H_{x+1}                     (physical amplitude / vertex scalar)

Quantum state:
    |ψ⟩ = Σ_x c_x |x⟩
    c_x = sqrt(|H_scalar| / H_max) · exp(−(Q − π)² / (2σ²))
    P(x) = |c_x|² / Σ_y |c_y|²

Baby step  (algebraic, O(1))     :  x < n_keep   (direct lookup)
Giant step (transcendental, BSGS):  x ≥ n_keep   (BSGS search)
Mandelbrot boundary              :  locus x ≥ n_keep  (giant step region)

π-recovery: x = 3 (n = 4), where Q(4) ≈ π
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
#  Constants
# ============================================================
PI     = math.pi
E      = math.e
ALPHA  = 1.0 / (PI - E)
A_STEP = ALPHA / 0.3628


# ============================================================
#  Finite-step scaling + two-point trace
# ============================================================
def A_of_n(n):
    return 10.0 * ALPHA * math.sin(math.radians(n * n))


def finite_step_central(n):
    if n < 1:
        return 0.0
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))


def p_complex(v):
    if v <= 0:
        return 0j
    return complex(math.cos(math.log(v)),
                   math.sin(math.log(v))) / v


def M_trace(x, y):
    return p_complex(x) + p_complex(y)


def _anchor_shadow():
    """Stereographic π-shadow of g_4 = (A(4), A(5))."""
    px = p_complex(A_of_n(4))
    py = p_complex(A_of_n(5))
    v = np.array([px.real, px.imag, py.real, py.imag])
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0])
    v = v / n
    d = 1.0 - v[3]
    if abs(d) < 5e-3:
        d = 5e-3 if d >= 0 else -5e-3
    return np.array([v[0]/d, v[1]/d, v[2]/d])


ANCHOR_SHADOW = _anchor_shadow()


# ============================================================
#  Quantum UGC graph
# ============================================================
class QuantumUGCGraph:
    """
    Quantum UGC graph with Mandelbrot boundary.

    Vertices: discrete log positions x = 0, ..., n-1.
    Each vertex carries h_x = g^x mod p, Q(x+1), P(x+1), H_scalar = −H_{x+1}.
    """

    def __init__(self, p=89, g=2, precompute_fraction=0.9, sigma=0.1):
        self.p = int(p)
        self.g = int(g)
        self.precompute_fraction = float(precompute_fraction)
        self.sigma = float(sigma)

        # Multiplicative order of g mod p
        self.n = self._mult_order(g, p)
        self.n_keep = max(1, int(self.n * precompute_fraction))

        # Target h_x = g^x mod p
        self.powers = [1] * self.n
        for x in range(1, self.n):
            self.powers[x] = (self.powers[x-1] * g) % p

        # Harmonic numbers
        self.H = self._harmonic_numbers(self.n + 3)

        # Vertices
        self.vertices = [self._make_vertex(x) for x in range(self.n)]

        # Quantum state
        self._compute_state()

    def _mult_order(self, g, p):
        h = 1
        for k in range(1, p):
            h = (h * g) % p
            if h == 1:
                return k
        return p - 1

    def _harmonic_numbers(self, N):
        H = np.zeros(N + 1)
        if N >= 1:
            H[1] = 1.0
        for k in range(2, N + 1):
            H[k] = H[k-1] + 1.0/k
        return H

    def _make_vertex(self, x):
        n = x + 1
        Q = finite_step_central(n)
        P = M_trace(A_of_n(n), A_of_n(n+1)).imag if n >= 1 else 0.0
        H_scalar = -float(self.H[min(n, len(self.H)-1)])
        is_baby = x < self.n_keep
        return dict(x=x, h=self.powers[x], n=n, Q=Q, P=P,
                    H_scalar=H_scalar, is_baby=is_baby)

    def _compute_state(self):
        H_max = max(abs(v['H_scalar']) for v in self.vertices)
        amps = np.zeros(self.n)
        for x in range(self.n):
            v = self.vertices[x]
            w_pi = math.exp(-(v['Q'] - PI)**2 / (2 * self.sigma**2))
            w_H = math.sqrt(abs(v['H_scalar']) / H_max) if H_max > 0 else 0.0
            amps[x] = w_pi * w_H
        probs = amps**2
        s = probs.sum()
        if s < 1e-30:
            probs = np.ones(self.n) / self.n
        else:
            probs = probs / s
        self.amplitudes = amps
        self.probabilities = probs
        self.H_max = H_max

    def pi_recovery(self):
        return min(range(self.n),
                   key=lambda x: abs(self.vertices[x]['Q'] - PI))

    def probability_peak(self):
        return int(np.argmax(self.probabilities))

    def baby_giant_split(self):
        baby = [x for x in range(self.n) if self.vertices[x]['is_baby']]
        giant = [x for x in range(self.n) if not self.vertices[x]['is_baby']]
        return baby, giant

    def trace_plane(self):
        Qs = np.array([v['Q'] for v in self.vertices])
        Ps = np.array([v['P'] for v in self.vertices])
        return Qs, Ps


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Quantum UGC graph  ·  π-recovery  ·  Mandelbrot boundary")
    print("=" * 78)
    print(f"  α = 1/(π-e)     = {ALPHA:.6f}")
    print(f"  A_STEP          = {A_STEP:.6f}")
    print(f"  π               = {PI:.8f}")
    print(f"  Q(4) = Δ_c A(4) = {finite_step_central(4):.8f}")
    print(f"  |Q(4) − π|      = {abs(finite_step_central(4) - PI):.2e}")
    print(f"  anchor shadow   = ({ANCHOR_SHADOW[0]:+.4f}, "
          f"{ANCHOR_SHADOW[1]:+.4f}, {ANCHOR_SHADOW[2]:+.4f})")
    print()

    graph = QuantumUGCGraph(p=89, g=2, precompute_fraction=0.9, sigma=0.1)

    print(f"UGC graph: p = {graph.p}, g = {graph.g}")
    print(f"  n              = {graph.n}")
    print(f"  n_keep         = {graph.n_keep}  (baby/giant boundary)")
    print(f"  σ              = {graph.sigma}")
    print()

    x_star = graph.pi_recovery()
    v_star = graph.vertices[x_star]
    print(f"π-recovery vertex:")
    print(f"  x*             = {x_star}")
    print(f"  n* = x*+1      = {v_star['n']}")
    print(f"  Q(n*)          = {v_star['Q']:+.8f}")
    print(f"  |Q − π|        = {abs(v_star['Q'] - PI):.2e}")
    print(f"  P(n*)          = {v_star['P']:+.8f}")
    print(f"  H_scalar       = {v_star['H_scalar']:+.6f}")
    print(f"  is_baby        = {v_star['is_baby']}")
    print()

    x_peak = graph.probability_peak()
    print(f"Probability peak:")
    print(f"  x_peak         = {x_peak}")
    print(f"  P(x_peak)      = {graph.probabilities[x_peak]:.6f}")
    print()

    baby, giant = graph.baby_giant_split()
    print(f"Baby/giant split:")
    print(f"  baby           = {len(baby)}  (algebraic, O(1))")
    print(f"  giant          = {len(giant)}  (transcendental, BSGS)")
    print(f"  boundary at    = x = {graph.n_keep}")
    print()

    top_idx = np.argsort(graph.probabilities)[::-1][:10]
    print(f"Top-10 vertices by probability:")
    print(f"  {'x':>4s}  {'h=g^x':>8s}  {'P(x)':>10s}  "
          f"{'Q':>12s}  {'H_scalar':>10s}  {'mode':>6s}")
    print("  " + "-" * 60)
    for x in top_idx:
        v = graph.vertices[x]
        mode = 'baby' if v['is_baby'] else 'giant'
        print(f"  {x:>4d}  {v['h']:>8d}  {graph.probabilities[x]:>10.6f}  "
              f"{v['Q']:>+12.6f}  {v['H_scalar']:>+10.4f}  {mode:>6s}")
    print()

    visualize(graph, x_star, x_peak, baby, giant)
    print("Done.")


def visualize(graph, x_star, x_peak, baby, giant):
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    xs = np.arange(graph.n)
    Qs, Ps = graph.trace_plane()
    H_arr = np.array([abs(v['H_scalar']) for v in graph.vertices])

    # (a) Probability distribution
    ax = fig.add_subplot(gs[0, 0])
    colors = ['#16a085' if graph.vertices[x]['is_baby'] else '#e74c3c'
              for x in range(graph.n)]
    ax.bar(xs, graph.probabilities, color=colors, width=1.0, edgecolor='none')
    ax.axvline(x_star, color='#f1c40f', ls='--', lw=2,
               label=f'π-recovery x={x_star}')
    ax.axvline(graph.n_keep, color='#e74c3c', ls=':', lw=1.5,
               label=f'baby/giant boundary x={graph.n_keep}')
    ax.set_xlabel('x  (discrete log position)')
    ax.set_ylabel('P(x)')
    ax.set_title('(a) Quantum probability distribution\n'
                 'teal = baby (algebraic O(1))  red = giant (transcendental)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (b) Trace plane with node size ∝ |H_scalar|
    ax = fig.add_subplot(gs[0, 1])
    sizes = 20 + 150 * H_arr / graph.H_max
    sc = ax.scatter(Qs, Ps, c=graph.probabilities, s=sizes,
                    cmap='viridis', edgecolor='k', linewidth=0.3)
    ax.scatter([Qs[x_star]], [Ps[x_star]], s=400, marker='*',
               color='#f1c40f', edgecolor='k', linewidth=1.5, zorder=10,
               label=f'π-recovery (x={x_star})')
    ax.axvline(PI, color='#e74c3c', ls='--', lw=1, alpha=0.5,
               label='Q = π')
    ax.set_xlabel('Q = Δ_c A(n)  (algebraic shadow)')
    ax.set_ylabel('P = Im tr M  (transcendental)')
    ax.set_title('(b) Trace plane  ·  node size ∝ |H_scalar|')
    ax.legend(fontsize=8)
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='P(x)')
    ax.grid(alpha=0.3)

    # (c) Q(n) vs n
    ax = fig.add_subplot(gs[0, 2])
    ns = np.array([v['n'] for v in graph.vertices])
    ax.plot(ns, Qs, 'o-', color='#3498db', ms=3, lw=0.8, alpha=0.7)
    ax.axhline(PI, color='#e74c3c', ls='--', lw=1.5, label='π')
    ax.axhspan(PI - 3e-3, PI + 3e-3, color='#e74c3c', alpha=0.15)
    ax.scatter([4], [finite_step_central(4)], s=400, marker='*',
               color='#f1c40f', edgecolor='k', linewidth=1.5, zorder=10,
               label='π-recovery n=4')
    ax.set_xlabel('n = x + 1')
    ax.set_ylabel('Q(n) = Δ_c A(n)')
    ax.set_title('(c) Algebraic shadow Q(n) vs n')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (d) Mandelbrot with anchor
    ax = fig.add_subplot(gs[1, 0])
    xmin, xmax = -2.0, 1.0
    ymin, ymax = -1.5, 1.5
    N = 300
    xs_m = np.linspace(xmin, xmax, N)
    ys_m = np.linspace(ymin, ymax, N)
    X, Y = np.meshgrid(xs_m, ys_m)
    C = X + 1j * Y
    esc = np.zeros(C.shape, dtype=int)
    Z = np.zeros_like(C)
    for k in range(80):
        Z = Z * Z + C
        escaped = np.abs(Z) > 2
        esc[escaped & (esc == 0)] = k
    esc[esc == 0] = 80
    ax.imshow(np.log(esc + 1), origin='lower',
              extent=[xmin, xmax, ymin, ymax],
              cmap='twilight_shifted', aspect='auto')
    ax.axvline(0.5, color='#f1c40f', lw=2, label='Re(c) = 1/2')
    ax.scatter([0.5], [ANCHOR_SHADOW[1]], s=300, marker='*',
               color='#f1c40f', edgecolor='k', linewidth=1.5,
               zorder=10, label='anchor (π-shadow)')
    ax.set_xlabel('Re(c)')
    ax.set_ylabel('Im(c)')
    ax.set_title('(d) Mandelbrot  ·  critical line + anchor')
    ax.legend(fontsize=8)

    # (e) Baby/giant transition
    ax = fig.add_subplot(gs[1, 1])
    lo = max(0, graph.n_keep - 15)
    hi = min(graph.n, graph.n_keep + 15)
    colors_z = ['#16a085' if graph.vertices[x]['is_baby'] else '#e74c3c'
                for x in xs[lo:hi]]
    ax.bar(xs[lo:hi], graph.probabilities[lo:hi], color=colors_z,
           width=1.0, edgecolor='none')
    ax.axvline(graph.n_keep, color='k', ls=':', lw=1.5,
               label=f'boundary x={graph.n_keep}')
    ax.set_xlabel('x')
    ax.set_ylabel('P(x)')
    ax.set_title('(e) Baby/giant transition zone')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # (f) Summary
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    txt = [
        "Quantum UGC graph",
        "=" * 40,
        "",
        f"  p              = {graph.p}",
        f"  g              = {graph.g}",
        f"  n              = {graph.n}",
        f"  n_keep         = {graph.n_keep}",
        f"  σ              = {graph.sigma}",
        "",
        f"  π-recovery:",
        f"    x*           = {x_star}",
        f"    n* = x*+1    = {graph.vertices[x_star]['n']}",
        f"    Q(n*)        = {graph.vertices[x_star]['Q']:+.8f}",
        f"    |Q − π|      = "
        f"{abs(graph.vertices[x_star]['Q'] - PI):.2e}",
        f"    H_scalar     = {graph.vertices[x_star]['H_scalar']:+.4f}",
        "",
        f"  Peak probability:",
        f"    x_peak       = {x_peak}",
        f"    P(x_peak)    = {graph.probabilities[x_peak]:.6f}",
        "",
        f"  Baby/giant:",
        f"    baby         = {len(baby)}",
        f"    giant        = {len(giant)}",
        "",
        f"  Mandelbrot boundary at x ≥ {graph.n_keep}",
    ]
    ax.text(0.0, 1.0, "\n".join(txt), va='top',
            family='monospace', fontsize=9)

    plt.suptitle(
        f"Quantum UGC graph  ·  π-recovery x*={x_star}  ·  "
        f"Mandelbrot boundary x≥{graph.n_keep}  ·  α={ALPHA:.4f}",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('quantum_ugc_mandelbrot.png', dpi=120, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    demo()