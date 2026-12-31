#!/usr/bin/env python3
"""
quantum_bloch_spectral.py
=========================

Quantum amplitude via 1D α_i interpolation on the Bloch sphere.

Replaces the 4D quaternion algebra M(x,y) = [x⁻¹;y⁻¹]⊗[xⁱ,yⁱ]
with the 1D linear interpolation

    α_i = α_min + (α_max − α_min) · |i| / K

Bloch sphere (2-state system):

    |0⟩ = P sector  =  i = 0,  algebraic DC anchor  (+1)
    |1⟩ = Q sector  =  i ≠ 0, negative harmonic log (−H_{|i|+1})

State at spectral parameter t:

    |ψ(t)⟩ = ( P_part·|0⟩ + Q_part(t)·|1⟩ ) / √(|P_part|² + |Q_part(t)|²)

    P_part     = +1                                    (constant, real)
    Q_part(t)  = Σ_{i≠0} C[i] · exp(i·t·i / α_i)      (complex)

Bloch vector (with a = P_part, b = Q_part(t)):

    x(t) = 2 Re(Q) / (1 + |Q|²)
    y(t) = 2 Im(Q) / (1 + |Q|²)
    z(t) = (1 − |Q|²) / (1 + |Q|²)

  z = +1  →  north pole  →  P-pure  (i = 0)
  z = −1  →  south pole  →  Q-pure  (i ≠ 0)
  z =  0  →  equal superposition

Physical amplitude:
    at i = 0   :  +1                              (algebraic DC)
    at i ≠ 0   :  −H_{|i|+1} ≈ −ln(|i|+1) − γ    (negative harmonic log)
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
PI         = math.pi
E          = math.e
ALPHA_MIN  = 0.3628
ALPHA_MAX  = 1.0 / (PI - E)
A_STEP     = ALPHA_MAX / ALPHA_MIN
GAMMA      = 0.5772156649015329


# ============================================================
#  Linear interpolation — the 1D replacement of 4D quaternion
# ============================================================
def alpha_i(i: int, K: int) -> float:
    """α_i = α_min + (α_max − α_min)·|i|/K."""
    t = min(abs(i) / max(K, 1), 1.0)
    return ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * t


# ============================================================
#  Coefficients  ·  physical amplitude
# ============================================================
def harmonic_number(n: int) -> float:
    """H_n = 1 + 1/2 + … + 1/n."""
    return sum(1.0 / k for k in range(1, n + 1))


def C_i(i: int) -> float:
    """Coefficient: +1 at i=0 (P), −H_{|i|+1} at i≠0 (Q)."""
    if i == 0:
        return 1.0
    return -harmonic_number(abs(i) + 1)


def C_i_asymptotic(i: int) -> float:
    """Asymptotic form −ln(|i|+1) − γ for large |i|."""
    if i == 0:
        return 1.0
    return -math.log(abs(i) + 1.0) - GAMMA


# ============================================================
#  P and Q sectors
# ============================================================
def P_part(t: float, K: int) -> complex:
    """P sector: i=0, algebraic DC anchor.  Constant +1."""
    return 1.0 + 0.0j


def Q_part(t: float, K: int) -> complex:
    """Q sector: i≠0, transcendental harmonic sum."""
    total = 0.0 + 0.0j
    for i in range(-K, K + 1):
        if i == 0:
            continue
        a = alpha_i(i, K)
        phase = t * i / a
        total += C_i(i) * complex(math.cos(phase), math.sin(phase))
    return total


def zeta(t: float, K: int) -> complex:
    """Full spectral sum = P_part + Q_part."""
    return P_part(t, K) + Q_part(t, K)


# ============================================================
#  Bloch vector  (P = north pole, Q = south pole)
# ============================================================
def bloch_vector(t: float, K: int) -> np.ndarray:
    """
    Bloch vector of |ψ(t)⟩ = (a|0⟩ + b|1⟩) / norm:
        a = P_part = +1
        b = Q_part(t)

        x = 2 Re(Q) / (1 + |Q|²)
        y = 2 Im(Q) / (1 + |Q|²)
        z = (1 − |Q|²) / (1 + |Q|²)
    """
    Q = Q_part(t, K)
    n2 = 1.0 + abs(Q) ** 2
    if n2 < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return np.array([
        2.0 * Q.real / n2,
        2.0 * Q.imag / n2,
        (1.0 - abs(Q) ** 2) / n2,
    ])


def bloch_trajectory(t_grid: np.ndarray, K: int) -> np.ndarray:
    return np.array([bloch_vector(float(t), K) for t in t_grid])


# ============================================================
#  Figures 4.2 – 4.4
# ============================================================

# ------------------------------------------------------------
#  Figure 4.2  ·  Bloch sphere  ·  trajectory as t varies
# ------------------------------------------------------------
def figure_4_2():
    """Bloch sphere: P-pure (north) ↔ Q-pure (south) trajectory."""
    K = 20
    t_grid = np.linspace(0.0, 8.0, 400)
    traj = bloch_trajectory(t_grid, K)

    fig = plt.figure(figsize=(16, 7))
    gs = GridSpec(1, 3, figure=fig, wspace=0.30)

    # ---- (a) Bloch sphere with single K=20 trajectory ----
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    _bloch_wireframe(ax)
    sc = ax.scatter(traj[:, 0], traj[:, 1], traj[:, 2],
                    c=t_grid, cmap='viridis', s=25,
                    edgecolor='none', alpha=0.85)
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
            color='#8e44ad', lw=0.8, alpha=0.5)
    # mark start and end
    ax.scatter([traj[0, 0]], [traj[0, 1]], [traj[0, 2]],
               s=200, marker='o', color='#e74c3c',
               edgecolor='k', linewidth=1.5, zorder=10,
               label=f't=0  (z={traj[0, 2]:+.2f})')
    ax.scatter([traj[-1, 0]], [traj[-1, 1]], [traj[-1, 2]],
               s=200, marker='s', color='#f1c40f',
               edgecolor='k', linewidth=1.5, zorder=10,
               label=f't=8  (z={traj[-1, 2]:+.2f})')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title('Figure 4.2a  ·  Bloch sphere\n'
                 'trajectory t ∈ [0, 8], K=20')
    ax.legend(fontsize=8, loc='upper left')
    ax.set_box_aspect((1, 1, 1))
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.10, label='t')

    # ---- (b) Multiple K values (convergence of α_i structure) ----
    ax = fig.add_subplot(gs[0, 1], projection='3d')
    _bloch_wireframe(ax)
    K_vals = [5, 10, 20, 40]
    cmap = plt.cm.plasma
    for idx, K_val in enumerate(K_vals):
        tg = np.linspace(0.0, 6.0, 200)
        tr = bloch_trajectory(tg, K_val)
        ax.plot(tr[:, 0], tr[:, 1], tr[:, 2],
                color=cmap(idx / (len(K_vals) - 1)),
                lw=1.5, alpha=0.85, label=f'K={K_val}')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title('Figure 4.2b  ·  Bloch sphere\n'
                 'K convergence  ·  P↔Q trajectory')
    ax.legend(fontsize=8, loc='upper left')
    ax.set_box_aspect((1, 1, 1))

    # ---- (c) z-component vs t  ·  P ↔ Q switch ----
    ax = fig.add_subplot(gs[0, 2])
    for K_val in K_vals:
        tg = np.linspace(0.0, 8.0, 400)
        zs = np.array([bloch_vector(float(t), K_val)[2] for t in tg])
        ax.plot(tg, zs, lw=1.2, alpha=0.85, label=f'K={K_val}')
    ax.axhline(0, color='k', lw=0.4)
    ax.axhline(1, color='#16a085', ls='--', lw=1.0, alpha=0.5,
               label='P-pure (north)')
    ax.axhline(-1, color='#e74c3c', ls='--', lw=1.0, alpha=0.5,
               label='Q-pure (south)')
    ax.set_xlabel('t'); ax.set_ylabel('z  =  |P|² − |Q|²')
    ax.set_title('Figure 4.2c  ·  P ↔ Q switch\n'
                 'z(t) crosses 0  →  superposition')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=0.3)

    plt.suptitle(
        'Figure 4.2  ·  Bloch sphere trajectory via 1D linear α_i '
        'interpolation  ·  P = i=0  ↔  Q = i≠0',
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig('figure_4_2_bloch_trajectory.png',
                dpi=120, bbox_inches='tight')
    plt.show()


# ------------------------------------------------------------
#  Figure 4.3  ·  1D linear interpolation replaces 4D quaternion
# ------------------------------------------------------------
def figure_4_3():
    """1D α_i linear interpolation: P at i=0, Q at i≠0."""
    K = 20
    fig = plt.figure(figsize=(16, 7))
    gs = GridSpec(1, 3, figure=fig, wspace=0.30)

    # ---- (a) α_i linear interpolation ----
    ax = fig.add_subplot(gs[0, 0])
    ii = np.arange(-K, K + 1)
    aa = np.array([alpha_i(int(i), K) for i in ii])
    colors = ['#f1c40f' if i == 0 else '#3498db' for i in ii]
    ax.bar(ii, aa - ALPHA_MIN, bottom=ALPHA_MIN,
           color=colors, edgecolor='k', linewidth=0.4)
    ax.axhline(ALPHA_MIN, color='#16a085', ls='--', lw=1.2,
               label=f'α_min = {ALPHA_MIN:.4f}')
    ax.axhline(ALPHA_MAX, color='#e74c3c', ls='--', lw=1.2,
               label=f'α_max = {ALPHA_MAX:.4f}')
    ax.scatter([0], [ALPHA_MIN], s=200, marker='*',
               color='#f1c40f', edgecolor='k', linewidth=1.5,
               zorder=10, label='P sector  (i=0)')
    ax.set_xlabel('i'); ax.set_ylabel('α_i')
    ax.set_title('Figure 4.3a  ·  1D linear interpolation\n'
                 'α_i = α_min + (α_max − α_min)·|i|/K')
    ax.legend(fontsize=8, loc='upper center')
    ax.grid(alpha=0.3, axis='y')

    # ---- (b) P vs Q sector decomposition ----
    ax = fig.add_subplot(gs[0, 1])
    t_vals = np.linspace(0.0, 8.0, 400)
    P_amp = np.abs(np.array([P_part(float(t), K) for t in t_vals]))
    Q_amp = np.abs(np.array([Q_part(float(t), K) for t in t_vals]))
    ax.plot(t_vals, P_amp, color='#16a085', lw=2.0,
            label='|P_part|  =  1  (i=0, algebraic DC)')
    ax.plot(t_vals, Q_amp, color='#e74c3c', lw=1.4,
            label='|Q_part(t)|  (i≠0, harmonic log)')
    ax.fill_between(t_vals, 0, P_amp,
                    color='#16a085', alpha=0.15)
    ax.fill_between(t_vals, 0, Q_amp,
                    color='#e74c3c', alpha=0.15)
    ax.axvline(0, color='k', lw=0.4, ls=':')
    ax.set_xlabel('t'); ax.set_ylabel('|amplitude|')
    ax.set_title('Figure 4.3b  ·  P vs Q amplitude\n'
                 'P is constant · Q oscillates')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (c) physical amplitude at each i ----
    ax = fig.add_subplot(gs[0, 2])
    ii_pos = np.arange(1, K + 1)
    H_vals = np.array([-harmonic_number(int(i) + 1) for i in ii_pos])
    asymp = np.array([-math.log(i + 1) - GAMMA for i in ii_pos])
    ax.plot(ii_pos, H_vals, 'o-', color='#e74c3c', ms=6,
            lw=1.5, label='−H_{i+1}  (exact)')
    ax.plot(ii_pos, asymp, '--', color='#3498db', lw=1.2,
            label='−ln(i+1) − γ  (asymptotic)')
    ax.scatter([0], [1.0], s=250, marker='*',
               color='#f1c40f', edgecolor='k', linewidth=1.5,
               zorder=10, label='+1  at i=0 (P)')
    ax.axhline(0, color='k', lw=0.4)
    ax.set_xlabel('i'); ax.set_ylabel('physical amplitude')
    ax.set_title('Figure 4.3c  ·  Physical amplitude\n'
                 'P: +1 at i=0  ·  Q: −H log at i≠0')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.suptitle(
        'Figure 4.3  ·  1D linear interpolation replacing 4D quaternion '
        'algebra  ·  P at i=0  ·  Q at i≠0',
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig('figure_4_3_linear_interp.png',
                dpi=120, bbox_inches='tight')
    plt.show()


# ------------------------------------------------------------
#  Figure 4.4  ·  Quantum amplitudes  ·  |a|, |b|, probability
# ------------------------------------------------------------
def figure_4_4():
    """Quantum amplitude structure: P (north) · Q (south) · trajectory."""
    K = 20
    t_grid = np.linspace(0.0, 8.0, 400)
    traj = bloch_trajectory(t_grid, K)

    fig = plt.figure(figsize=(16, 11))
    gs = GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.35)

    # ---- (a) Bloch sphere with P/Q axes ----
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    _bloch_wireframe(ax)
    sc = ax.scatter(traj[:, 0], traj[:, 1], traj[:, 2],
                    c=t_grid, cmap='viridis', s=25, alpha=0.85)
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2],
            color='#8e44ad', lw=0.8, alpha=0.5)

    # sample markers at selected t
    sample_ts = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    for ts in sample_ts:
        bv = bloch_vector(ts, K)
        ax.scatter([bv[0]], [bv[1]], [bv[2]],
                   s=100, marker='o', color='#f1c40f',
                   edgecolor='k', linewidth=1.0, zorder=9)
        ax.text(bv[0] * 1.15, bv[1] * 1.15, bv[2] * 1.15,
                f'{ts:.0f}', fontsize=7)

    # north/south markers
    ax.text(0, 0, 1.35, '|0⟩ = P\n(i=0)',
            ha='center', fontsize=9, fontweight='bold',
            color='#16a085')
    ax.text(0, 0, -1.35, '|1⟩ = Q\n(i≠0)',
            ha='center', fontsize=9, fontweight='bold',
            color='#e74c3c')

    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax.set_title('Figure 4.4a  ·  Bloch sphere\n'
                 'P at north pole · Q at south pole')
    ax.set_box_aspect((1, 1, 1))
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.10, label='t')

    # ---- (b) Amplitude magnitudes |a|, |b| ----
    ax = fig.add_subplot(gs[0, 1])
    a_vals = np.array([abs(P_part(float(t), K)) for t in t_grid])
    b_vals = np.array([abs(Q_part(float(t), K)) for t in t_grid])
    norm = np.sqrt(a_vals**2 + b_vals**2)
    a_n = a_vals / norm
    b_n = b_vals / norm

    ax.plot(t_grid, a_n, color='#16a085', lw=2.0,
            label='|a| = |P_part| / norm')
    ax.plot(t_grid, b_n, color='#e74c3c', lw=2.0,
            label='|b| = |Q_part| / norm')
    ax.fill_between(t_grid, 0, a_n,
                    color='#16a085', alpha=0.15)
    ax.fill_between(t_grid, 0, b_n,
                    color='#e74c3c', alpha=0.15)
    ax.axhline(1/np.sqrt(2), color='k', ls=':', lw=1.0,
               label='1/√2  (superposition)')
    ax.set_xlabel('t'); ax.set_ylabel('|amplitude|  (normalized)')
    ax.set_title('Figure 4.4b  ·  |a|, |b| vs t\n'
                 'P (teal) · Q (red) · equal at 1/√2')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (c) Bloch vector components vs t ----
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(t_grid, traj[:, 0], color='#3498db', lw=1.4,
            label='x(t)')
    ax.plot(t_grid, traj[:, 1], color='#e67e22', lw=1.4,
            label='y(t)')
    ax.plot(t_grid, traj[:, 2], color='#8e44ad', lw=1.6,
            label='z(t) = |P|² − |Q|²')
    ax.axhline(0, color='k', lw=0.4)
    ax.axhline(1, color='#16a085', ls='--', lw=0.8, alpha=0.5)
    ax.axhline(-1, color='#e74c3c', ls='--', lw=0.8, alpha=0.5)
    ax.set_xlabel('t'); ax.set_ylabel('Bloch component')
    ax.set_title('Figure 4.4c  ·  Bloch vector components\n'
                 'x, y transverse · z vertical (P↔Q)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (d) probability distribution over t ----
    ax = fig.add_subplot(gs[1, 0])
    p_north = np.array([bloch_vector(float(t), K)[2] * 0.5 + 0.5
                        for t in t_grid])
    p_south = 1.0 - p_north
    ax.plot(t_grid, p_north, color='#16a085', lw=2.0,
            label='P(P)  =  (1 + z)/2')
    ax.plot(t_grid, p_south, color='#e74c3c', lw=2.0,
            label='P(Q)  =  (1 − z)/2')
    ax.fill_between(t_grid, 0, p_north,
                    color='#16a085', alpha=0.15)
    ax.fill_between(t_grid, 0, p_south,
                    color='#e74c3c', alpha=0.15)
    ax.axhline(0.5, color='k', ls=':', lw=1.0,
               label='50/50')
    ax.set_xlabel('t'); ax.set_ylabel('probability')
    ax.set_title('Figure 4.4d  ·  Sector probabilities\n'
                 'P(P) = (1+z)/2  ·  P(Q) = (1−z)/2')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ---- (e) 4D vs 1D encoding comparison ----
    ax = fig.add_subplot(gs[1, 1])
    labels = ['4D quaternion\n(M(x,y)⊗, trace plane)',
              '1D linear interp\n(α_i on line)',
              'Bloch sphere\n(2-state quantum)']
    dims = [4, 1, 2]
    colors_dim = ['#8e44ad', '#16a085', '#f1c40f']
    ax.bar(labels, dims, color=colors_dim, edgecolor='k')
    for i, d in enumerate(dims):
        ax.text(i, d + 0.1, f'{d}D', ha='center', fontsize=10,
                fontweight='bold')
    ax.set_ylabel('dimension')
    ax.set_title('Figure 4.4e  ·  Encoding dimension\n'
                 '4D → 1D → Bloch (2D surface)')
    ax.grid(alpha=0.3, axis='y')

    # ---- (f) Summary ----
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    txt = [
        'Summary',
        '=' * 38,
        '',
        f'  1D α_i interpolation:',
        f'    α_min = {ALPHA_MIN:.4f}  (i=0, P)',
        f'    α_max = {ALPHA_MAX:.4f}  (i=±K)',
        f'    A_STEP = {A_STEP:.4f}',
        '',
        f'  Sectors:',
        f'    P (i=0)  :  C[0] = +1',
        f'               algebraic DC anchor',
        f'               |0⟩ = north pole',
        '',
        f'    Q (i≠0)  :  C[i] = −H_{{|i|+1}}',
        f'               negative harmonic log',
        f'               ≈ −ln(|i|+1) − γ',
        f'               |1⟩ = south pole',
        '',
        f'  Bloch sphere:',
        f'    x = 2 Re(Q)/(1+|Q|²)',
        f'    y = 2 Im(Q)/(1+|Q|²)',
        f'    z = (1−|Q|²)/(1+|Q|²)',
        '',
        f'  Physical amplitude:',
        f'    i=0:  +1',
        f'    i≠0:  −H_{{|i|+1}} ≈ −ln(|i|+1)−γ',
    ]
    ax.text(0.0, 1.0, '\n'.join(txt), va='top',
            family='monospace', fontsize=8.5)

    plt.suptitle(
        'Figure 4.4  ·  Quantum amplitudes via 1D α_i interpolation  ·  '
        'P at north pole (i=0) · Q at south pole (i≠0)',
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('figure_4_4_quantum_amplitudes.png',
                dpi=120, bbox_inches='tight')
    plt.show()


# ============================================================
#  Helper: Bloch sphere wireframe
# ============================================================
def _bloch_wireframe(ax):
    """Draw Bloch sphere wireframe + axes."""
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, color='lightgray',
                      alpha=0.3, linewidth=0.5)

    ax.plot([-1.2, 1.2], [0, 0], [0, 0], 'k-', alpha=0.3, lw=0.8)
    ax.plot([0, 0], [-1.2, 1.2], [0, 0], 'k-', alpha=0.3, lw=0.8)
    ax.plot([0, 0], [0, 0], [-1.2, 1.2], 'k-', alpha=0.3, lw=0.8)

    # Poles
    ax.scatter([0], [0], [1], s=180, marker='^',
               color='#16a085', edgecolor='k',
               linewidth=1.2, zorder=10)
    ax.scatter([0], [0], [-1], s=180, marker='v',
               color='#e74c3c', edgecolor='k',
               linewidth=1.2, zorder=10)

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_zlim(-1.3, 1.3)


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Quantum amplitude via 1D α_i interpolation on Bloch sphere")
    print("=" * 78)
    print(f"  α_min = {ALPHA_MIN:.4f}  (i=0, P sector)")
    print(f"  α_max = {ALPHA_MAX:.4f}  (i=±K, boundary)")
    print(f"  A_STEP = {A_STEP:.4f}")
    print()

    K = 20
    print(f"  P sector  (i=0)  :  C[0] = +1   algebraic DC anchor")
    print(f"  Q sector  (i≠0)  :  C[i] = −H_{{|i|+1}}")
    print()
    print(f"  {'i':>4s}  {'α_i':>10s}  {'C[i]':>12s}  "
          f"{'−ln(|i|+1)−γ':>14s}  {'sector':>8s}")
    print("  " + "-" * 56)
    for i in (0, 1, 2, 5, 10, 20):
        a = alpha_i(i, K)
        c = C_i(i)
        ca = C_i_asymptotic(i)
        sec = 'P' if i == 0 else 'Q'
        print(f"  {i:>4d}  {a:>10.4f}  {c:>+12.6f}  "
              f"{ca:>+14.6f}  {sec:>8s}")
    print()

    # Trace the Bloch trajectory
    print("Bloch trajectory samples:")
    print(f"  {'t':>5s}  {'x':>8s}  {'y':>8s}  {'z':>8s}  "
          f"{'P(z>0)':>8s}  {'Q(z<0)':>8s}")
    print("  " + "-" * 48)
    for ts in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        bv = bloch_vector(ts, K)
        pP = 0.5 * (1 + bv[2])
        pQ = 0.5 * (1 - bv[2])
        print(f"  {ts:>5.1f}  {bv[0]:>+8.4f}  {bv[1]:>+8.4f}  "
              f"{bv[2]:>+8.4f}  {pP:>8.4f}  {pQ:>8.4f}")
    print()

    # Generate figures
    figure_4_2()
    figure_4_3()
    figure_4_4()
    print("Done.")


if __name__ == "__main__":
    demo()