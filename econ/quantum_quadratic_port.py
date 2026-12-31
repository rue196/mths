#!/usr/bin/env python3
"""
quantum_quadratic_port.py
=========================

Quantum version of quadratic_port.py using the Bloch sphere representation
and O(K log K) Möbius convolution from OK_log_K_ugc_mandel.py.

Conceptual mapping
------------------
  Classical (quadratic_port.py)      Quantum (this file)
  ------------------------------     ------------------------------------
  shock s(n) = μ(n)cos(θ)/DENSITY    ψ_imag(n) = b(n)/√(a²+b²)
  chirped phase θ = a·n²+b·n+c      same, drives transcendental amplitude
  deterministic path                 Bloch trajectory in yz-plane
  phase contrarian signal            y_b interference + z_b confidence
  asset weights w_i                  Bloch-modulated weights

Quantum state per asset/time:
  |ψ_i(n)⟩ = (a_i(n)|0⟩ + i·b_i(n)|1⟩) / √(|a|² + |b|²)

  a_i(n) = -H_n                       [algebraic, real, history/data]
  b_i(n) = κ·α·F(n)·cos(θ_i(n))       [transcendental, pure imaginary]
  F = μ * H  (O(K log K))             [Möbius convolution of harmonics]
  θ_i(n) = a_i·n² + b_i·n + c_i       [asset-specific chirped phase]

Bloch vector lies in yz-plane (a real, b imaginary):
  x_b = 0
  y_b = -2·a·b / (a²+b²)              [interference, sign = sign(cos θ)]
  z_b = (a²-b²) / (a²+b²)             [>0 algebraic, <0 transcendental]

Pure-imaginary transcendental path:
  ψ_imag(n) = b(n) / √(a²+b²)

Causal chain:
  history/data (H, F) → drives → chirped phase (θ) → drives → pure imaginary path

π-recovery:
  Q(n) = Δ_c A(n), A(n) = 10·α·sin(n²°)
  Q(4) ≈ π (minimum |Q−π| at n=4, x=3)
"""

from __future__ import annotations
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ============================================================
# CONSTANTS
# ============================================================
PI = math.pi
E = math.e
ALPHA = 1.0 / (PI - E)              # 1/(π−e) ≈ 2.362
DENSITY = 6.0 / (PI * PI)           # ≈ 0.6079271018 (square-free density)
GAMMA = 0.5772156649015329
KAPPA = 3.0                         # quantum coupling strength

# ============================================================
# SECTION 1 — MÖBIUS SIEVE + HARMONIC NUMBERS + F = μ*H
# ============================================================
def mobius_sieve(K: int) -> np.ndarray:
    """O(K) linear sieve for μ(n)."""
    mu = np.zeros(K + 1, dtype=np.int8)
    mu[1] = 1
    primes, comp = [], np.zeros(K + 1, dtype=bool)
    for i in range(2, K + 1):
        if not comp[i]:
            primes.append(i); mu[i] = -1
        for p in primes:
            if i * p > K:
                break
            comp[i * p] = True
            if i % p == 0:
                mu[i * p] = 0
                break
            mu[i * p] = -mu[i]
    return mu


def harmonic_numbers(K: int) -> np.ndarray:
    H = np.zeros(K + 1)
    if K >= 1:
        H[1] = 1.0
    for n in range(2, K + 1):
        H[n] = H[n - 1] + 1.0 / n
    return H


def mobius_convolution_H(K: int):
    """O(K log K) Möbius convolution F = μ * H."""
    mu = mobius_sieve(K)
    H = harmonic_numbers(K)
    F = np.zeros(K + 1)
    for d in range(1, K + 1):
        if mu[d] == 0:
            continue
        md = int(mu[d])
        for m in range(1, K // d + 1):
            F[d * m] += md * H[m]
    return F, mu, H

# ============================================================
# SECTION 2 — π-RECOVERY
# ============================================================
def A_of_n(n: float) -> float:
    return 10.0 * ALPHA * math.sin(math.radians(n * n))


def finite_step_central(n: int) -> float:
    if n < 2:
        return 0.0
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))

# ============================================================
# SECTION 3 — ASSET DEFINITIONS
# ============================================================
ASSETS = {
    'US Large Growth': {'a': 4.0e-5, 'b': 0.105, 'c': 0.00, 'mu': 0.100, 'sigma': 0.20, 'w': 0.25},
    'US Large Value':  {'a': 1.5e-5, 'b': 0.070, 'c': 0.90, 'mu': 0.080, 'sigma': 0.15, 'w': 0.15},
    'US Small Cap':    {'a': 3.5e-5, 'b': 0.115, 'c': 1.80, 'mu': 0.090, 'sigma': 0.23, 'w': 0.10},
    'International':   {'a': 2.0e-5, 'b': 0.080, 'c': 2.70, 'mu': 0.070, 'sigma': 0.18, 'w': 0.10},
    'US Bonds':        {'a': 3.0e-6, 'b': 0.030, 'c': 3.60, 'mu': 0.045, 'sigma': 0.06, 'w': 0.20},
    'Gold':            {'a': 5.0e-5, 'b': 0.130, 'c': 4.50, 'mu': 0.050, 'sigma': 0.16, 'w': 0.05},
    'REITs':           {'a': 2.5e-5, 'b': 0.090, 'c': 5.40, 'mu': 0.075, 'sigma': 0.19, 'w': 0.10},
    'Cash':            {'a': 0.0,    'b': 0.005, 'c': 6.30, 'mu': 0.035, 'sigma': 0.005, 'w': 0.05},
}

# ============================================================
# SECTION 4 — QUANTUM BLOCH STATE PER ASSET
# ============================================================
def compute_bloch_states(F, H, K, a_param, b_param, c_param, kappa=KAPPA):
    """
    Compute Bloch state trajectory for one asset over n = 1..K.

    |ψ(n)⟩ = (a(n)|0⟩ + i·b(n)|1⟩) / √(a² + b²)

    a(n) = -H_n                          [algebraic, history/data]
    b(n) = κ·α·F(n)·cos(θ(n))            [transcendental, phase-driven]
    θ(n) = a_param·n² + b_param·n + c_param
    """
    states = {
        'a': np.zeros(K), 'b': np.zeros(K),
        'y_b': np.zeros(K), 'z_b': np.zeros(K),
        'psi_imag': np.zeros(K),
        'theta': np.zeros(K),
        'p_alg': np.zeros(K), 'p_trans': np.zeros(K),
        'Q': np.zeros(K),
    }

    for n in range(1, K + 1):
        H_n = H[n]
        F_n = F[n]
        theta = a_param * n * n + b_param * n + c_param

        # Algebraic amplitude (real, from history/data)
        a = -H_n

        # Transcendental amplitude (phase-driven, pure imaginary coefficient)
        b = kappa * ALPHA * F_n * math.cos(theta)

        n2 = a * a + b * b
        if n2 > 0:
            y_b = -2.0 * a * b / n2
            z_b = (a * a - b * b) / n2
            psi_imag = b / math.sqrt(n2)
        else:
            y_b, z_b, psi_imag = 0.0, 1.0, 0.0

        p_alg = (1.0 + z_b) / 2.0
        p_trans = (1.0 - z_b) / 2.0

        idx = n - 1
        states['a'][idx] = a
        states['b'][idx] = b
        states['y_b'][idx] = y_b
        states['z_b'][idx] = z_b
        states['psi_imag'][idx] = psi_imag
        states['theta'][idx] = theta
        states['p_alg'][idx] = p_alg
        states['p_trans'][idx] = p_trans
        states['Q'][idx] = finite_step_central(n)

    return states

# ============================================================
# SECTION 5 — QUANTUM PORTFOLIO SIMULATION
# ============================================================
def simulate_quantum_portfolio(assets, K=360, kappa=KAPPA):
    """
    Deterministic quantum portfolio using Bloch states.

    The shock is the pure-imaginary transcendental path ψ_imag,
    normalized to unit variance per asset.
    """
    F, mu, H = mobius_convolution_H(K + 5)
    names = list(assets.keys())
    n_assets = len(names)

    all_states = {}
    for name in names:
        p = assets[name]
        all_states[name] = compute_bloch_states(
            F, H, K, p['a'], p['b'], p['c'], kappa=kappa
        )

    # Extract normalized shocks from ψ_imag (transcendental pure imaginary path)
    shocks = np.zeros((K, n_assets))
    for j, name in enumerate(names):
        psi = all_states[name]['psi_imag']
        std = np.std(psi)
        if std > 1e-12:
            shocks[:, j] = psi / std
        else:
            shocks[:, j] = 0.0

    # Log returns
    log_returns = np.zeros((K, n_assets))
    for j, name in enumerate(names):
        p = assets[name]
        log_returns[:, j] = p['mu'] / 12 + p['sigma'] / math.sqrt(12) * shocks[:, j]

    # Cumulative
    cum_log = np.vstack([np.zeros(n_assets), np.cumsum(log_returns, axis=0)])
    prices = np.exp(cum_log)

    # Base weights (buy-and-hold rebalanced)
    w = np.array([assets[name]['w'] for name in names])
    w /= w.sum()

    port_val = np.zeros(K + 1)
    port_val[0] = 1.0
    for t in range(K):
        port_ret = float(w @ log_returns[t])
        port_val[t + 1] = port_val[t] * (1.0 + port_ret)

    return {
        'time_years': np.arange(K + 1) / 12,
        'prices': prices,
        'shocks': shocks,
        'log_returns': log_returns,
        'portfolio': port_val,
        'names': names,
        'weights': w,
        'states': all_states,
        'F': F, 'mu': mu, 'H': H,
    }


def simulate_bloch_weighted_portfolio(assets, K=360, kappa=KAPPA,
                                      lambda_z=0.20, lambda_y=0.30):
    """
    Quantum portfolio with Bloch-modulated weights.

    w_i(n) = w_i · (1 + λ_z·z_b + λ_y·P_trans·(−y_b))

    - z_b > 0: algebraic dominates (data confidence) → weight up
    - P_trans·(−y_b): contrarian phase signal gated by transcendental probability
    """
    F, mu, H = mobius_convolution_H(K + 5)
    names = list(assets.keys())
    n_assets = len(names)

    all_states = {}
    for name in names:
        p = assets[name]
        all_states[name] = compute_bloch_states(
            F, H, K, p['a'], p['b'], p['c'], kappa=kappa
        )

    shocks = np.zeros((K, n_assets))
    for j, name in enumerate(names):
        psi = all_states[name]['psi_imag']
        std = np.std(psi)
        shocks[:, j] = psi / std if std > 1e-12 else 0.0

    log_returns = np.zeros((K, n_assets))
    for j, name in enumerate(names):
        p = assets[name]
        log_returns[:, j] = p['mu'] / 12 + p['sigma'] / math.sqrt(12) * shocks[:, j]

    base_w = np.array([assets[name]['w'] for name in names])
    base_w /= base_w.sum()

    port_val = np.zeros(K + 1)
    port_val[0] = 1.0
    weight_history = np.zeros((K, n_assets))

    for t in range(K):
        w_t = base_w.copy()
        for j, name in enumerate(names):
            st = all_states[name]
            z_b = st['z_b'][t]
            y_b = st['y_b'][t]
            p_trans = st['p_trans'][t]

            modulation = 1.0 + lambda_z * z_b + lambda_y * p_trans * (-y_b)
            w_t[j] *= max(modulation, 0.05)

        w_t = np.clip(w_t, 0.0, None)
        s = w_t.sum()
        w_t = w_t / s if s > 0 else base_w.copy()

        weight_history[t] = w_t
        port_ret = float(w_t @ log_returns[t])
        port_val[t + 1] = port_val[t] * (1.0 + port_ret)

    return port_val, weight_history, all_states

# ============================================================
# SECTION 6 — MONTE CARLO COMPARISON
# ============================================================
def simulate_monte_carlo_portfolio(assets, K=360, n_paths=1000, seed=42):
    """Traditional Monte Carlo GBM for comparison."""
    rng = np.random.default_rng(seed)
    names = list(assets.keys())
    n_assets = len(names)

    mu_arr = np.array([assets[n]['mu'] for n in names])
    sigma_arr = np.array([assets[n]['sigma'] for n in names])
    w = np.array([assets[n]['w'] for n in names]); w /= w.sum()

    drift = mu_arr / 12 - 0.5 * (sigma_arr ** 2) / 12
    vol = sigma_arr / math.sqrt(12)

    Z = rng.standard_normal((n_paths, K, n_assets))
    log_returns = drift + vol * Z
    cum_log = np.concatenate([
        np.zeros((n_paths, 1, n_assets)),
        np.cumsum(log_returns, axis=1)
    ], axis=1)
    prices = np.exp(cum_log)

    port_paths = np.ones((n_paths, K + 1))
    for t in range(K):
        port_ret = np.einsum('j,ijk->ik', w, log_returns[:, t:t+1, :])[:, 0]
        port_paths[:, t + 1] = port_paths[:, t] * (1.0 + port_ret)

    return {
        'time_years': np.arange(K + 1) / 12,
        'port_paths': port_paths,
        'mean_path': port_paths.mean(axis=0),
        'p5': np.percentile(port_paths, 5, axis=0),
        'p25': np.percentile(port_paths, 25, axis=0),
        'p50': np.percentile(port_paths, 50, axis=0),
        'p75': np.percentile(port_paths, 75, axis=0),
        'p95': np.percentile(port_paths, 95, axis=0),
    }

# ============================================================
# SECTION 7 — PORTFOLIO METRICS
# ============================================================
def compute_metrics(port_val):
    K = len(port_val) - 1
    total_ret = port_val[-1] / port_val[0] - 1
    years = K / 12
    cagr = (port_val[-1] / port_val[0]) ** (1.0 / years) - 1

    rets = np.diff(port_val) / port_val[:-1]
    vol = np.std(rets) * math.sqrt(12)
    sharpe = (cagr - 0.035) / vol if vol > 0 else 0.0

    peak = np.maximum.accumulate(port_val)
    dd = (port_val - peak) / peak
    max_dd = dd.min()

    downside = rets[rets < 0]
    downside_vol = np.std(downside) * math.sqrt(12) if len(downside) > 0 else vol
    sortino = (cagr - 0.035) / downside_vol if downside_vol > 0 else 0.0

    return {
        'total_return': total_ret, 'cagr': cagr, 'vol': vol,
        'sharpe': sharpe, 'sortino': sortino, 'max_dd': max_dd,
        'final_value': port_val[-1],
    }

# ============================================================
# SECTION 8 — VISUALIZATION
# ============================================================
def visualize(qh, bloch_port, weight_hist, states, mc, K):
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    names = qh['names']
    time_years = qh['time_years']
    selected = ['US Large Growth', 'US Bonds', 'Gold']
    colors_sel = ['#e74c3c', '#3498db', '#f1c40f']

    # ---- (1) Bloch sphere 3D ----
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    xb = np.outer(np.cos(u), np.sin(v))
    yb = np.outer(np.sin(u), np.sin(v))
    zb = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xb, yb, zb, color='lightgray', alpha=0.20, lw=0.5)

    k_show = min(60, K)
    for name, color in zip(selected, colors_sel):
        st = states[name]
        ax.plot(np.zeros(k_show), st['y_b'][:k_show], st['z_b'][:k_show],
                color=color, lw=1.3, alpha=0.75, label=name)
        ax.scatter([0], [st['y_b'][0]], [st['z_b'][0]],
                   s=80, color=color, edgecolor='k', lw=0.8)

    ax.scatter([0], [0], [1], s=220, marker='^', color='#16a085',
               edgecolor='k', lw=1.2, zorder=10)
    ax.scatter([0], [0], [-1], s=220, marker='v', color='#e74c3c',
               edgecolor='k', lw=1.2, zorder=10)
    ax.text(0, 0, 1.38, '|0⟩=alg', ha='center', fontsize=8,
            fontweight='bold', color='#16a085')
    ax.text(0, 0, -1.38, '|1⟩=trans', ha='center', fontsize=8,
            fontweight='bold', color='#e74c3c')

    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_zlim(-1.3, 1.3)
    ax.set_xlabel('x_b'); ax.set_ylabel('y_b'); ax.set_zlabel('z_b')
    ax.set_title('(1) Bloch sphere · yz-plane trajectories\n'
                 'pure imaginary transcendental paths', fontsize=9)
    ax.legend(fontsize=6, loc='upper left')
    ax.set_box_aspect((1, 1, 1))

    # ---- (2) Portfolio comparison ----
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(time_years, qh['portfolio'], 'k-', lw=2, label='Quantum (fixed w)')
    ax.plot(time_years, bloch_port, 'b-', lw=2, label='Bloch-weighted')
    ax.plot(time_years, mc['mean_path'], 'r--', lw=1.5, label='MC mean')
    ax.fill_between(time_years, mc['p5'], mc['p95'],
                    color='red', alpha=0.10, label='MC 5-95%')
    ax.fill_between(time_years, mc['p25'], mc['p75'],
                    color='red', alpha=0.20, label='MC 25-75%')
    ax.set_xlabel('Years'); ax.set_ylabel('Portfolio value')
    ax.set_title('(2) Portfolio comparison', fontsize=9)
    ax.set_yscale('log'); ax.grid(alpha=0.3); ax.legend(fontsize=7)

    # ---- (3) z_b evolution ----
    ax = fig.add_subplot(gs[0, 2])
    for name, color in zip(selected, colors_sel):
        ax.plot(time_years[1:], states[name]['z_b'],
                color=color, lw=1.0, alpha=0.8, label=name)
    ax.axhline(0, color='k', ls=':', lw=0.8)
    ax.set_xlabel('Years'); ax.set_ylabel('z_b')
    ax.set_title('(3) Bloch z_b · algebraic vs transcendental', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=6)
    ax.set_ylim(-1.1, 1.1)

    # ---- (4) ψ_imag path series ----
    ax = fig.add_subplot(gs[1, 0])
    for name, color in zip(selected, colors_sel):
        ax.plot(time_years[1:], states[name]['psi_imag'],
                color=color, lw=0.8, alpha=0.7, label=name)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('Years'); ax.set_ylabel('ψ_imag')
    ax.set_title('(4) Pure imaginary transcendental path\n'
                 'ψ_imag = b / √(a²+b²)', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=6)

    # ---- (5) F = μ*H source ----
    ax = fig.add_subplot(gs[1, 1])
    k_show = min(60, K)
    ns = np.arange(1, k_show + 1)
    ax.stem(ns, qh['F'][1:k_show + 1], linefmt='C0-', markerfmt='C0.',
            basefmt='k-')
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(4, color='#f1c40f', ls='--', lw=1.5, alpha=0.7,
               label='n=4 (π-rec)')
    ax.set_xlabel('n'); ax.set_ylabel('F(n) = (μ*H)(n)')
    ax.set_title('(5) F = μ*H · O(K log K) source', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7)

    # ---- (6) π-recovery ----
    ax = fig.add_subplot(gs[1, 2])
    Qs = np.array([finite_step_central(n) for n in range(1, k_show + 1)])
    ax.plot(ns, Qs, 'o-', color='#3498db', ms=3, lw=0.8, alpha=0.7)
    ax.axhline(PI, color='#e74c3c', ls='--', lw=1.5, label='π')
    ax.axhspan(PI - 3e-3, PI + 3e-3, color='#e74c3c', alpha=0.15)
    ax.scatter([4], [finite_step_central(4)], s=400, marker='*',
               color='#f1c40f', edgecolor='k', lw=1.5, zorder=10,
               label='π-recovery n=4')
    ax.set_xlabel('n'); ax.set_ylabel('Q(n) = Δ_c A(n)')
    ax.set_title('(6) π-recovery · Q(n) vs n', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7)

    # ---- (7) Drawdowns ----
    ax = fig.add_subplot(gs[2, 0])
    for arr, label, color, ls in [
        (qh['portfolio'], 'Quantum', 'k', '-'),
        (bloch_port, 'Bloch-weighted', 'b', '-'),
        (mc['mean_path'], 'MC mean', 'r', '--'),
    ]:
        peak = np.maximum.accumulate(arr)
        dd = (arr - peak) / peak * 100
        ax.plot(time_years, dd, color=color, ls=ls, lw=1.3, label=label)
    ax.fill_between(time_years,
                    (qh['portfolio'] - np.maximum.accumulate(qh['portfolio'])) /
                    np.maximum.accumulate(qh['portfolio']) * 100, 0,
                    color='black', alpha=0.15)
    ax.set_xlabel('Years'); ax.set_ylabel('Drawdown (%)')
    ax.set_title('(7) Drawdown profile', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7)

    # ---- (8) Weight evolution ----
    ax = fig.add_subplot(gs[2, 1])
    for j, name in enumerate(names):
        ax.plot(time_years[1:], weight_hist[:, j], lw=1.0, label=name)
    ax.set_xlabel('Years'); ax.set_ylabel('Weight')
    ax.set_title('(8) Bloch-weighted allocations', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=5, ncol=2)

    # ---- (9) Return distribution ----
    ax = fig.add_subplot(gs[2, 2])
    rets_q = np.diff(qh['portfolio']) / qh['portfolio'][:-1] * 100
    rets_b = np.diff(bloch_port) / bloch_port[:-1] * 100
    rets_m = np.diff(mc['mean_path']) / mc['mean_path'][:-1] * 100
    ax.hist(rets_q, bins=40, alpha=0.5, color='k', label='Quantum', density=True)
    ax.hist(rets_b, bins=40, alpha=0.5, color='b', label='Bloch-wtd', density=True)
    ax.hist(rets_m, bins=40, alpha=0.4, color='r', label='MC', density=True)
    ax.axvline(0, color='k', ls=':', alpha=0.5)
    ax.set_xlabel('Monthly return (%)'); ax.set_ylabel('Density')
    ax.set_title('(9) Return distribution', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.suptitle(
        f"Quantum Quadratic Portfolio · Bloch O(K log K) · "
        f"α={ALPHA:.4f} · κ={KAPPA:.1f} · {K // 12}y horizon",
        fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('quantum_quadratic_port.png', dpi=120, bbox_inches='tight')
    plt.show()

# ============================================================
# SECTION 9 — MAIN
# ============================================================
def main():
    K = 360
    print("=" * 72)
    print("QUANTUM QUADRATIC PORTFOLIO — BLOCH SPHERE O(K log K)")
    print(f"Horizon: {K} months ({K // 12} years)")
    print(f"α = 1/(π−e) = {ALPHA:.6f}, κ = {KAPPA:.1f}")
    print("=" * 72)
    print()

    # Quantum portfolio (fixed weights)
    t0 = time.time()
    qh = simulate_quantum_portfolio(ASSETS, K=K)
    t_q = time.time() - t0
    q_metrics = compute_metrics(qh['portfolio'])
    print(f"Quantum simulation:         {t_q:.3f} s")

    # Bloch-weighted portfolio
    t0 = time.time()
    bloch_port, weight_hist, _ = simulate_bloch_weighted_portfolio(ASSETS, K=K)
    t_b = time.time() - t0
    b_metrics = compute_metrics(bloch_port)
    print(f"Bloch-weighted simulation:  {t_b:.3f} s")

    # MC comparison
    t0 = time.time()
    mc = simulate_monte_carlo_portfolio(ASSETS, K=K, n_paths=1000, seed=42)
    t_mc = time.time() - t0
    mc_metrics = compute_metrics(mc['mean_path'])
    print(f"Monte Carlo (1000 paths):   {t_mc:.3f} s")
    print()

    # Comparison table
    print("--- Performance Comparison (30 years) ---")
    print(f"{'Metric':<22} {'Quantum':>12} {'Bloch-wtd':>12} {'MC Mean':>12}")
    print("-" * 60)
    for key in ['cagr', 'vol', 'sharpe', 'sortino', 'max_dd',
                'total_return', 'final_value']:
        fmt = {
            'cagr': '{:.2%}', 'vol': '{:.2%}', 'sharpe': '{:.3f}',
            'sortino': '{:.3f}', 'max_dd': '{:.2%}',
            'total_return': '{:.2%}', 'final_value': '{:.4f}'
        }[key]
        print(f"{key:<22} {fmt.format(q_metrics[key]):>12} "
              f"{fmt.format(b_metrics[key]):>12} "
              f"{fmt.format(mc_metrics[key]):>12}")
    print()

    # Bloch diagnostics
    print("--- Bloch Sphere Diagnostics ---")
    print(f"{'Asset':<20} {'z_b(1)':>8} {'z_b(360)':>10} "
          f"{'P_trans(1)':>10} {'P_trans(360)':>12}")
    print("-" * 66)
    for name in qh['names']:
        st = qh['states'][name]
        print(f"{name:<20} {st['z_b'][0]:>+8.4f} {st['z_b'][-1]:>+10.4f} "
              f"{st['p_trans'][0]:>10.4f} {st['p_trans'][-1]:>12.4f}")
    print()

    # π-recovery
    x_star = min(range(1, 20),
                 key=lambda n: abs(finite_step_central(n) - PI))
    print(f"π-recovery: n* = {x_star}, "
          f"Q(n*) = {finite_step_central(x_star):.8f}, "
          f"|Q−π| = {abs(finite_step_central(x_star) - PI):.2e}")
    print()

    # Final diagnostics
    print("=" * 72)
    print("FINAL DIAGNOSTICS — 30-YEAR HORIZON")
    print("=" * 72)
    print(f"Quantum final value:          ${qh['portfolio'][-1]:.4f}")
    print(f"Bloch-weighted final value:   ${bloch_port[-1]:.4f}")
    print(f"MC mean final value:          ${mc['mean_path'][-1]:.4f}")
    print(f"MC median final value:        ${mc['p50'][-1]:.4f}")
    print(f"MC 5th percentile:            ${mc['p5'][-1]:.4f}")
    print(f"MC 95th percentile:           ${mc['p95'][-1]:.4f}")
    print()
    print(f"Quantum CAGR:                 {q_metrics['cagr'] * 100:.2f}%")
    print(f"Bloch-weighted CAGR:          {b_metrics['cagr'] * 100:.2f}%")
    print(f"MC CAGR:                      {mc_metrics['cagr'] * 100:.2f}%")
    print(f"Quantum Sharpe:               {q_metrics['sharpe']:.3f}")
    print(f"Bloch-weighted Sharpe:        {b_metrics['sharpe']:.3f}")
    print(f"MC Sharpe:                    {mc_metrics['sharpe']:.3f}")
    print(f"Quantum Max DD:               {q_metrics['max_dd'] * 100:.2f}%")
    print(f"Bloch-weighted Max DD:        {b_metrics['max_dd'] * 100:.2f}%")
    print(f"MC Max DD:                    {mc_metrics['max_dd'] * 100:.2f}%")
    print()
    print(f"Square-free density 6/π²:     {DENSITY:.8f}")
    print(f"α = 1/(π−e):                  {ALPHA:.8f}")
    print(f"κ (quantum coupling):         {KAPPA:.2f}")
    print("=" * 72)

    visualize(qh, bloch_port, weight_hist, qh['states'], mc, K)
    print("Done.")


if __name__ == "__main__":
    main()