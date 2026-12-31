#!/usr/bin/env python3
"""
risk_managed_quantum_port.py
============================

Risk management version of quantum_quadratic_port.py.

Two sleeves
-----------
  WILD sleeve : Bloch-dominated quantum path
                (transcendental ψ_imag, chirped phase θ, F = μ*H)
  MILD sleeve : Monte Carlo mean path from quadratic_port.py
                (classical, smooth drift-only)

Risk manager blends them:
  w_wild(t) = w_wild_base · f_regime · f_trans · f_vol · f_dd
  w_mild(t) = 1 − w_wild(t)

Factors
-------
  f_regime  : z_b > 0 (algebraic dominates) → allow wild
              z_b < 0 (transcendental dominates) → throttle
  f_trans   : P_trans high → cap wild (phase uncertainty)
  f_vol     : vol targeting — wild contribution ≤ target_vol
  f_dd      : drawdown circuit breaker

Causal chain
------------
  history/data (H, F) → chirped phase (θ) → pure imaginary path (ψ_imag)
  → wild sleeve → risk manager → blended portfolio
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
DENSITY = 6.0 / (PI * PI)           # square-free density
GAMMA = 0.5772156649015329
KAPPA = 3.0                         # quantum coupling strength


# ============================================================
# SECTION 1 — MÖBIUS SIEVE + HARMONIC NUMBERS + F = μ*H
# ============================================================
def mobius_sieve(K: int) -> np.ndarray:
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
# SECTION 4 — BLOCH STATE PER ASSET
# ============================================================
def compute_bloch_states(F, H, K, a_param, b_param, c_param, kappa=KAPPA):
    """Compute Bloch trajectory |ψ(n)⟩ = (a|0⟩ + i·b|1⟩)/√(a²+b²)."""
    st = {k: np.zeros(K) for k in (
        'a', 'b', 'y_b', 'z_b', 'psi_imag', 'theta', 'p_alg', 'p_trans', 'Q'
    )}
    for n in range(1, K + 1):
        H_n = H[n]
        F_n = F[n]
        theta = a_param * n * n + b_param * n + c_param

        a = -H_n
        b = kappa * ALPHA * F_n * math.cos(theta)

        n2 = a * a + b * b
        if n2 > 0:
            y_b = -2.0 * a * b / n2
            z_b = (a * a - b * b) / n2
            psi_imag = b / math.sqrt(n2)
        else:
            y_b, z_b, psi_imag = 0.0, 1.0, 0.0

        idx = n - 1
        st['a'][idx] = a
        st['b'][idx] = b
        st['y_b'][idx] = y_b
        st['z_b'][idx] = z_b
        st['psi_imag'][idx] = psi_imag
        st['theta'][idx] = theta
        st['p_alg'][idx] = (1.0 + z_b) / 2.0
        st['p_trans'][idx] = (1.0 - z_b) / 2.0
        st['Q'][idx] = finite_step_central(n)
    return st


# ============================================================
# SECTION 5 — MILD SLEEVE (MC mean from quadratic_port.py)
# ============================================================
def simulate_mild_sleeve(assets, K=360, n_paths=1000, seed=42):
    """
    Exact replication of simulate_monte_carlo_portfolio from quadratic_port.py.
    The MILD sleeve is the MC mean path.
    """
    rng = np.random.default_rng(seed)
    months_per_year = 12
    names = list(assets.keys())
    n_assets = len(names)

    mu_arr = np.array([assets[n]['mu'] for n in names])
    sigma_arr = np.array([assets[n]['sigma'] for n in names])
    w = np.array([assets[n]['w'] for n in names])
    w = w / w.sum()

    drift = mu_arr / months_per_year - 0.5 * (sigma_arr ** 2) / months_per_year
    vol = sigma_arr / math.sqrt(months_per_year)

    Z = rng.standard_normal((n_paths, K, n_assets))
    log_returns = drift + vol * Z
    cum_log = np.concatenate([
        np.zeros((n_paths, 1, n_assets)),
        np.cumsum(log_returns, axis=1)
    ], axis=1)
    prices = np.exp(cum_log)

    port_paths = np.ones((n_paths, K + 1))
    for t in range(K):
        port_ret = np.einsum('j,ijk->ik', w, log_returns[:, t:t + 1, :])[:, 0]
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
        'weights': w,
        'names': names,
    }


# ============================================================
# SECTION 6 — WILD SLEEVE (Bloch-dominated, transcendental)
# ============================================================
def simulate_wild_sleeve(assets, K=360, kappa=KAPPA, vol_mult=1.5):
    """
    Wild sleeve = Bloch-dominated quantum path.

    Shock is the pure-imaginary transcendental ψ_imag, amplified when
    z_b < 0 (transcendental dominance). Volatility multiplied by
    vol_mult to make the wildness explicit.
    """
    F, mu, H = mobius_convolution_H(K + 5)
    names = list(assets.keys())
    n_assets = len(names)

    states = {}
    for name in names:
        p = assets[name]
        states[name] = compute_bloch_states(
            F, H, K, p['a'], p['b'], p['c'], kappa=kappa
        )

    shocks = np.zeros((K, n_assets))
    for j, name in enumerate(names):
        st = states[name]
        psi = st['psi_imag']
        std = np.std(psi)
        base = psi / std if std > 1e-12 else np.zeros(K)

        # Amplify when transcendental dominates (z_b < 0)
        amp = 1.0 + 1.0 * np.maximum(0.0, -st['z_b'])
        s = base * amp
        s2 = np.std(s)
        shocks[:, j] = s / s2 if s2 > 1e-12 else np.zeros(K)

    log_returns = np.zeros((K, n_assets))
    for j, name in enumerate(names):
        p = assets[name]
        log_returns[:, j] = (p['mu'] / 12
                             + (p['sigma'] * vol_mult) / math.sqrt(12) * shocks[:, j])

    w = np.array([assets[name]['w'] for name in names])
    w /= w.sum()

    port_val = np.zeros(K + 1)
    port_val[0] = 1.0
    for t in range(K):
        port_ret = float(w @ log_returns[t])
        port_val[t + 1] = port_val[t] * max(1.0 + port_ret, 0.01)

    return {
        'port_val': port_val,
        'log_returns': log_returns,
        'shocks': shocks,
        'states': states,
        'weights': w,
        'F': F, 'mu': mu, 'H': H,
    }


# ============================================================
# SECTION 7 — RISK MANAGER (blends WILD + MILD)
# ============================================================
def simulate_risk_managed(assets, K=360, kappa=KAPPA, vol_mult=1.5,
                          w_wild_base=0.60, max_wild=0.85,
                          target_vol=0.12,
                          dd_throttle_1=-0.15, dd_throttle_2=-0.25,
                          lambda_regime=0.60, lambda_trans=0.35,
                          ewma_alpha=0.10):
    """
    Risk-managed blend: w_wild(t) = w_wild_base · f_regime · f_trans · f_vol · f_dd
    """
    # Mild sleeve = MC mean path
    mild = simulate_mild_sleeve(assets, K=K, n_paths=1000, seed=42)
    mild_path = mild['mean_path']

    # Wild sleeve = Bloch-dominated quantum path
    wild = simulate_wild_sleeve(assets, K=K, kappa=kappa, vol_mult=vol_mult)
    wild_path = wild['port_val']
    states = wild['states']

    names = list(assets.keys())
    w = np.array([assets[name]['w'] for name in names])
    w /= w.sum()

    # Aggregate Bloch regime signals (base-weighted)
    z_b_agg = np.zeros(K)
    p_trans_agg = np.zeros(K)
    for j, name in enumerate(names):
        z_b_agg += w[j] * states[name]['z_b']
        p_trans_agg += w[j] * states[name]['p_trans']

    # Monthly returns
    r_mild = np.diff(mild_path) / mild_path[:-1]
    r_wild = np.diff(wild_path) / wild_path[:-1]

    # Risk-managed path
    port_val = np.zeros(K + 1)
    port_val[0] = 1.0
    w_wild_hist = np.zeros(K)
    w_mild_hist = np.zeros(K)
    f_regime_hist = np.zeros(K)
    f_trans_hist = np.zeros(K)
    f_vol_hist = np.zeros(K)
    f_dd_hist = np.zeros(K)
    dd_hist = np.zeros(K)

    running_peak = 1.0
    # EWMA of wild squared returns (variance)
    ewma_var = (0.15 ** 2) / 12.0

    for t in range(K):
        dd = port_val[t] / running_peak - 1.0
        dd_hist[t] = dd

        # Update EWMA variance with current wild return
        ewma_var = ewma_alpha * r_wild[t] ** 2 + (1.0 - ewma_alpha) * ewma_var
        realized_vol_ann = math.sqrt(ewma_var * 12.0)

        # ---- Factor 1: regime (z_b > 0 → allow wild) ----
        f_regime = 1.0 - lambda_regime * (1.0 - z_b_agg[t]) / 2.0
        f_regime = float(np.clip(f_regime, 0.30, 1.0))

        # ---- Factor 2: transcendental cap ----
        f_trans = 1.0 - lambda_trans * p_trans_agg[t]
        f_trans = float(np.clip(f_trans, 0.40, 1.0))

        # ---- Factor 3: vol targeting ----
        w_tent = w_wild_base * f_regime * f_trans
        est_vol = realized_vol_ann * w_tent
        if est_vol > target_vol and est_vol > 1e-6:
            f_vol = target_vol / est_vol
        else:
            f_vol = 1.0
        f_vol = float(np.clip(f_vol, 0.10, 1.0))

        # ---- Factor 4: drawdown breaker ----
        if dd < dd_throttle_2:
            f_dd = 0.20
        elif dd < dd_throttle_1:
            f_dd = 0.50
        else:
            f_dd = 1.0

        w_wild = w_wild_base * f_regime * f_trans * f_vol * f_dd
        w_wild = float(np.clip(w_wild, 0.0, max_wild))
        w_mild = 1.0 - w_wild

        w_wild_hist[t] = w_wild
        w_mild_hist[t] = w_mild
        f_regime_hist[t] = f_regime
        f_trans_hist[t] = f_trans
        f_vol_hist[t] = f_vol
        f_dd_hist[t] = f_dd

        port_ret = w_wild * r_wild[t] + w_mild * r_mild[t]
        port_val[t + 1] = port_val[t] * max(1.0 + port_ret, 0.01)
        running_peak = max(running_peak, port_val[t + 1])

    return {
        'port_val': port_val,
        'wild_path': wild_path,
        'mild_path': mild_path,
        'mild_mc': mild,
        'wild': wild,
        'states': states,
        'w_wild_hist': w_wild_hist,
        'w_mild_hist': w_mild_hist,
        'f_regime_hist': f_regime_hist,
        'f_trans_hist': f_trans_hist,
        'f_vol_hist': f_vol_hist,
        'f_dd_hist': f_dd_hist,
        'dd_hist': dd_hist,
        'z_b_agg': z_b_agg,
        'p_trans_agg': p_trans_agg,
        'r_wild': r_wild,
        'r_mild': r_mild,
        'time_years': np.arange(K + 1) / 12,
        'weights': w,
        'names': names,
    }


# ============================================================
# SECTION 8 — METRICS
# ============================================================
def compute_metrics(port_val):
    K = len(port_val) - 1
    years = K / 12.0
    total_ret = port_val[-1] / port_val[0] - 1.0
    cagr = (port_val[-1] / port_val[0]) ** (1.0 / years) - 1.0 if years > 0 else 0.0

    rets = np.diff(port_val) / port_val[:-1]
    vol = np.std(rets) * math.sqrt(12.0) if len(rets) > 1 else 0.0
    sharpe = (cagr - 0.035) / vol if vol > 1e-12 else 0.0

    peak = np.maximum.accumulate(port_val)
    dd = (port_val - peak) / peak
    max_dd = dd.min() if len(dd) > 0 else 0.0

    downside = rets[rets < 0]
    downside_vol = (np.std(downside) * math.sqrt(12.0)
                    if len(downside) > 1 else vol)
    sortino = (cagr - 0.035) / downside_vol if downside_vol > 1e-12 else 0.0
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    return {
        'total_return': total_ret, 'cagr': cagr, 'vol': vol,
        'sharpe': sharpe, 'sortino': sortino, 'calmar': calmar,
        'max_dd': max_dd, 'final_value': port_val[-1],
    }


def rolling_sharpe(rets, window=12, rf_annual=0.035):
    rf_m = rf_annual / 12.0
    out = np.full(len(rets), np.nan)
    for i in range(window, len(rets) + 1):
        r = rets[i - window:i]
        m = np.mean(r)
        s = np.std(r)
        if s > 1e-12:
            out[i - 1] = (m - rf_m) / s * math.sqrt(12.0)
    return out


def rolling_vol(rets, window=12):
    out = np.full(len(rets), np.nan)
    for i in range(window, len(rets) + 1):
        r = rets[i - window:i]
        out[i - 1] = np.std(r) * math.sqrt(12.0)
    return out


# ============================================================
# SECTION 9 — VISUALIZATION
# ============================================================
def visualize(res, K):
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.38)

    ty = res['time_years']
    r_wild = res['r_wild']
    r_mild = res['r_mild']
    r_port = np.diff(res['port_val']) / res['port_val'][:-1]

    # ---- (1) Bloch sphere — wild trajectories ----
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    xb = np.outer(np.cos(u), np.sin(v))
    yb = np.outer(np.sin(u), np.sin(v))
    zb = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(xb, yb, zb, color='lightgray', alpha=0.20, lw=0.5)

    selected = ['US Large Growth', 'US Bonds', 'Gold']
    colors_sel = ['#e74c3c', '#3498db', '#f1c40f']
    k_show = min(60, K)
    for name, color in zip(selected, colors_sel):
        st = res['states'][name]
        ax.plot(np.zeros(k_show), st['y_b'][:k_show], st['z_b'][:k_show],
                color=color, lw=1.3, alpha=0.75, label=name)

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
    ax.set_title('(1) Bloch sphere · WILD trajectories\n'
                 'pure imaginary transcendental paths', fontsize=9)
    ax.legend(fontsize=6, loc='upper left')
    ax.set_box_aspect((1, 1, 1))

    # ---- (2) Sleeve paths ----
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(ty, res['wild_path'], color='#e74c3c', lw=1.6,
            alpha=0.85, label='WILD (Bloch)')
    ax.plot(ty, res['mild_path'], color='#16a085', lw=1.8,
            label='MILD (MC mean)')
    ax.plot(ty, res['port_val'], color='#2c3e50', lw=2.4,
            label='Risk-managed')
    ax.fill_between(ty, res['mild_mc']['p5'], res['mild_mc']['p95'],
                    color='#16a085', alpha=0.10, label='MC 5-95%')
    ax.set_xlabel('Years'); ax.set_ylabel('Portfolio value')
    ax.set_title('(2) Sleeve paths · WILD vs MILD vs blend', fontsize=9)
    ax.set_yscale('log'); ax.grid(alpha=0.3); ax.legend(fontsize=7)

    # ---- (3) Exposure + regime signals ----
    ax = fig.add_subplot(gs[0, 2])
    ax.stackplot(ty[1:], res['w_mild_hist'], res['w_wild_hist'],
                 colors=['#16a085', '#e74c3c'], alpha=0.65,
                 labels=['w_mild', 'w_wild'])
    ax.set_ylim(0, 1)
    ax.set_xlabel('Years'); ax.set_ylabel('Allocation')
    ax.set_title('(3) Exposure · w_wild throttled by risk manager',
                 fontsize=9)
    ax.grid(alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(ty[1:], res['z_b_agg'], color='#8e44ad', lw=1.0,
             alpha=0.8, label='z_b_agg')
    ax2.axhline(0, color='k', lw=0.4)
    ax2.set_ylabel('z_b_agg (regime)', color='#8e44ad')
    ax2.set_ylim(-1.1, 1.1)
    ax2.legend(fontsize=7, loc='upper right')

    # ---- (4) Factor decomposition ----
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(ty[1:], res['f_regime_hist'], color='#8e44ad', lw=1.2,
            label='f_regime (z_b)')
    ax.plot(ty[1:], res['f_trans_hist'], color='#e67e22', lw=1.2,
            label='f_trans (P_trans cap)')
    ax.plot(ty[1:], res['f_vol_hist'], color='#2980b9', lw=1.2,
            label='f_vol (vol target)')
    ax.plot(ty[1:], res['f_dd_hist'], color='#c0392b', lw=1.2,
            label='f_dd (DD breaker)')
    ax.axhline(1.0, color='k', ls=':', lw=0.6)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel('Years'); ax.set_ylabel('Factor value')
    ax.set_title('(4) Risk manager factors', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7, ncol=2)

    # ---- (5) Rolling volatility ----
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(ty[1:], rolling_vol(r_wild), color='#e74c3c', lw=1.2,
            alpha=0.8, label='WILD')
    ax.plot(ty[1:], rolling_vol(r_mild), color='#16a085', lw=1.4,
            label='MILD')
    ax.plot(ty[1:], rolling_vol(r_port), color='#2c3e50', lw=1.6,
            label='Risk-managed')
    ax.axhline(0.12, color='k', ls='--', lw=1.0, alpha=0.6,
               label='target_vol = 12%')
    ax.set_xlabel('Years'); ax.set_ylabel('Rolling 12M volatility')
    ax.set_title('(5) Volatility · vol targeting in action', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7)

    # ---- (6) Underwater / drawdown ----
    ax = fig.add_subplot(gs[1, 2])
    for arr, label, color, ls in [
        (res['wild_path'], 'WILD', '#e74c3c', '-'),
        (res['mild_path'], 'MILD', '#16a085', '-'),
        (res['port_val'], 'Risk-managed', '#2c3e50', '-'),
    ]:
        peak = np.maximum.accumulate(arr)
        dd = (arr - peak) / peak * 100.0
        ax.plot(ty, dd, color=color, ls=ls, lw=1.4, label=label)
    ax.axhline(-15, color='orange', ls=':', lw=1.0,
               label='DD breaker 1')
    ax.axhline(-25, color='red', ls=':', lw=1.0,
               label='DD breaker 2')
    ax.set_xlabel('Years'); ax.set_ylabel('Drawdown (%)')
    ax.set_title('(6) Underwater curve', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7)

    # ---- (7) Risk metrics bar chart ----
    ax = fig.add_subplot(gs[2, 0])
    m_wild = compute_metrics(res['wild_path'])
    m_mild = compute_metrics(res['mild_path'])
    m_port = compute_metrics(res['port_val'])

    keys = ['sharpe', 'sortino', 'calmar']
    labels = ['Sharpe', 'Sortino', 'Calmar']
    x = np.arange(len(keys))
    width = 0.26
    ax.bar(x - width, [m_wild[k] for k in keys], width,
           color='#e74c3c', label='WILD')
    ax.bar(x,        [m_mild[k] for k in keys], width,
           color='#16a085', label='MILD')
    ax.bar(x + width,[m_port[k] for k in keys], width,
           color='#2c3e50', label='Risk-managed')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('Ratio')
    ax.set_title('(7) Risk-adjusted ratios', fontsize=9)
    ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=7)

    # ---- (8) Rolling Sharpe ----
    ax = fig.add_subplot(gs[2, 1])
    ax.plot(ty[1:], rolling_sharpe(r_wild), color='#e74c3c',
            lw=1.1, alpha=0.8, label='WILD')
    ax.plot(ty[1:], rolling_sharpe(r_mild), color='#16a085',
            lw=1.2, label='MILD')
    ax.plot(ty[1:], rolling_sharpe(r_port), color='#2c3e50',
            lw=1.5, label='Risk-managed')
    ax.axhline(0, color='k', ls=':', lw=0.6)
    ax.set_xlabel('Years'); ax.set_ylabel('Rolling 12M Sharpe')
    ax.set_title('(8) Rolling Sharpe ratio', fontsize=9)
    ax.grid(alpha=0.3); ax.legend(fontsize=7)

    # ---- (9) Return distribution ----
    ax = fig.add_subplot(gs[2, 2])
    ax.hist(r_wild * 100, bins=40, alpha=0.45,
            color='#e74c3c', label='WILD', density=True)
    ax.hist(r_mild * 100, bins=40, alpha=0.55,
            color='#16a085', label='MILD', density=True)
    ax.hist(r_port * 100, bins=40, alpha=0.55,
            color='#2c3e50', label='Risk-managed', density=True)
    ax.axvline(0, color='k', ls=':', lw=0.6)
    ax.set_xlabel('Monthly return (%)'); ax.set_ylabel('Density')
    ax.set_title('(9) Return distribution', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.suptitle(
        f"Risk-Managed Quantum Quadratic Portfolio · WILD=Bloch · MILD=MC mean · "
        f"α={ALPHA:.4f} · κ={KAPPA:.1f}",
        fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('risk_managed_quantum_port.png', dpi=120,
                bbox_inches='tight')
    plt.show()


# ============================================================
# SECTION 10 — MAIN
# ============================================================
def main():
    K = 360
    print("=" * 78)
    print("RISK-MANAGED QUANTUM QUADRATIC PORTFOLIO")
    print(f"Horizon: {K} months ({K // 12} years)")
    print(f"α = 1/(π−e) = {ALPHA:.6f},  κ = {KAPPA:.1f}")
    print("=" * 78)
    print()
    print("Sleeves:")
    print("  WILD = Bloch-dominated (transcendental ψ_imag, F=μ*H, chirp θ)")
    print("  MILD = MC mean path from quadratic_port.py (classical)")
    print()

    t0 = time.time()
    res = simulate_risk_managed(ASSETS, K=K)
    t_rm = time.time() - t0
    print(f"Risk-managed simulation:   {t_rm:.3f} s")
    print()

    m_wild = compute_metrics(res['wild_path'])
    m_mild = compute_metrics(res['mild_path'])
    m_port = compute_metrics(res['port_val'])

    # ---- Comparison table ----
    print("--- Sleeve Performance Comparison (30 years) ---")
    print(f"{'Metric':<22} {'WILD':>12} {'MILD':>12} {'Risk-mgd':>12}")
    print("-" * 62)
    for key in ['cagr', 'vol', 'sharpe', 'sortino', 'calmar',
                'max_dd', 'total_return', 'final_value']:
        fmt = {
            'cagr': '{:.2%}', 'vol': '{:.2%}',
            'sharpe': '{:.3f}', 'sortino': '{:.3f}', 'calmar': '{:.3f}',
            'max_dd': '{:.2%}', 'total_return': '{:.2%}',
            'final_value': '{:.4f}',
        }[key]
        print(f"{key:<22} {fmt.format(m_wild[key]):>12} "
              f"{fmt.format(m_mild[key]):>12} "
              f"{fmt.format(m_port[key]):>12}")
    print()

    # ---- Exposure statistics ----
    ww = res['w_wild_hist']
    print("--- Exposure (w_wild) statistics ---")
    print(f"  mean   = {ww.mean():.4f}")
    print(f"  min    = {ww.min():.4f}")
    print(f"  max    = {ww.max():.4f}")
    print(f"  median = {np.median(ww):.4f}")
    print()

    # ---- Factor statistics ----
    print("--- Risk-manager factor statistics ---")
    for name, arr in [
        ('f_regime (z_b)', res['f_regime_hist']),
        ('f_trans  (P_trans)', res['f_trans_hist']),
        ('f_vol    (vol target)', res['f_vol_hist']),
        ('f_dd     (DD breaker)', res['f_dd_hist']),
    ]:
        print(f"  {name:<22} mean={arr.mean():.3f} "
              f"min={arr.min():.3f} max={arr.max():.3f}")
    print()

    # ---- Regime statistics ----
    z_agg = res['z_b_agg']
    p_agg = res['p_trans_agg']
    frac_alg = (z_agg > 0).mean()
    frac_trans = (z_agg < 0).mean()
    print("--- Bloch regime breakdown (aggregate) ---")
    print(f"  z_b > 0 (algebraic / data-confidence): {frac_alg:.1%}")
    print(f"  z_b < 0 (transcendental / phase):      {frac_trans:.1%}")
    print(f"  z_b_agg  mean={z_agg.mean():+.4f}  "
          f"min={z_agg.min():+.4f}  max={z_agg.max():+.4f}")
    print(f"  P_trans  mean={p_agg.mean():.4f}  "
          f"min={p_agg.min():.4f}  max={p_agg.max():.4f}")
    print()

    # ---- DD breaker activations ----
    dd_active_1 = int((res['f_dd_hist'] < 0.99).sum())
    dd_active_2 = int((res['f_dd_hist'] < 0.30).sum())
    print("--- Drawdown circuit breaker ---")
    print(f"  months with f_dd < 1.0 : {dd_active_1}  ({dd_active_1 / K:.1%})")
    print(f"  months with f_dd = 0.2 : {dd_active_2}  ({dd_active_2 / K:.1%})")
    print()

    # ---- π-recovery ----
    x_star = min(range(1, 20),
                 key=lambda n: abs(finite_step_central(n) - PI))
    print(f"π-recovery: n*={x_star}, Q(n*)={finite_step_central(x_star):.8f}, "
          f"|Q−π|={abs(finite_step_central(x_star) - PI):.2e}")
    print()

    # ---- Final diagnostics ----
    print("=" * 78)
    print("FINAL DIAGNOSTICS — 30-YEAR HORIZON")
    print("=" * 78)
    print(f"WILD  final value:         ${res['wild_path'][-1]:.4f}")
    print(f"MILD  final value:         ${res['mild_path'][-1]:.4f}")
    print(f"Risk-managed final value:  ${res['port_val'][-1]:.4f}")
    print()
    print(f"WILD  CAGR:                {m_wild['cagr'] * 100:.2f}%")
    print(f"MILD  CAGR:                {m_mild['cagr'] * 100:.2f}%")
    print(f"Risk-managed CAGR:         {m_port['cagr'] * 100:.2f}%")
    print()
    print(f"WILD  Vol:                 {m_wild['vol'] * 100:.2f}%")
    print(f"MILD  Vol:                 {m_mild['vol'] * 100:.2f}%")
    print(f"Risk-managed Vol:          {m_port['vol'] * 100:.2f}%")
    print()
    print(f"WILD  Max DD:              {m_wild['max_dd'] * 100:.2f}%")
    print(f"MILD  Max DD:              {m_mild['max_dd'] * 100:.2f}%")
    print(f"Risk-managed Max DD:       {m_port['max_dd'] * 100:.2f}%")
    print()
    print(f"WILD  Sharpe:              {m_wild['sharpe']:.3f}")
    print(f"MILD  Sharpe:              {m_mild['sharpe']:.3f}")
    print(f"Risk-managed Sharpe:       {m_port['sharpe']:.3f}")
    print()
    print(f"WILD  Sortino:             {m_wild['sortino']:.3f}")
    print(f"MILD  Sortino:             {m_mild['sortino']:.3f}")
    print(f"Risk-managed Sortino:      {m_port['sortino']:.3f}")
    print()
    print(f"WILD  Calmar:              {m_wild['calmar']:.3f}")
    print(f"MILD  Calmar:              {m_mild['calmar']:.3f}")
    print(f"Risk-managed Calmar:       {m_port['calmar']:.3f}")
    print()
    print(f"Square-free density 6/π²:  {DENSITY:.8f}")
    print(f"α = 1/(π−e):               {ALPHA:.8f}")
    print(f"κ (quantum coupling):      {KAPPA:.2f}")
    print("=" * 78)

    visualize(res, K)
    print("Done.")


if __name__ == "__main__":
    main()