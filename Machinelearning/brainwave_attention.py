#!/usr/bin/env python3
"""
brainwave_attention.py
======================

Brainwave-like attention mechanism built on the elliptic Möbius gate.

Attention map
-------------
    observation O(t)         →  input signal
      → μ channel   (cosine / algebraic)     "query"  Q = Re(analytic)
      → τ channel   (sine  / transcendental) "key"    K = Im(analytic)
      → envelope    |ζ|²                     "attention logits"
      → middle band t ∈ [T/4, 3T/4]          "context window"
      → weights     softmax(envelope · mask) "attention weights"
      → context     Σ weights · (μ + τ)      "output"

Mapping to the two parents
--------------------------
AC_DC_elliptic_mobius_tau_muon_spectral_decomp.py
    |ζ|²        → attention logits
    μ / τ       → Q / K projection (algebraic vs transcendental)
    middle band → context window (only here is attention active)
    ρ_elec(t)   → attention strength (the "weights" carried by the band)
    peaks(L)    → attention heads (discrete resonance keys)
    E(t)        → attention drive (AC field drives the readout)

RSI_nat.tex  (bias-floor paper)
    observation    = direct observation, b ≡ 0, SNR_direct = ‖O‖²/σ_m²
    attention      = medium, adds bias b_attn
    envelope       = "how loud" the medium speaks — peaks get more weight
    middle band    = context window — the only allowed range of lookup
    softmax sat    = attention collapse (bias floor analog)
    re-anchor      = refresh attention with a fresh observation

Brainwave analogy
-----------------
    μ peaks (blue)      →  alpha-band resonances
    τ peaks (red)       →  theta / delta resonances
    middle band         →  "task-active" brain window
    attention envelope  →  how strongly each resonance is recruited
    context output      →  current "thought" (weighted combination)
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ---- parent module (spectral) ----
from AC_DC_elliptic_mobius_tau_muon_spectral_decomp import (
    SpectralDensityMobius,
    PI, E, ALPHA, A_STEP, DENSITY,
)

# ---- parent module (finite-step grid) ----
try:
    from suisse_N_body import A_of_n, grid_points
except ImportError:
    def A_of_n(n):
        return 10.0 * (1.0 / (PI - E)) * math.sin(math.radians(n * n))
    def grid_points(n_max=8):
        return np.array([[A_of_n(n), A_of_n(n + 1)]
                         for n in range(1, n_max + 1)])


# ============================================================
#  Analytic signal  (μ / τ split for an arbitrary observation)
# ============================================================
def analytic_signal(signal: np.ndarray) -> np.ndarray:
    """Hilbert transform via FFT."""
    N = len(signal)
    W = np.fft.fft(signal)
    h = np.zeros(N, dtype=complex)
    h[0] = 1.0
    if N % 2 == 0:
        h[N // 2] = 1.0
    h[1:N // 2] = 2.0
    return np.fft.ifft(W * h)


def mu_tau_split(signal: np.ndarray):
    """μ = algebraic (Re of analytic); τ = transcendental (Im)."""
    z = analytic_signal(signal)
    return z.real, z.imag, np.abs(z) ** 2


# ============================================================
#  Attention on the elliptic Möbius gate
# ============================================================
class BrainwaveAttention:
    """
    Brainwave-like attention mechanism.

    Given an observation O(t), it produces:
        - μ (Q) and τ (K) channel projections via analytic signal
        - envelope = |ζ|² = attention logits
        - middle band = context window [T/4, 3T/4]
        - attention weights = softmax(envelope · window)
        - context = weighted sum of (μ + τ)
    """

    def __init__(self,
                 est: SpectralDensityMobius,
                 temperature: float = 1.0):
        self.est = est
        self.T = est.T
        self.N = est.N_samples
        self.t = est.t
        self.temperature = float(temperature)

        # ---- middle band = context window ----
        self.mid_mask = (
            (self.t > 0.25 * self.T) & (self.t < 0.75 * self.T)
        ).astype(float)

    # --------------------------------------------------------
    #  Attending to a single observation
    # --------------------------------------------------------
    def attend(self, observation: np.ndarray,
               window: np.ndarray | None = None) -> dict:
        """
        Compute attention over an observation.

        observation : np.ndarray of length N
            The input signal O(t).
        window : np.ndarray, optional
            Attention mask.  Default = middle band.

        Returns a dict with Q, K, envelope, weights, context.
        """
        obs = np.asarray(observation, dtype=float).ravel()
        if obs.size != self.N:
            raise ValueError(f"expected length {self.N}, got {obs.size}")

        # ---- 1.  μ / τ split  (Q / K projections) ----
        Q, K, envelope = mu_tau_split(obs)

        # ---- 2.  context window  (middle band by default) ----
        if window is None:
            window = self.mid_mask
        W = np.asarray(window, dtype=float) * self.mid_mask

        # ---- 3.  attention logits  ----
        logits = envelope * W
        if logits.max() > 0:
            logits = logits / (logits.max() + 1e-12)

        # ---- 4.  attention weights  (softmax with temperature) ----
        scaled = logits / max(self.temperature, 1e-6)
        ex = np.exp(scaled - np.max(scaled))
        weights = ex / (ex.sum() + 1e-12) * W
        # renormalise after mask
        if weights.sum() > 0:
            weights = weights / weights.sum()

        # ---- 5.  context  (weighted combination of μ + τ) ----
        context_mu  = float(np.sum(weights * Q))
        context_tau = float(np.sum(weights * K))
        context = context_mu + context_tau

        # ---- 6.  effective attention mask support ----
        support = np.where(weights > 1e-4)[0]
        if support.size == 0:
            sup_t = (0.0, 0.0)
        else:
            sup_t = (float(self.t[support[0]]),
                     float(self.t[support[-1]]))

        return {
            'Q': Q,
            'K': K,
            'envelope': envelope,
            'logits': logits,
            'window': W,
            'weights': weights,
            'context': context,
            'context_mu': context_mu,
            'context_tau': context_tau,
            'support': sup_t,
            'support_size': int(support.size),
        }

    # --------------------------------------------------------
    #  Attending to the gate's own ζ(t)  (built-in observation)
    # --------------------------------------------------------
    def attend_self(self) -> dict:
        """Attend to the gate's own ζ(t) amplitude signal."""
        # use |ζ(t)|² as the observation (a "sound wave")
        return self.attend(self.est.power)


# ============================================================
#  Multi-head attention  (multiple spectral peaks)
# ============================================================
class BrainwaveMultiHeadAttention(BrainwaveAttention):
    """
    Multi-head attention over the spectral peaks.

    Each head = one peak  →  its own envelope neighbourhood.
    Attention weight of a head = its peak power × softmax(mask).
    """

    def attend_heads(self, observation: np.ndarray,
                     window: np.ndarray | None = None) -> dict:
        base = self.attend(observation, window)

        if self.est.spec_f.size == 0:
            return {**base, 'heads': []}

        heads = []
        peak_idx = self.est.peak_idx
        for h, pk in enumerate(peak_idx):
            # each head is a Gaussian window centred at the peak
            if pk >= self.N:
                continue
            t_pk = self.t[pk]
            sigma = max(self.T / 20.0, 1e-3)
            head_window = np.exp(-0.5 * ((self.t - t_pk) / sigma) ** 2)

            head_result = self.attend(observation, head_window)
            head_result['head_index'] = h
            head_result['peak_t'] = float(t_pk)
            head_result['peak_f'] = float(self.est.spec_f[h])
            head_result['peak_channel'] = str(self.est.spec_channel[h])
            head_result['peak_power'] = float(self.est.spec_P[h])
            heads.append(head_result)

        # global context = average of all head contexts (weighted by peak power)
        if heads:
            powers = np.array([h['peak_power'] for h in heads])
            weights = powers / (powers.sum() + 1e-12)
            global_context = sum(w * h['context']
                                 for w, h in zip(weights, heads))
            global_context_mu = sum(w * h['context_mu']
                                    for w, h in zip(weights, heads))
            global_context_tau = sum(w * h['context_tau']
                                     for w, h in zip(weights, heads))
        else:
            global_context = base['context']
            global_context_mu = base['context_mu']
            global_context_tau = base['context_tau']

        return {
            **base,
            'heads': heads,
            'global_context': float(global_context),
            'global_context_mu': float(global_context_mu),
            'global_context_tau': float(global_context_tau),
        }


# ============================================================
#  Attention map onto the finite-step grid
# ============================================================
def attention_to_grid(attn_result: dict,
                      n_anchor: float = 4.0) -> dict:
    """
    Map attention context → (x, y) on the finite-step grid.

    The head/context strength determines offset from g_4:
        strong context → close to g_4 (π-recovery)
        weak   context → offset toward higher n
    """
    total_envelope = float(np.sum(attn_result['envelope']))
    weight_support = attn_result['support_size']
    context_strength = abs(attn_result['context']) / (
        abs(attn_result['context_mu']) +
        abs(attn_result['context_tau']) + 1e-12
    )
    # context_strength ∈ [0, 1]; 1 = perfectly coherent μ/τ balance

    n_eff = n_anchor + (1.0 - context_strength) * 2.0
    n_eff = float(np.clip(n_eff, 1.0, 8.0))

    x = A_of_n(n_eff)
    y = A_of_n(n_eff + 1)
    g4 = (A_of_n(4), A_of_n(5))
    dist = math.hypot(x - g4[0], y - g4[1])

    return {
        'n_eff': n_eff,
        'grid_xy': (float(x), float(y)),
        'distance_to_g4': float(dist),
        'context_strength': float(context_strength),
        'total_envelope': float(total_envelope),
        'weight_support': weight_support,
    }


# ============================================================
#  Report
# ============================================================
def print_attention_report(attn_result: dict, grid_result: dict) -> None:
    print("=" * 78)
    print("Brainwave attention  ·  observation → μ/τ → context")
    print("=" * 78)
    print(f"  support size            = {attn_result['support_size']}")
    print(f"  support interval        = "
          f"[{attn_result['support'][0]:.4f}, "
          f"{attn_result['support'][1]:.4f}]")
    print()
    print(f"  context        (μ + τ)  = {attn_result['context']:+.6f}")
    print(f"  context μ               = {attn_result['context_mu']:+.6f}")
    print(f"  context τ               = {attn_result['context_tau']:+.6f}")
    print(f"  weights max             = "
          f"{float(np.max(attn_result['weights'])):.6f}")
    print(f"  weights sum             = "
          f"{float(np.sum(attn_result['weights'])):.6f}")
    print()
    print(f"  context strength        = "
          f"{grid_result['context_strength']:.4f}  "
          f"(1 = perfect μ/τ balance)")
    print(f"  n_eff                   = {grid_result['n_eff']:.4f}")
    print(f"  grid (x, y)             = "
          f"({grid_result['grid_xy'][0]:.4f}, "
          f"{grid_result['grid_xy'][1]:.4f})")
    print(f"  distance to g_4         = "
          f"{grid_result['distance_to_g4']:.4f}")
    print()


def print_heads_report(result: dict) -> None:
    heads = result.get('heads', [])
    if not heads:
        print("(no heads)")
        return
    print("=" * 78)
    print(f"Multi-head attention  ·  {len(heads)} heads")
    print("=" * 78)
    print(f"  {'h':>2s}  {'f_peak':>10s}  {'ch':>5s}  "
          f"{'P_peak':>10s}  {'ctx μ':>10s}  "
          f"{'ctx τ':>10s}  {'ctx':>10s}")
    print("  " + "-" * 70)
    for h in heads[:12]:
        print(f"  {h['head_index']:>2d}  "
              f"{h['peak_f']:>10.4f}  "
              f"{h['peak_channel']:>5s}  "
              f"{h['peak_power']:>10.3e}  "
              f"{h['context_mu']:>+10.4f}  "
              f"{h['context_tau']:>+10.4f}  "
              f"{h['context']:>+10.4f}")
    if len(heads) > 12:
        print(f"  ... ({len(heads) - 12} more heads)")
    print()
    print(f"  global context μ        = "
          f"{result['global_context_mu']:+.6f}")
    print(f"  global context τ        = "
          f"{result['global_context_tau']:+.6f}")
    print(f"  global context          = "
          f"{result['global_context']:+.6f}")
    print()


# ============================================================
#  Visualize
# ============================================================
def visualize(attn_result: dict, heads_result: dict,
              grid_result: dict, est: SpectralDensityMobius) -> None:

    fig = plt.figure(figsize=(18, 11))
    gs = GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.30)
    T = est.T
    t = est.t

    # ---- (a) Q / K projections and envelope ----
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(t, attn_result['Q'], color="#3498db", lw=1.0,
            label="Q = μ  (cosine / algebraic)")
    ax.plot(t, attn_result['K'], color="#e74c3c", lw=1.0,
            label="K = τ  (sine / transcendental)")
    ax.axvspan(0.25 * T, 0.75 * T, color="yellow", alpha=0.12,
               label="context window  [T/4, 3T/4]")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("t")
    ax.set_ylabel("amplitude")
    ax.set_title("(a) Q = μ,  K = τ  ·  observation decomposition")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    # ---- (b) envelope and attention weights ----
    ax = fig.add_subplot(gs[0, 1])
    ax.fill_between(t, 0, attn_result['envelope'],
                    color="#95a5a6", alpha=0.5,
                    label="envelope |ζ|²  (logits)")
    ax.plot(t, attn_result['weights'] * attn_result['envelope'].max(),
            color="#e74c3c", lw=1.6,
            label="attention weights (softmax)")
    ax.axvspan(0.25 * T, 0.75 * T, color="yellow", alpha=0.10)
    ax.set_xlabel("t")
    ax.set_ylabel("amplitude / weight")
    ax.set_title("(b) Attention over observation\n"
                 "weights = softmax(envelope · mask)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    # ---- (c) attention weights as a heatmap ----
    ax = fig.add_subplot(gs[0, 2])
    w = attn_result['weights'].reshape(1, -1)
    im = ax.imshow(w, aspect='auto', cmap='hot',
                   extent=[0, T, 0, 1])
    ax.set_yticks([])
    ax.set_xlabel("t")
    ax.set_title("(c) Attention weights (1-D map)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="weight")
    ax.axvline(0.25 * T, color="cyan", ls="--", lw=0.8)
    ax.axvline(0.75 * T, color="cyan", ls="--", lw=0.8)

    # ---- (d) multi-head attention ----
    ax = fig.add_subplot(gs[1, 0])
    heads = heads_result.get('heads', [])
    if heads:
        for h in heads[:15]:
            t_pk = h['peak_t']
            f_pk = h['peak_f']
            ch = h['peak_channel']
            power = h['peak_power']
            ctx = h['context']
            color = "#e74c3c" if ch == "tau" else "#3498db"
            marker = "s" if ch == "tau" else "o"
            ax.scatter([t_pk], [f_pk], s=80 + 30 * min(abs(ctx) * 5, 3),
                       color=color, marker=marker,
                       edgecolor='k', linewidth=0.7,
                       zorder=5, alpha=0.85)
            ax.text(t_pk, f_pk, f"  {h['head_index']}",
                    fontsize=7, color="#2c3e50", va='center')
        ax.set_yscale('log')
    ax.set_xlabel("t_peak")
    ax.set_ylabel("frequency f_peak  (log)")
    ax.set_title("(d) Multi-head attention\n"
                 "each peak = one head  ·  blue=μ, red=τ")
    ax.grid(alpha=0.3, which="both")

    # ---- (e) per-head context μ / τ ----
    ax = fig.add_subplot(gs[1, 1])
    if heads:
        idx = np.arange(len(heads))
        mu_vals = np.array([h['context_mu'] for h in heads])
        tau_vals = np.array([h['context_tau'] for h in heads])
        w = 0.35
        ax.bar(idx - w / 2, mu_vals, w, color="#3498db",
               edgecolor='k', label="context μ")
        ax.bar(idx + w / 2, tau_vals, w, color="#e74c3c",
               edgecolor='k', label="context τ")
        ax.axhline(0, color="k", lw=0.4)
        ax.set_xlabel("head index")
        ax.set_ylabel("context value")
        ax.set_title("(e) Per-head context  ·  μ vs τ contribution")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3, axis="y")

    # ---- (f) grid position  ·  distance from g_4 ----
    ax = fig.add_subplot(gs[1, 2])
    n_vals = np.linspace(1, 8, 100)
    ax.plot([A_of_n(n) for n in n_vals],
            [A_of_n(n + 1) for n in n_vals],
            'k-', lw=0.8, alpha=0.5, label='finite-step grid')
    g4_x, g4_y = A_of_n(4), A_of_n(5)
    ax.scatter([g4_x], [g4_y], s=400, marker='*',
               color='#e74c3c', edgecolor='k', linewidth=1.5,
               zorder=10, label='g_4  (π-recovery)')

    x, y = grid_result['grid_xy']
    ax.scatter([x], [y], s=220, marker='P',
               color='#f1c40f', edgecolor='k', linewidth=1.2,
               zorder=12,
               label=f"current attention\n"
                     f"(n_eff={grid_result['n_eff']:.2f})")
    ax.set_xlabel('x = A(n_eff)')
    ax.set_ylabel('y = A(n_eff + 1)')
    ax.set_title("(f) Attention → grid position\n"
                 f"distance to g_4 = "
                 f"{grid_result['distance_to_g4']:.3f}")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    plt.suptitle(
        f"Brainwave attention  ·  μ/τ decomposition  ·  "
        f"middle band = context window  ·  "
        f"α = {ALPHA:.4f}",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Brainwave attention  ·  observation → μ/τ → weights → context")
    print("=" * 78)
    print(f"  α = 1/(π − e)         = {ALPHA:.6f}")
    print(f"  A_STEP = α/0.3628     = {A_STEP:.6f}")
    print(f"  |Δ_c A(4) − π|        = "
          f"{abs(0.5 * (A_of_n(5) - A_of_n(3)) - PI):.2e}")
    print()

    # ---- build the spectral gate ----
    est = SpectralDensityMobius(
        K=20, J_C=1.0, omega=1.0,
        N_samples=512, smooth=True)
    print(f"  gate period            = {est.T:.6f}")
    print(f"  gate samples           = {est.N_samples}")
    print(f"  arc-length peaks       = {est.peak_idx.size}")
    print(f"    μ peaks              = {est.muon_idx.size}")
    print(f"    τ peaks              = {est.tau_idx.size}")
    print()

    # ---- attention on the gate's own |ζ|² ----
    attn = BrainwaveMultiHeadAttention(est, temperature=1.0)
    result = attn.attend_heads(est.power)

    grid = attention_to_grid(result)
    print_attention_report(result, grid)
    print_heads_report(result)

    # ---- attention on a "fresh observation" ----
    print("=" * 78)
    print("Fresh observation  ·  re-anchoring test")
    print("=" * 78)
    rng = np.random.default_rng(42)
    # simulate a fresh observation = gate signal + small noise
    fresh = est.power + 0.02 * rng.standard_normal(est.N_samples)
    result_fresh = attn.attend_heads(fresh)
    grid_fresh = attention_to_grid(result_fresh)
    print(f"  gate-observed context        = "
          f"{result['context']:+.6f}")
    print(f"  fresh-observed context       = "
          f"{result_fresh['context']:+.6f}")
    print(f"  gate-observed global context = "
          f"{result['global_context']:+.6f}")
    print(f"  fresh global context         = "
          f"{result_fresh['global_context']:+.6f}")
    print(f"  gate-observed  → g_4 dist    = "
          f"{grid['distance_to_g4']:.4f}")
    print(f"  fresh-observed → g_4 dist    = "
          f"{grid_fresh['distance_to_g4']:.4f}")
    print()

    # ---- attention masks test ----
    print("=" * 78)
    print("Context window test  ·  shifting the attention mask")
    print("=" * 78)
    print(f"  {'window':>20s}  {'context':>12s}  {'support':>8s}")
    print("  " + "-" * 46)
    windows = [
        ("full",        np.ones(est.N_samples)),
        ("middle band", (est.t > 0.25 * est.T) &
                        (est.t < 0.75 * est.T)),
        ("first half",  (est.t < 0.5 * est.T).astype(float)),
        ("second half", (est.t > 0.5 * est.T).astype(float)),
    ]
    for label, w in windows:
        r = attn.attend(est.power, window=np.asarray(w, dtype=float))
        print(f"  {label:>20s}  {r['context']:>+12.6f}  "
              f"{r['support_size']:>8d}")
    print()

    # ---- visualize ----
    print("Generating visualization ...")
    visualize(result, result, grid, est)


if __name__ == "__main__":
    demo()