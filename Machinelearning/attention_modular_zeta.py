#!/usr/bin/env python3
"""
self_dual_ec_attention.py
=========================

Two-head attention with query q = 1/2 (the self-dual point).

    Head §7 (Figure 7 · self-duality · mobius_basel.tex §7)
        Keys:   self-dual diagonal x_i = exp(α_i)
        Values: |Q(x_i)| at the diagonal
        Score:  balance(i) · alignment(i, q=1/2)

    Head §8 (Figure 8 · modular EC · mobius_basel.tex §8)
        Factorization: A_8 = A_ζ · A_Φ
            A_ζ  — trivial square-free content  (keys = p^{−1/2})
            A_Φ  — EC perturbation              (keys = a_p p^{−1/2})

    Combined:
        A(q) = A_7(q) · A_8(q)          multiplicative factorization
        L(E, s) = ζ(s) · Φ_E(s)          (attention analog)

    Threshold:
        Re(A) crosses 1/2 → self-dual activation
        s_{k+1} = s_k + α(1/2 − s_k)     iterative pull to the query

Usage
-----
    python self_dual_ec_attention.py
    python self_dual_ec_attention.py --K 32 --n-primes 64 --seed 7
"""

from __future__ import annotations
import argparse
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
#  Constants  (from complete_planes_spectral_sum.py / mobius_basel.tex)
# ============================================================
ALPHA_MIN = 0.3628
ALPHA_MAX = 1.0 / (math.pi - math.e)        # ≈ 2.362338
PI        = math.pi
E         = math.e


# ============================================================
#  Primes & softmax helpers
# ============================================================
def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    q = 3
    while q * q <= n:
        if n % q == 0:
            return False
        q += 2
    return True


def first_primes(n: int) -> List[int]:
    out, k = [], 2
    while len(out) < n:
        if _is_prime(k):
            out.append(k)
        k += 1
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / (e.sum() + 1e-12)


# ============================================================
#  Head §7  ·  self-duality  (Q = P)
# ============================================================
def two_point_diagonal(x: float) -> Tuple[float, float]:
    """Q = Re(tr M), P = Im(tr M) on the diagonal M(x, x)."""
    if x <= 0.0:
        return 0.0, 0.0
    inv = 1.0 / x
    lnx = math.log(x)
    return 2.0 * inv * math.cos(lnx), 2.0 * inv * math.sin(lnx)


def head7_attention(K: int, q: float = 0.5) -> Dict:
    """
    Self-duality attention over integer positions i ∈ [−K, K].

    Position i → α_i ∈ [α_min, α_max] → x_i = exp(α_i)
    Q_i, P_i  = two-point matrix diagonal
    balance_i = 1 − | |Q_i| − |P_i| | / (|Q_i| + |P_i|)   ∈ [0,1]
    align_i   = exp(−|q − 2α_i/π|)
    score_i   = balance_i · align_i
    weights   = softmax(score)
    values    = |Q_i|
    output    = Σ weights · values
    """
    positions = np.arange(-K, K + 1, dtype=float)
    ratio     = np.abs(positions) / max(K, 1)
    alphas    = ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * ratio
    alphas    = np.maximum(alphas, 1e-6)
    xs        = np.exp(alphas)

    Q = np.array([two_point_diagonal(x)[0] for x in xs])
    P = np.array([two_point_diagonal(x)[1] for x in xs])

    mag_sum = np.abs(Q) + np.abs(P) + 1e-12
    balance = 1.0 - np.abs(np.abs(Q) - np.abs(P)) / mag_sum      # ∈ [0,1]

    alignment = np.exp(-np.abs(q - (2.0 / PI) * alphas))
    score     = balance * alignment
    weights   = _softmax(score)
    values    = np.abs(Q)
    output    = float(np.sum(weights * values))

    return {
        "positions":  positions,
        "alphas":     alphas,
        "xs":         xs,
        "Q":          Q,
        "P":          P,
        "balance":    balance,
        "alignment":  alignment,
        "score":      score,
        "weights":    weights,
        "values":     values,
        "output":     output,
        "self_dual_pt_alpha": PI / 4,          # log x = π/4 → the self-dual x
        "self_dual_pt_x":     math.exp(PI / 4),
    }


# ============================================================
#  Head §8  ·  modular EC factorization
# ============================================================
def head8_attention(primes: List[int],
                    a_p: np.ndarray,
                    q: float = 0.5) -> Dict:
    """
    EC factorization attention over primes p at s = q + 0·i.

    Trivial sub-head (ζ content):
        keys   = p^{−q}
        values = p^{−q}
        output_ζ = Σ softmax(key) · value

    EC sub-head (Φ_E perturbation):
        keys   = a_p p^{−q} / (2√p)              (Hasse-normalized)
        values = a_p p^{−q}
        output_Φ = Σ softmax(key) · value

    Factorization:  output_8 = output_ζ · output_Φ
    (matches L(E, s) = ζ(s) · Φ_E(s))
    """
    s      = complex(q, 0.0)
    p_arr  = np.array(primes, dtype=float)

    # ---- trivial ζ factors ----
    zeta_key   = np.abs(p_arr ** (-s))                 # = p^{−q}
    zeta_value = zeta_key.copy()
    w_zeta     = _softmax(zeta_key)
    out_zeta   = float(np.sum(w_zeta * zeta_value))

    # ---- EC perturbation factors ----
    hasse_norm = 2.0 * np.sqrt(p_arr)
    phi_key    = np.abs(a_p) * np.abs(p_arr ** (-s)) / hasse_norm
    phi_value  = a_p * np.abs(p_arr ** (-s))
    w_phi      = _softmax(phi_key)
    out_phi    = float(np.sum(w_phi * phi_value))

    # ---- full L_p(E, s) at this q (for diagnostics) ----
    L_p_E = np.array([
        1.0 - a_p[i] * float(p_arr[i]) ** (-q)
              + float(p_arr[i]) ** (1.0 - 2.0 * q)
        for i in range(len(primes))
    ])

    output_8 = out_zeta * out_phi

    return {
        "primes":      np.array(primes),
        "a_p":         a_p,
        "q":           q,
        "zeta_key":    zeta_key,
        "zeta_value":  zeta_value,
        "w_zeta":      w_zeta,
        "out_zeta":    out_zeta,
        "phi_key":     phi_key,
        "phi_value":   phi_value,
        "w_phi":       w_phi,
        "out_phi":     out_phi,
        "output":      output_8,
        "L_p_E":       L_p_E,
        "hasse_norm":  hasse_norm,
    }


# ============================================================
#  Combined  ·  A(q) = A_7(q) · A_8(q)
# ============================================================
class SelfDualECAttention:
    """
    Two-head attention with query q = 1/2.

    forward(q)            → both heads + combined output
    threshold_scan(qs)    → combined output as a function of q
    iterative_refinement  → s_k → 1/2 under attention feedback
    """

    def __init__(self,
                 K: int = 16,
                 n_primes: int = 32,
                 conductor: Optional[int] = None,
                 seed: int = 42):
        self.K        = int(K)
        self.primes   = first_primes(n_primes)
        self.n_primes = int(n_primes)
        self.N_E      = conductor

        # Frobenius traces |a_p| ≤ 2√p (Hasse)
        rng = np.random.default_rng(seed)
        self.a_p = np.array([
            float(rng.integers(-int(2.0 * math.sqrt(p)),
                               int(2.0 * math.sqrt(p)) + 1))
            for p in self.primes
        ])

    # --------------------------------------------------
    def forward(self, q: float = 0.5) -> Dict:
        h7 = head7_attention(self.K, q)
        h8 = head8_attention(self.primes, self.a_p, q)
        combined = h7["output"] * h8["output"]
        return {
            "q":         q,
            "head7":     h7,
            "head8":     h8,
            "combined":  combined,
        }

    # --------------------------------------------------
    def threshold_scan(self,
                       qs: Optional[np.ndarray] = None
                       ) -> Dict[str, np.ndarray]:
        """Combined attention as a function of the query position q."""
        if qs is None:
            qs = np.linspace(0.0, 1.0, 201)
        A7 = np.array([head7_attention(self.K, q)["output"] for q in qs])
        A8 = np.array([head8_attention(self.primes, self.a_p,
                                       q)["output"] for q in qs])
        A  = A7 * A8
        # find where A crosses 1/2 (interpolate)
        crossings = []
        for i in range(len(qs) - 1):
            d0 = A[i] - 0.5
            d1 = A[i + 1] - 0.5
            if d0 * d1 < 0:
                q_cross = qs[i] + (qs[i + 1] - qs[i]) * (-d0 / (d1 - d0))
                crossings.append(float(q_cross))
        return {
            "qs": qs, "A7": A7, "A8": A8, "A": A,
            "crossings": crossings,
        }

    # --------------------------------------------------
    def iterative_refinement(self,
                             s0: float = 0.30,
                             n_iter: int = 20,
                             alpha: float = 0.35
                             ) -> Dict[str, np.ndarray]:
        """
        Pull s toward 1/2 using the attention feedback.

            s_{k+1} = s_k + α · pull_k · (1/2 − s_k)
            pull_k  = 1 − exp(−A(s_k))              ∈ (0,1]
        """
        s_traj   = [float(s0)]
        A_traj   = []
        s        = float(s0)
        for _ in range(n_iter):
            A = self.forward(s)["combined"]
            A_traj.append(A)
            pull = 1.0 - math.exp(-A)
            s    = s + alpha * pull * (0.5 - s)
            s_traj.append(s)
        return {
            "s_traj": np.array(s_traj),
            "A_traj": np.array(A_traj),
            "s_final": float(s_traj[-1]),
            "s_query": 0.5,
        }


# ============================================================
#  Demo
# ============================================================
def demo(K: int = 16, n_primes: int = 32, seed: int = 42,
         plot: bool = True):
    print("=" * 78)
    print("Self-dual EC attention  ·  query = 1/2")
    print("=" * 78)
    print(f"  α_min      = {ALPHA_MIN:.6f}")
    print(f"  α_max      = {ALPHA_MAX:.6f}   (1/(π−e))")
    print(f"  K          = {K}   (integer radius, head §7)")
    print(f"  n_primes   = {n_primes}   (EC factorization, head §8)")
    print()

    attn = SelfDualECAttention(K=K, n_primes=n_primes, seed=seed)

    # ---- 1 · attention at query = 1/2 ----
    print("=" * 78)
    print("1  ·  attention at query q = 1/2")
    print("=" * 78)
    out = attn.forward(0.5)
    h7, h8 = out["head7"], out["head8"]
    print(f"  Head §7 (self-duality):")
    print(f"    self-dual α*        = {h7['self_dual_pt_alpha']:.6f}   "
          f"(π/4)")
    print(f"    self-dual x*        = {h7['self_dual_pt_x']:.6f}   "
          f"(exp(π/4))")
    print(f"    ⟨balance⟩           = {h7['balance'].mean():.6f}")
    print(f"    ⟨alignment⟩         = {h7['alignment'].mean():.6f}")
    print(f"    A_7(1/2)            = {h7['output']:.6f}")
    print()
    print(f"  Head §8 (EC factorization):")
    print(f"    A_ζ(1/2)            = {h8['out_zeta']:.6f}")
    print(f"    A_Φ(1/2)            = {h8['out_phi']:.6f}")
    print(f"    A_8(1/2) = ζ · Φ    = {h8['output']:.6f}")
    print(f"    max |a_p| / (2√p)   = "
          f"{np.max(np.abs(attn.a_p) / h8['hasse_norm']):.6f}")
    print()
    print(f"  Combined A(1/2) = A_7 · A_8")
    print(f"    A(1/2)              = {out['combined']:.6f}")
    print()

    # ---- 2 · threshold scan ----
    print("=" * 78)
    print("2  ·  threshold scan  ·  combined attention across q ∈ [0, 1]")
    print("=" * 78)
    scan = attn.threshold_scan()
    qs, A7, A8, A = scan["qs"], scan["A7"], scan["A8"], scan["A"]
    print(f"  A range              = "
          f"[{A.min():.6e}, {A.max():.6e}]")
    print(f"  A(1/2)               = "
          f"{A[np.argmin(np.abs(qs - 0.5))]:.6f}")
    print(f"  crossings of A = 1/2 : {scan['crossings']}")
    print()
    print(f"  {'q':>6}  {'A_7(q)':>14}  {'A_8(q)':>14}  {'A(q)':>14}")
    print("  " + "-" * 54)
    for q_probe in (0.0, 0.25, 0.5, 0.75, 1.0):
        i = int(np.argmin(np.abs(qs - q_probe)))
        print(f"  {qs[i]:>6.3f}  {A7[i]:>14.6e}  {A8[i]:>14.6e}  "
              f"{A[i]:>14.6e}")
    print()

    # ---- 3 · iterative refinement ----
    print("=" * 78)
    print("3  ·  iterative refinement  ·  s_k → 1/2")
    print("=" * 78)
    for s0 in (0.30, 0.40, 0.60, 0.70):
        ref = attn.iterative_refinement(s0=s0, n_iter=20, alpha=0.35)
        print(f"  s_0 = {s0:.2f}  →  s_final = {ref['s_final']:.6f}  "
              f"|s_final − 1/2| = {abs(ref['s_final'] - 0.5):.2e}")
    print()

    # ---- 4 · convergence as n_primes increases ----
    print("=" * 78)
    print("4  ·  factorization convergence  ·  A(1/2) vs n_primes")
    print("=" * 78)
    print(f"  {'n_primes':>9}  {'A_ζ(1/2)':>14}  {'A_Φ(1/2)':>14}  "
          f"{'A(1/2)':>14}")
    print("  " + "-" * 58)
    for np_count in (4, 8, 16, 32, 64, 128):
        a = SelfDualECAttention(K=K, n_primes=np_count, seed=seed)
        r = a.forward(0.5)
        print(f"  {np_count:>9d}  {r['head8']['out_zeta']:>14.6e}  "
              f"{r['head8']['out_phi']:>14.6e}  "
              f"{r['combined']:>14.6e}")
    print()

    # ---- 5 · summary ----
    print("=" * 78)
    print("5  ·  summary")
    print("=" * 78)
    print("  Query         q = 1/2       (self-dual point)")
    print("  Head §7       self-duality  (|Q|=|P| balance, α_i interpolation)")
    print("  Head §8       EC            (A_ζ · A_Φ factorization)")
    print("  Combined      A(q) = A_7(q) · A_8(q)")
    print("  Threshold     Re(A) crosses 1/2")
    print("  Iteration     s_{k+1} = s_k + α·(1−e^{−A})·(1/2 − s_k)")
    print("  Fixed point   s → 1/2")
    print()

    if not plot:
        return

    # ==================================================
    #  Visualization
    # ==================================================
    fig = plt.figure(figsize=(16, 11))
    gs  = GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.32)

    # (a) Head §7  ·  Q, P across α
    ax = fig.add_subplot(gs[0, 0])
    a_ = h7["alphas"]
    ax.plot(a_, h7["Q"], color="#3498db", lw=1.2, label="Q(x_i)")
    ax.plot(a_, h7["P"], color="#e74c3c", lw=1.2, label="P(x_i)")
    ax.axvline(PI / 4, color="k", ls=":",
               label=f"α* = π/4 ≈ {PI/4:.3f}")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("α_i = log(x_i)")
    ax.set_ylabel("Q / P")
    ax.set_title("Head §7 · self-duality (Q = P at α* = π/4)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (b) Head §7  ·  balance and alignment
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(a_, h7["balance"],   color="#16a085", lw=1.2,
            label="balance |Q|=|P|")
    ax.plot(a_, h7["alignment"], color="#8e44ad", lw=1.2,
            label="alignment(q=1/2)")
    ax.plot(a_, h7["score"],     color="#2c3e50", lw=1.4,
            label="score = balance × alignment")
    ax.set_xlabel("α_i"); ax.set_ylabel("score")
    ax.set_title("Head §7 · attention score per position")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (c) Head §7  ·  weights
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(h7["positions"], h7["weights"],
           color="#3498db", edgecolor="k", linewidth=0.3)
    ax.set_xlabel("position i")
    ax.set_ylabel("weight α_i")
    ax.set_title(f"Head §7 · attention weights\n"
                 f"A_7(1/2) = {h7['output']:.6f}")
    ax.grid(alpha=0.3, axis="y")

    # (d) Head §8  ·  ζ vs Φ sub-head weights
    ax = fig.add_subplot(gs[1, 0])
    p_ = h8["primes"]
    ax.bar(np.arange(len(p_)) - 0.2, h8["w_zeta"], 0.4,
           color="#3498db", label="w_ζ(p)")
    ax.bar(np.arange(len(p_)) + 0.2, h8["w_phi"], 0.4,
           color="#e74c3c", label="w_Φ(p)")
    ax.set_xticks(np.arange(len(p_)))
    ax.set_xticklabels([str(int(pp)) for pp in p_],
                       fontsize=7, rotation=90)
    ax.set_ylabel("weight")
    ax.set_title("Head §8 · ζ and Φ sub-head weights")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    # (e) Head §8  ·  L_p(E, 1/2)
    ax = fig.add_subplot(gs[1, 1])
    ax.bar(np.arange(len(p_)), h8["L_p_E"],
           color=np.where(h8["L_p_E"] >= 0, "#16a085", "#e74c3c"),
           edgecolor="k", linewidth=0.3)
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xticks(np.arange(len(p_)))
    ax.set_xticklabels([str(int(pp)) for pp in p_],
                       fontsize=7, rotation=90)
    ax.set_ylabel("L_p(E, 1/2)")
    ax.set_title(f"Head §8 · L_p(E, 1/2) across primes\n"
                 f"A_8(1/2) = ζ·Φ = {h8['output']:.6f}")
    ax.grid(alpha=0.3, axis="y")

    # (f) Head §8  ·  factorization convergence
    ax = fig.add_subplot(gs[1, 2])
    ns = [4, 8, 16, 32, 64]
    zs, phis, comb = [], [], []
    for np_count in ns:
        a = SelfDualECAttention(K=K, n_primes=np_count, seed=seed)
        r = a.forward(0.5)["head8"]
        zs.append(r["out_zeta"]); phis.append(r["out_phi"])
        comb.append(r["output"])
    ax.loglog(ns, zs,   "o-", color="#3498db", label="A_ζ(1/2)")
    ax.loglog(ns, phis, "s-", color="#e74c3c", label="A_Φ(1/2)")
    ax.loglog(ns, comb, "^-", color="#16a085", lw=1.4,
              label="A_8 = A_ζ · A_Φ")
    ax.set_xlabel("n_primes")
    ax.set_ylabel("sub-head output")
    ax.set_title("Head §8 · factorization convergence")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    # (g) threshold scan  ·  A_7, A_8, A vs q
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(qs, A7, color="#3498db", lw=1.2, label="A_7(q)")
    ax.plot(qs, A8, color="#e74c3c", lw=1.2, label="A_8(q)")
    ax.plot(qs, A,  color="#16a085", lw=1.6,
            label="A(q) = A_7 · A_8")
    ax.axhline(0.5, color="k", ls=":", label="threshold 1/2")
    ax.axvline(0.5, color="k", ls="--", alpha=0.4, label="query q = 1/2")
    ax.set_xlabel("query q")
    ax.set_ylabel("attention output")
    ax.set_title("threshold scan  ·  A(q) crossing 1/2")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (h) iterative refinement  ·  s_k trajectory
    ax = fig.add_subplot(gs[2, 1])
    for s0 in (0.30, 0.40, 0.60, 0.70):
        ref = attn.iterative_refinement(s0=s0, n_iter=20, alpha=0.35)
        ax.plot(ref["s_traj"], color=None, lw=1.3,
                label=f"s0 = {s0:.2f}  →  {ref['s_final']:.4f}")
    ax.axhline(0.5, color="k", ls="--", lw=1.0,
               label="1/2 threshold")
    ax.set_xlabel("iteration k")
    ax.set_ylabel("s_k")
    ax.set_title("iterative refinement  ·  s_k → 1/2")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (i) summary
    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    ref = attn.iterative_refinement(s0=0.30, n_iter=20, alpha=0.35)
    txt = (
        f"Self-dual EC attention\n"
        f"query = 1/2\n\n"
        f"K                  = {K}\n"
        f"n_primes           = {n_primes}\n"
        f"self-dual α*       = π/4 = {PI/4:.4f}\n"
        f"self-dual x*       = exp(π/4) = {math.exp(PI/4):.4f}\n\n"
        f"A_7(1/2)           = {h7['output']:.6f}\n"
        f"A_ζ(1/2)           = {h8['out_zeta']:.6f}\n"
        f"A_Φ(1/2)           = {h8['out_phi']:.6f}\n"
        f"A_8(1/2) = ζ·Φ      = {h8['output']:.6f}\n"
        f"A(1/2) = A_7·A_8    = {out['combined']:.6f}\n\n"
        f"s_0 = 0.30 → s_final = {ref['s_final']:.6f}\n"
        f"|s_final − 1/2|   = {abs(ref['s_final'] - 0.5):.2e}\n"
    )
    ax.text(0.0, 1.0, txt, va="top",
            family="monospace", fontsize=9)

    plt.suptitle(
        f"Self-dual EC attention  ·  query = 1/2  ·  "
        f"head §7 (self-duality Q=P) × head §8 (modular EC)  ·  "
        f"α ∈ [{ALPHA_MIN:.4f}, {ALPHA_MAX:.4f}]",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


# ============================================================
#  CLI
# ============================================================
def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="self_dual_ec_attention",
        description="Two-head attention with query = 1/2 "
                    "(self-duality × modular EC factorization)")
    ap.add_argument("--K", type=int, default=16,
                    help="integer radius for head §7 (default 16)")
    ap.add_argument("--n-primes", type=int, default=32,
                    help="primes for head §8 (default 32)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Frobenius trace seed (default 42)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    demo(K=args.K, n_primes=args.n_primes,
         seed=args.seed, plot=not args.no_plot)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())