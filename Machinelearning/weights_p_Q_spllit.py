#!/usr/bin/env python3
"""
weights_pq_split.py
===================

Weight P/Q split using the UTF-8 signed-index table from UTF_8_dzeta_dt.py.

    v(-n) = -H_{n+1}                     discrete algebraic (Q)
    v(+n) = -H_{n+1} + i·α·(μ*H)(n)     transcendental   (P)

A real weight w is encoded as (n, sign) with n ∈ [-K,K] \\ {0}:

    n < 0  →  Q-type, magnitude = H_{|n|+1}                (algebraic)
    n > 0  →  P-type, magnitude = |v(+n)| = √(H² + T²)    (transcendental)

Split for a single weight:

    Q_part = sign · H_{|n|+1}
    P_part = sign · (|v(+n)| − H_{n+1})   if n > 0,  else 0

Reconstruction:  w ≈ sign · (Q_mag + P_mag) = sign · |v(n)|

Pruning (safety fallback):  zero P_part → Q-skeleton = sign · H_{|n|+1}
"""

from __future__ import annotations
import math
from typing import Dict, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from UTF_8_dzeta_dt import UTF8Table, ALPHA, K_DEFAULT


# ============================================================
#  Weight P/Q splitter
# ============================================================
class WeightPQSplit:
    """Encode/decode real weights via the UTF-8 signed-index table."""

    def __init__(self, K: int = K_DEFAULT):
        self.K = int(K)
        self.table = UTF8Table.build(K=self.K)

        # Pre-computed candidate magnitudes, shape (K,)
        k = np.arange(1, self.K + 1)
        self.H_cand = -self.table.v[-k + self.K].real        # H_2..H_{K+1}, positive
        self.P_cand = np.abs(self.table.v[k + self.K])       # |v(+1)|..|v(+K)|

    # ---------- single weight ----------
    def encode_weight(self, w: float) -> Tuple[int, int]:
        """Encode real weight w → (n, sign).  n=0 means exact zero."""
        if abs(w) < 1e-12:
            return 0, 1
        sign = 1 if w > 0 else -1
        aw = abs(w)
        err_Q = np.abs(self.H_cand - aw)
        err_P = np.abs(self.P_cand - aw)
        iQ, iPs = int(np.argmin(err_Q)), int(np.argmin(err_P))
        if err_P[iPs] < err_Q[iQ]:
            return iPs + 1, sign          # P-type, positive index
        return -(iQ + 1), sign            # Q-type, negative index

    def decode_weight(self, n: int, sign: int) -> float:
        if n == 0:
            return 0.0
        if n < 0:
            return sign * (-self.table.v[n + self.K].real)   # sign · H
        return sign * abs(self.table.v[n + self.K])          # sign · |v|

    def split_weight(self, n: int, sign: int) -> Tuple[float, float]:
        """Return (Q_part, P_part) with Q_part + P_part = decoded weight."""
        if n == 0:
            return 0.0, 0.0
        if n < 0:
            H = -self.table.v[n + self.K].real
            return sign * H, 0.0
        H = -self.table.v[n + self.K].real
        P = abs(self.table.v[n + self.K]) - H
        return sign * H, sign * P

    # ---------- matrix (vectorized) ----------
    def encode_matrix(self, W: np.ndarray
                      ) -> Tuple[np.ndarray, np.ndarray]:
        W = np.asarray(W, dtype=float)
        flat = W.ravel()
        n_total = flat.size
        aw = np.abs(flat)

        err_Q = np.abs(aw[:, None] - self.H_cand[None, :])
        err_P = np.abs(aw[:, None] - self.P_cand[None, :])
        iQ = np.argmin(err_Q, axis=1)
        iP = np.argmin(err_P, axis=1)
        eQ = err_Q[np.arange(n_total), iQ]
        eP = err_P[np.arange(n_total), iP]

        use_P = eP < eQ
        n = np.where(use_P, iP + 1, -(iQ + 1))
        n = np.where(aw < 1e-12, 0, n)

        sign = np.sign(flat).astype(int)
        sign = np.where(sign == 0, 1, sign)

        return n.reshape(W.shape), sign.reshape(W.shape)

    def decode_matrix(self, n: np.ndarray, sign: np.ndarray) -> np.ndarray:
        n = np.asarray(n, dtype=int)
        sign = np.asarray(sign, dtype=int)
        out = np.zeros(n.shape, dtype=float)

        # Q-type: sign · H_{|n|+1}
        mQ = n < 0
        if np.any(mQ):
            idx = -n[mQ] + self.K
            out[mQ] = sign[mQ] * (-self.table.v[idx].real)

        # P-type: sign · |v(+n)|
        mP = n > 0
        if np.any(mP):
            idx = n[mP] + self.K
            out[mP] = sign[mP] * np.abs(self.table.v[idx])

        return out

    def split_matrix(self, n: np.ndarray, sign: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray]:
        n = np.asarray(n, dtype=int)
        sign = np.asarray(sign, dtype=int)
        Q = np.zeros(n.shape, dtype=float)
        P = np.zeros(n.shape, dtype=float)
        nz = n != 0
        if np.any(nz):
            k = np.abs(n[nz])
            H = -self.table.v[-k + self.K].real
            Q[nz] = sign[nz] * H
            mP = nz & (n > 0)
            if np.any(mP):
                kp = n[mP]
                full = np.abs(self.table.v[kp + self.K])
                P[mP] = sign[mP] * (full - H[np.where(mP[nz])[0]])

        # simpler, correct recomputation of P
        P = np.zeros(n.shape, dtype=float)
        mP = n > 0
        if np.any(mP):
            kp = n[mP]
            Hp = -self.table.v[kp + self.K].real
            full = np.abs(self.table.v[kp + self.K])
            P[mP] = sign[mP] * (full - Hp)
        return Q, P

    def prune_P(self, n: np.ndarray, sign: np.ndarray) -> np.ndarray:
        """Q-skeleton: drop P_part, keep sign·H_{|n|+1}."""
        n = np.asarray(n, dtype=int)
        sign = np.asarray(sign, dtype=int)
        out = np.zeros(n.shape, dtype=float)
        nz = n != 0
        if np.any(nz):
            k = np.abs(n[nz])
            H = -self.table.v[-k + self.K].real
            out[nz] = sign[nz] * H
        return out

    # ---------- statistics / safety ----------
    def statistics(self, W: np.ndarray, n: np.ndarray, sign: np.ndarray
                   ) -> Dict:
        W = np.asarray(W, dtype=float)
        W_rec = self.decode_matrix(n, sign)
        W_pruned = self.prune_P(n, sign)
        Q, P = self.split_matrix(n, sign)

        n_total = n.size
        n_zero = int(np.sum(n == 0))
        n_Q = int(np.sum(n < 0))
        n_P = int(np.sum(n > 0))
        Q_energy = float(np.sum(np.abs(Q)))
        P_energy = float(np.sum(np.abs(P)))
        tot = Q_energy + P_energy

        err = np.abs(W - W_rec)
        err_prune = np.abs(W - W_pruned)

        return dict(
            total=n_total, zeros=n_zero, Q_count=n_Q, P_count=n_P,
            Q_fraction=n_Q / max(1, n_total),
            P_fraction=n_P / max(1, n_total),
            Q_energy=Q_energy, P_energy=P_energy,
            P_energy_fraction=P_energy / max(tot, 1e-12),
            mae_encode=float(np.mean(err)),
            maxe_encode=float(np.max(err)),
            mae_pruned=float(np.mean(err_prune)),
            maxe_pruned=float(np.max(err_prune)),
            Q=Q, P=P, W_rec=W_rec, W_pruned=W_pruned,
        )

    def safety_regime(self, stats: Dict,
                      tau_monitor: float = 0.1,
                      tau_reanchor: float = 0.5) -> str:
        f = stats["P_energy_fraction"]
        if stats["P_count"] == 0:
            return "SAFE"
        if f < tau_monitor:
            return "MONITOR"
        if f < tau_reanchor:
            return "REANCHOR"
        return "EMERGENCY"

    def report(self, stats: Dict) -> str:
        reg = self.safety_regime(stats)
        L = [
            "=" * 76,
            "Weight P/Q split  ·  UTF-8 signed-index table",
            "=" * 76,
            f"  K                 = {self.K}",
            f"  total weights     = {stats['total']}",
            f"  Q-type  (n<0)     = {stats['Q_count']:>6d}  "
            f"({stats['Q_fraction']*100:5.1f}%)",
            f"  P-type  (n>0)     = {stats['P_count']:>6d}  "
            f"({stats['P_fraction']*100:5.1f}%)",
            f"  zeros             = {stats['zeros']:>6d}",
            "",
            f"  Q energy          = {stats['Q_energy']:.4f}",
            f"  P energy          = {stats['P_energy']:.4f}",
            f"  P energy fraction = {stats['P_energy_fraction']*100:.2f}%",
            "",
            f"  encode MAE        = {stats['mae_encode']:.4f}",
            f"  encode max        = {stats['maxe_encode']:.4f}",
            f"  prune  MAE        = {stats['mae_pruned']:.4f}",
            f"  prune  max        = {stats['maxe_pruned']:.4f}",
            "",
            f"  safety regime     = {reg}",
        ]
        return "\n".join(L)


# ============================================================
#  Demo
# ============================================================
def demo():
    K = 60
    splitter = WeightPQSplit(K=K)
    print(splitter.report(
        splitter.statistics(np.zeros((1, 1)), np.zeros((1, 1), int),
                            np.ones((1, 1), int))))

    # ---------- build a realistic weight matrix ----------
    rng = np.random.default_rng(0)
    W = rng.normal(0.0, 1.5, size=(16, 16))         # ~N(0, 1.5²)

    n, sign = splitter.encode_matrix(W)
    stats = splitter.statistics(W, n, sign)

    print()
    print(splitter.report(stats))
    print()

    # ---------- specific examples ----------
    print("=" * 76)
    print("Single-weight examples  ·  encode → decode → split")
    print("=" * 76)
    print(f"  {'w':>8s}  {'n':>5s}  {'type':>5s}  "
          f"{'Q':>8s}  {'P':>8s}  {'w_rec':>8s}  {'err':>8s}")
    print("  " + "-" * 60)
    for w in (-2.0, -1.5, -0.5, 0.5, 1.5, 2.0, 2.8, 3.5):
        nn, ss = splitter.encode_weight(w)
        q, p = splitter.split_weight(nn, ss)
        wr = splitter.decode_weight(nn, ss)
        typ = "Q" if nn < 0 else ("P" if nn > 0 else "0")
        print(f"  {w:>+8.3f}  {nn:>5d}  {typ:>5s}  "
              f"{q:>+8.4f}  {p:>+8.4f}  {wr:>+8.4f}  {wr-w:>+8.4f}")
    print()

    # ---------- pruning (Q-skeleton fallback) ----------
    print("=" * 76)
    print("Pruning P-weights  →  Q-skeleton fallback")
    print("=" * 76)
    W_pruned = stats["W_pruned"]
    print(f"  ‖W‖_F          = {np.linalg.norm(W):.4f}")
    print(f"  ‖W_rec‖_F      = {np.linalg.norm(stats['W_rec']):.4f}")
    print(f"  ‖W_pruned‖_F   = {np.linalg.norm(W_pruned):.4f}")
    print(f"  MAE(W, W_rec)  = {stats['mae_encode']:.4f}")
    print(f"  MAE(W, pruned) = {stats['mae_pruned']:.4f}")
    print()

    # ---------- visualization ----------
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.30)

    vmax = float(np.max(np.abs(W)))

    # (a) original
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(W, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title("W  (original weights)")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # (b) reconstructed
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(stats["W_rec"], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title("W_rec  (decoded from n)")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # (c) error
    ax = fig.add_subplot(gs[0, 2])
    emax = float(np.max(np.abs(stats["W_rec"] - W)))
    im = ax.imshow(stats["W_rec"] - W, cmap="RdBu_r",
                   vmin=-emax, vmax=emax)
    ax.set_title(f"W_rec − W  (max = {emax:.3f})")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # (d) Q part
    ax = fig.add_subplot(gs[1, 0])
    im = ax.imshow(stats["Q"], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title("Q-part  (algebraic skeleton)")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # (e) P part
    ax = fig.add_subplot(gs[1, 1])
    pmax = float(np.max(np.abs(stats["P"])))
    im = ax.imshow(stats["P"], cmap="RdBu_r",
                   vmin=-pmax if pmax > 0 else -1, vmax=pmax if pmax > 0 else 1)
    ax.set_title(f"P-part  (transcendental, max = {pmax:.3f})")
    plt.colorbar(im, ax=ax, fraction=0.046)

    # (f) signed-index histogram
    ax = fig.add_subplot(gs[1, 2])
    ns = n.ravel()
    bins = np.arange(-K - 1, K + 2)
    ax.hist(ns[ns < 0], bins=bins, color="#2c3e50", alpha=0.8,
            label=f"Q-type ({int(np.sum(ns < 0))})")
    ax.hist(ns[ns > 0], bins=bins, color="#e74c3c", alpha=0.8,
            label=f"P-type ({int(np.sum(ns > 0))})")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("signed index n")
    ax.set_ylabel("count")
    ax.set_title(f"Index distribution  ·  P-energy = "
                 f"{stats['P_energy_fraction']*100:.1f}%")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    plt.suptitle(
        "Weight P/Q split via UTF-8 signed-index table  ·  "
        "v(−n) = −H, v(+n) = −H + i·α·(μ*H)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    print("Done.")


if __name__ == "__main__":
    demo()