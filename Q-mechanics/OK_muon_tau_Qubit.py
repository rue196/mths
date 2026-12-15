#!/usr/bin/env python3
"""
muon_tau_qubit.py
=================

A qubit built from the O(K) real-arithmetic muon/tau clock.

    |μ⟩  ↔  algebraic (discrete)      from S_μ alternating Möbius prefix
    |τ⟩  ↔  transcendental (imag)     from S_τ Mertens prefix
    |e⟩  ↔  electron anchor (c_0),    ticks when K_sum = 0

Trace plane:   Q + iP  =  (S_μ, S_τ)                 → spin of μ, spin of τ
π-recovery:    electron ticks (K_sum = 0)            → discrete/continuous cancel
Finite step:   A_STEP = α/0.3628 ≈ A(4)              → speed check
n = 4:         tick ∧ A(4) = A_STEP ∧ Δ_c A(4) = π   → canonical π-recovery

Panels
------
(a) Qubit trajectory  ·  S³ → R³  (stereographic, Hopf lift of Bloch vector)
(b) Trace plane Q + iP            (μ and τ spin components)
(c) π-recovery at n=4             (electron ticks with A(k) reference)
"""
from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ============================================================
#  Constants
# ============================================================
PI         = math.pi
E          = math.e
ALPHA      = 1.0 / (PI - E)                # ≈ 2.36233775
ALPHA_ASYM = 0.3628
A_STEP     = ALPHA / ALPHA_ASYM            # ≈ 6.51148
A_CONST    = ALPHA


# ============================================================
#  Möbius sieve  ·  O(K)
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


# ============================================================
#  Finite-step scaling from pie_suisse.py
# ============================================================
def A_of_n(n: float) -> float:
    return 10.0 * A_CONST * math.sin(math.radians(n * n))


def finite_step_central(n: int) -> float:
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))


def finite_step_forward(n: int) -> float:
    return A_of_n(n + 1) - A_of_n(n)


# ============================================================
#  Muon/Tau Qubit
# ============================================================
class MuonTauQubit:
    """
    Qubit spanned by muon |μ⟩ and tau |τ⟩.

    Prefix sums (asymmetric so K_sum varies):
        S_μ[k] = σ_μ · Σ_{i=1}^k (−1)^{i+1} · μ(i)      [alternating]
        S_τ[k] = σ_τ · Σ_{i=1}^k            μ(i)       [Mertens]

    K_sum[k] = S_μ[k] + c_0 + S_τ[k]   (electron anchor c_0)

    Bloch vector at window k:
        r_x = S_μ[k] / N(k)         algebraic   (Q)
        r_y = S_τ[k] / N(k)         transcendental (P)
        r_z = K_sum[k] / N(k)       population difference

    Electron tick  ⇔  K_sum[k] = 0   ⇒  equator, equal-superposition state
    π-recovery at n=4:  k=4 tick  ∧  A(4) = A_STEP  ∧  Δ_c A(4) = π − ε
    """

    def __init__(self, K: int = 500, J_C: float = 1.0,
                 c_0: float = -2.0):
        self.K = int(K)
        self.J_C = float(J_C)
        self.c_0 = float(c_0)

        self.mu = mobius_sieve(self.K)

        # spin grades (muon/tau anti-aligned)
        self.sigma_mu = 1.0 if (2.0 * self.J_C) % 2 == 0 else -1.0
        self.sigma_tau = -self.sigma_mu

        # asymmetric prefix sums
        self.S_mu = np.zeros(self.K + 1)
        self.S_tau = np.zeros(self.K + 1)
        for k in range(1, self.K + 1):
            sign_alt = 1.0 if k % 2 == 1 else -1.0
            self.S_mu[k] = self.S_mu[k - 1] + self.sigma_mu * sign_alt * float(self.mu[k])
            self.S_tau[k] = self.S_tau[k - 1] + self.sigma_tau * float(self.mu[k])

        self.K_sum = self.S_mu + self.c_0 + self.S_tau
        self.r = self._build_bloch()

        # electron ticks
        self.tick_tol = 1e-9
        self.ticks = [k for k in range(self.K + 1)
                      if abs(self.K_sum[k]) < self.tick_tol]

        # finite-step velocity  ·  speed check
        self.dK_dk = np.diff(self.K_sum, prepend=0.0)
        self.dS_mu_dk = np.diff(self.S_mu, prepend=0.0)
        self.dS_tau_dk = np.diff(self.S_tau, prepend=0.0)
        self.conv_speed = np.abs(self.dS_mu_dk * self.S_tau
                                + self.S_mu * self.dS_tau_dk)

    # --------------------------------------------------------
    def _build_bloch(self) -> np.ndarray:
        r = np.zeros((self.K + 1, 3))
        for k in range(self.K + 1):
            Q = self.S_mu[k]
            P = self.S_tau[k]
            z = self.K_sum[k]
            N = math.sqrt(Q*Q + P*P + z*z)
            if N < 1e-12:
                r[k] = [0.0, 0.0, 1.0]
            else:
                r[k] = [Q / N, P / N, z / N]
        return r

    # --------------------------------------------------------
    def lift_to_S3(self, k: int) -> np.ndarray:
        """
        Hopf lift of Bloch vector to S³ ⊂ R⁴, with fiber phase
        γ(k) = k/K · 2π (the "n" direction of pie_suisse.py).

            |ψ⟩ = cos(θ/2) e^{iγ} |μ⟩ + sin(θ/2) e^{i(γ−φ)} |τ⟩
        """
        r = self.r[k]
        theta = math.acos(max(-1.0, min(1.0, float(r[2]))))
        phi = math.atan2(float(r[1]), float(r[0]))
        gamma = (k / max(self.K, 1)) * 2.0 * PI

        cos_th2 = math.cos(theta / 2.0)
        sin_th2 = math.sin(theta / 2.0)
        cos_g  = math.cos(gamma)
        sin_g  = math.sin(gamma)
        cos_gp = math.cos(gamma - phi)
        sin_gp = math.sin(gamma - phi)

        return np.array([
            cos_th2 * cos_g,
            cos_th2 * sin_g,
            sin_th2 * cos_gp,
            sin_th2 * sin_gp,
        ])

    # --------------------------------------------------------
    def stereographic(self, k: int) -> np.ndarray:
        """S³ → R³  by projection from the north pole (0,0,0,1)."""
        v = self.lift_to_S3(k)
        d = 1.0 - v[3]
        if abs(d) < 5e-3:
            d = 5e-3 if d >= 0 else -5e-3
        return np.array([v[0] / d, v[1] / d, v[2] / d])

    # --------------------------------------------------------
    def report(self) -> str:
        L = ["=" * 78,
             "Muon/Tau Qubit  ·  O(K) real clock",
             "=" * 78,
             f"  K                    = {self.K}",
             f"  J_C                  = {self.J_C}",
             f"  σ_μ                  = {self.sigma_mu:+.0f}",
             f"  σ_τ                  = {self.sigma_tau:+.0f}",
             f"  c_0 (electron)       = {self.c_0:+.4f}",
             "",
             f"  α = 1/(π−e)          = {ALPHA:.6f}",
             f"  A_STEP = α/0.3628    = {A_STEP:.6f}",
             f"  A(4)  = 10a·sin(16°) = {A_of_n(4):.6f}",
             f"  Δ_c A(4)             = {finite_step_central(4):.6f}",
             f"  |Δ_c A(4) − π|       = {abs(finite_step_central(4) - PI):.2e}",
             "",
             f"  S_μ range            = [{self.S_mu.min():+.4f}, {self.S_mu.max():+.4f}]",
             f"  S_τ range            = [{self.S_tau.min():+.4f}, {self.S_tau.max():+.4f}]",
             f"  K_sum range          = [{self.K_sum.min():+.4f}, {self.K_sum.max():+.4f}]",
             "",
             f"  electron ticks       = {len(self.ticks)}",
             f"  first ticks          = {self.ticks[:20]}",
             "",
             f"  |dK_sum/dk| mean     = {np.mean(np.abs(self.dK_dk)):.4f}",
             f"  |dK_sum/dk| peak     = {np.max(np.abs(self.dK_dk)):.4f}",
             f"  A_STEP reference     = {A_STEP:.4f}",
             ]
        return "\n".join(L)


# ============================================================
#  Plotting
# ============================================================
def plot_trajectory_S3(ax, qb: MuonTauQubit, k_max: int = 500):
    step = max(1, min(qb.K, k_max) // 400)
    ks = list(range(0, min(qb.K, k_max) + 1, step))
    P3 = np.clip(np.array([qb.stereographic(k) for k in ks]), -8, 8)

    ax.plot(P3[:, 0], P3[:, 1], P3[:, 2],
            color="#3498db", lw=1.1, alpha=0.75,
            label="qubit trajectory")

    ticks_in = [k for k in qb.ticks if k <= k_max]
    if ticks_in:
        tick_pts = np.clip(np.array([qb.stereographic(k) for k in ticks_in]),
                           -8, 8)
        ax.scatter(tick_pts[:, 0], tick_pts[:, 1], tick_pts[:, 2],
                   color="#e74c3c", s=90, marker="o",
                   edgecolor="k", linewidth=0.7, zorder=10,
                   label="electron tick (π-recovery)")

    if 4 <= qb.K:
        p4 = np.clip(qb.stereographic(4), -8, 8)
        ax.scatter([p4[0]], [p4[1]], [p4[2]],
                   color="#f1c40f", s=280, marker="*",
                   edgecolor="k", linewidth=1.6, zorder=15,
                   label="n=4  (π-recovery)")

    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title("(a) Qubit trajectory  ·  S³ → R³\n"
                 "Hopf lift of Bloch vector  ·  stereographic")
    ax.legend(fontsize=8, loc="best")
    ax.set_box_aspect((1, 1, 1))
    ax.grid(alpha=0.2)


def plot_trace_plane(ax, qb: MuonTauQubit, k_max: int = 500):
    ks = np.arange(min(qb.K, k_max) + 1)
    ax.plot(qb.S_mu[ks], qb.S_tau[ks],
            color="#8e44ad", lw=1.1, alpha=0.75,
            label=r"trace  $(Q(k),\, P(k))$")

    ticks_in = [k for k in qb.ticks if k <= k_max]
    if ticks_in:
        ax.scatter([qb.S_mu[k] for k in ticks_in],
                   [qb.S_tau[k] for k in ticks_in],
                   color="#e74c3c", s=80, marker="o",
                   edgecolor="k", linewidth=0.7, zorder=10,
                   label="electron tick")

    if 4 <= qb.K:
        ax.scatter([qb.S_mu[4]], [qb.S_tau[4]],
                   color="#f1c40f", s=240, marker="*",
                   edgecolor="k", linewidth=1.6, zorder=15,
                   label=f"n=4  (Q,P)=({qb.S_mu[4]:.2f},{qb.S_tau[4]:.2f})")
        ax.annotate("  n=4", xy=(qb.S_mu[4], qb.S_tau[4]),
                    xytext=(qb.S_mu[4] + 2, qb.S_tau[4] + 2),
                    fontsize=10, color="#7f6000", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#7f6000"))

    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_xlabel(r"$Q = \mathrm{Re}(\mathrm{tr})  =  S_\mu$   (spin of μ)")
    ax.set_ylabel(r"$P = \mathrm{Im}(\mathrm{tr})  =  S_\tau$   (spin of τ)")
    ax.set_title("(b) Trace plane  Q + iP\n"
                 "spin of μ (algebraic)  +  spin of τ (transcendental)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)


def plot_pi_recovery(ax, qb: MuonTauQubit, k_show: int = 20):
    ks = np.arange(min(qb.K, k_show) + 1)

    # primary: K_sum with electron ticks
    ax.plot(ks, qb.K_sum[ks], color="#16a085", lw=1.6,
            label=r"$K_{sum}[k] = S_\mu + c_0 + S_\tau$")
    ax.axhline(0, color="k", lw=0.5)

    tick_ks = [k for k in qb.ticks if k <= k_show]
    if tick_ks:
        ax.scatter(tick_ks, [qb.K_sum[k] for k in tick_ks],
                   color="#e74c3c", s=110, marker="o",
                   edgecolor="k", linewidth=0.8, zorder=10,
                   label="electron tick (π-recovery)")

    if 4 <= qb.K:
        ax.scatter([4], [qb.K_sum[4]],
                   color="#f1c40f", s=280, marker="*",
                   edgecolor="k", linewidth=1.6, zorder=15,
                   label="n=4  (π-recovery)")

    ax.set_xlabel("window size  k")
    ax.set_ylabel(r"$K_{sum}[k]$", color="#16a085")
    ax.tick_params(axis="y", labelcolor="#16a085")
    ax.set_title("(c) π-recovery at n=4\n"
                 "electron tick  ∧  A(4) = A_STEP  ∧  Δ_c A(4) = π")

    # secondary: A(k) reference
    ax2 = ax.twinx()
    ks_ref = np.linspace(0, k_show, 120)
    ax2.plot(ks_ref, [A_of_n(t) for t in ks_ref],
             color="#e67e22", lw=1.5, ls="--", alpha=0.65,
             label=r"$A(k) = 10a\sin(k^{2\circ})$")
    ax2.axhline(A_STEP, color="#c0392b", ls=":", lw=1.2,
                label=f"A_STEP = {A_STEP:.3f}")
    ax2.axhline(finite_step_central(4), color="#8e44ad", ls=":", lw=1.2,
                label=f"Δ_c A(4) = {finite_step_central(4):.3f} ≈ π")
    ax2.set_ylabel(r"$A(k)$ / finite step", color="#e67e22")
    ax2.tick_params(axis="y", labelcolor="#e67e22")
    ax2.set_ylim(0, 12)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="best")
    ax.grid(alpha=0.3)


# ============================================================
#  Main
# ============================================================
def main():
    print("Muon/Tau Qubit  ·  O(K) real clock  ·  three panels")
    print()

    qb = MuonTauQubit(K=500, J_C=1.0, c_0=-2.0)
    print(qb.report())
    print()

    # ---- cross-check at n = 4 ----
    print("Verification of the three aligned conditions at n = 4:")
    print(f"  K_sum[4]      = {qb.K_sum[4]:+.8f}      (tick:  {abs(qb.K_sum[4]) < 1e-9})")
    print(f"  A(4)          = {A_of_n(4):.8f}     (A_STEP: {A_STEP:.8f})")
    print(f"  |A(4) − A_STEP| = {abs(A_of_n(4) - A_STEP):.2e}")
    print(f"  Δ_c A(4)      = {finite_step_central(4):.8f}     (π: {PI:.8f})")
    print(f"  |Δ_c A(4) − π|  = {abs(finite_step_central(4) - PI):.2e}")
    print()

    # ---- phases of the trace at the tick ----
    print("Trace-plane phase at the n = 4 tick:")
    Q4, P4 = qb.S_mu[4], qb.S_tau[4]
    phase4 = math.atan2(P4, Q4)
    print(f"  (Q, P) = ({Q4:+.4f}, {P4:+.4f})")
    print(f"  φ = atan2(P, Q) = {phase4:+.6f} rad  =  {phase4 / PI:+.4f}·π")
    print(f"  ⇒ k·φ = 4·φ = {4 * phase4:+.6f} rad = {4 * phase4 / PI:+.4f}·π")
    print()

    # ---- figure ----
    fig = plt.figure(figsize=(18, 6))

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    plot_trajectory_S3(ax1, qb, k_max=500)

    ax2 = fig.add_subplot(1, 3, 2)
    plot_trace_plane(ax2, qb, k_max=500)

    ax3 = fig.add_subplot(1, 3, 3)
    plot_pi_recovery(ax3, qb, k_show=20)

    plt.suptitle(
        "Muon/Tau Qubit  ·  |μ⟩ algebraic (Q), |τ⟩ transcendental (P)  ·  "
        "electron ticks = π-recovery  ·  finite step = speed check",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

    # ---- tick speed check ----
    print("Speed check at electron ticks:")
    print(f"  {'k':>5}  {'K_sum':>12}  {'dK/dk':>10}  {'|dK/dk|/A_STEP':>16}")
    print("  " + "-" * 48)
    for k in qb.ticks[:25]:
        dk = qb.dK_dk[k] if k < len(qb.dK_dk) else 0.0
        ratio = abs(dk) / A_STEP
        print(f"  {k:>5d}  {qb.K_sum[k]:>+12.6f}  {dk:>+10.4f}  {ratio:>16.4f}")


if __name__ == "__main__":
    main()