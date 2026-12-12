#!/usr/bin/env python3
"""
n_body_resolution.py
====================

N-body problem whose resolution points are the discrete entries
(finite-step grid) embedded in the continuous complex surface.

Continuous surface  (transcendental entries of M):
    p_x(x) = x^{-1} e^{i ln x},   p_y(y) = y^{-1} e^{i ln y}
    body position in C^2 ≅ R^4:
        r = (Re p_x, Im p_x, Re p_y, Im p_y)

Discrete entries  (finite-step grid):
    A(n) = 10 a sin(n^2°),  a = 1/(π−e)
    g_n  = (A(n), A(n+1))
    Δ_c A(4) = π − ε,   |ε| < 3×10^{-3}     ← π-recovery

N-body interaction  (two-point matrix):
    M(x_i, y_j) = [x_i^{-1}; y_j^{-1}] ⊗ [x_i^i, y_j^i]
    Q_{ij} = Re[p_x(x_i)·conj(p_x(x_j)) + p_y(y_i)·conj(p_y(y_j))]
    P_{ij} = Im[…]
    F_{i←j} = −∇_{x_i,y_i} Q_{ij}

Resolution:
    body's clock n_k advances at rate ∝ Δ_f A(n_k)·(1+field)
    when n_k ≥ 4 and lifted r_k is in window of g_4 → snap to g_4, freeze
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ------------------------------------------------------------------
PI = math.pi
E  = math.e
a  = 1.0 / (PI - E)                       # ≈ 2.36233775


# ------------------------------------------------------------------
#  Finite-step grid
# ------------------------------------------------------------------
def A_of_n(n: float) -> float:
    return 10.0 * a * math.sin(math.radians(n * n))


def finite_step(n: int, mode: str = "forward") -> float:
    if mode == "forward":  return A_of_n(n + 1) - A_of_n(n)
    if mode == "backward": return A_of_n(n) - A_of_n(n - 1)
    if mode == "central":  return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))
    raise ValueError(mode)


def grid_points(n_max: int = 8) -> np.ndarray:
    return np.array([[A_of_n(n), A_of_n(n + 1)] for n in range(1, n_max + 1)])


# ------------------------------------------------------------------
#  Complex lift  p_x, p_y
# ------------------------------------------------------------------
def p_complex(v: float) -> complex:
    if v <= 0: return 0j
    return complex(math.cos(math.log(v)), math.sin(math.log(v))) / v


def to_S3(x: float, y: float) -> np.ndarray:
    px, py = p_complex(x), p_complex(y)
    v = np.array([px.real, px.imag, py.real, py.imag], dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return v / n


def stereo_S3(v: np.ndarray, eps: float = 5e-3) -> np.ndarray:
    u1, u2, u3, u4 = v
    d = 1.0 - u4
    if abs(d) < eps:
        d = eps if d >= 0 else -eps
    return np.array([u1 / d, u2 / d, u3 / d])


def project(x: float, y: float) -> np.ndarray:
    return stereo_S3(to_S3(x, y))


# ------------------------------------------------------------------
#  Pairwise bilinear form from two-point matrix
# ------------------------------------------------------------------
def q_pair(xi, yi, xj, yj) -> float:
    """Q_{ij} = Re[p_x(xi)·conj(p_x(xj)) + p_y(yi)·conj(p_y(yj))]"""
    return (p_complex(xi) * p_complex(xj).conjugate()).real \
         + (p_complex(yi) * p_complex(yj).conjugate()).real


def p_pair(xi, yi, xj, yj) -> float:
    """P_{ij} = Im[…]"""
    return (p_complex(xi) * p_complex(xj).conjugate()).imag \
         + (p_complex(yi) * p_complex(yj).conjugate()).imag


def force_pair(xi, yi, xj, yj):
    """F_{i←j} = −∂ Q_{ij}/∂(x_i, y_i)."""
    lx = math.log(xi / xj)
    ly = math.log(yi / yj)
    fx = (xi ** -2) * (xj ** -1) * (math.cos(lx) + math.sin(lx))
    fy = (yi ** -2) * (yj ** -1) * (math.cos(ly) + math.sin(ly))
    return fx, fy


# ------------------------------------------------------------------
#  N-body evolution with finite-step resolution
# ------------------------------------------------------------------
def evolve(N: int = 8, T: float = 25.0, dt: float = 0.02,
           seed: int = 42, k_pair: float = 0.25,
           k_disc: float = 0.55, res_window: float = 1.20):
    rng = np.random.default_rng(seed)
    X = rng.uniform(1.5, 6.0, N)
    Y = rng.uniform(1.5, 6.0, N)
    clocks   = np.ones(N)                   # n_k(t) ∈ [1, 4]
    resolved = np.zeros(N, dtype=bool)
    grid     = grid_points(n_max=8)

    hist = {"X": [X.copy()], "Y": [Y.copy()],
            "clocks": [clocks.copy()], "resolved": [resolved.copy()]}

    # reference: forward difference at n=1 (normalisation of clock rate)
    dA_ref = finite_step(1, "forward")

    for _ in range(int(T / dt)):
        FX = np.zeros(N); FY = np.zeros(N)
        field = np.zeros(N)

        for i in range(N):
            if resolved[i]:
                continue
            # --- pairwise forces + field strength ---
            for j in range(N):
                if i == j:
                    continue
                fx, fy = force_pair(X[i], Y[i], X[j], Y[j])
                FX[i] += k_pair * fx
                FY[i] += k_pair * fy
                field[i] += abs(q_pair(X[i], Y[i], X[j], Y[j]))
            # --- discrete pull toward current stage grid point ---
            n_eff = min(int(clocks[i]), len(grid))
            g = grid[n_eff - 1]
            FX[i] += k_disc * (g[0] - X[i])
            FY[i] += k_disc * (g[1] - Y[i])

        # --- integrate ---
        for i in range(N):
            if resolved[i]:
                continue
            X[i] = max(X[i] + dt * FX[i], 0.05)
            Y[i] = max(Y[i] + dt * FY[i], 0.05)

            # clock advance (rate ∝ finite-step · field)
            n_int  = max(1, min(int(clocks[i]), len(grid)))
            dA     = finite_step(n_int, "forward") / dA_ref
            rate   = 0.10 * dA * (1.0 + 0.5 * field[i])
            clocks[i] = min(clocks[i] + rate * dt, 4.0)

            # --- resolution at n = 4 ---
            if clocks[i] >= 4.0:
                g4 = grid[3]
                d  = math.hypot(X[i] - g4[0], Y[i] - g4[1])
                if d < res_window:
                    X[i], Y[i] = g4[0], g4[1]
                    resolved[i] = True

        hist["X"].append(X.copy())
        hist["Y"].append(Y.copy())
        hist["clocks"].append(clocks.copy())
        hist["resolved"].append(resolved.copy())

    return {k: np.array(v) for k, v in hist.items()}, grid, resolved


# ------------------------------------------------------------------
#  Plotting
# ------------------------------------------------------------------
def main():
    N, T, dt = 8, 25.0, 0.02
    hist, grid, resolved = evolve(N=N, T=T, dt=dt, seed=42)
    Xh, Yh = hist["X"], hist["Y"]
    Ch, Rh = hist["clocks"], hist["resolved"]
    t_arr = np.arange(len(Xh)) * dt
    cmap = plt.get_cmap("tab10")

    print("=" * 74)
    print("N-body resolution on continuous complex surface")
    print("=" * 74)
    print(f"  a = 1/(π−e) = {a:.8f}")
    print(f"  {'n':>2s}  {'A(n)':>10s}  {'Δ_f A(n)':>10s}  {'Δ_c A(n)':>10s}")
    for n in range(1, 7):
        print(f"  {n:>2d}  {A_of_n(n):>10.5f}  "
              f"{finite_step(n,'forward'):>10.5f}  "
              f"{finite_step(n,'central'):>10.5f}")
    print(f"  π = {PI:.8f}   "
          f"|Δ_c A(4) − π| = {abs(finite_step(4,'central')-PI):.2e}")
    print()
    print(f"  {N} bodies, T = {T:.1f}, dt = {dt:.3f}, "
          f"resolution window = 1.20")
    print(f"  resolved at g_4 = (A(4), A(5)) = "
          f"({grid[3,0]:.4f}, {grid[3,1]:.4f}):")
    for k in range(N):
        status = "✓ RESOLVED" if resolved[k] else "·  unresolved"
        print(f"    body {k+1}:  clock={Ch[-1,k]:.3f}  "
              f"final=({Xh[-1,k]:.3f},{Yh[-1,k]:.3f})  {status}")
    print()

    fig = plt.figure(figsize=(18, 13))

    # (a) trajectories in (x, y) with finite-step grid
    ax1 = fig.add_subplot(2, 2, 1)
    for n in range(6):
        gx, gy = grid[n]
        if n == 3:      # n=4
            ax1.scatter(gx, gy, s=350, marker="*", color="red",
                        edgecolor="k", linewidth=1.5, zorder=10,
                        label=f"g₄ = (A(4),A(5))  ·  ΔcA(4)=π−ε")
        else:
            ax1.scatter(gx, gy, s=90, color="gray",
                        edgecolor="k", zorder=4)
            ax1.annotate(f"g{n+1}", (gx, gy), xytext=(5, 5),
                         textcoords="offset points", fontsize=9)
    for k in range(N):
        c = cmap(k % 10)
        ax1.plot(Xh[:, k], Yh[:, k], color=c, lw=1.2, alpha=0.65)
        ax1.scatter(Xh[0, k], Yh[0, k], color=c, s=70, marker="o",
                    edgecolor="k", zorder=5)
        mk = "s" if resolved[k] else "X"
        ax1.scatter(Xh[-1, k], Yh[-1, k], color=c, s=150, marker=mk,
                    edgecolor="k", zorder=6)
    ax1.set_xlabel("x"); ax1.set_ylabel("y")
    ax1.set_title("(a) trajectories in (x,y)  ·  ○ start, □ resolved, "
                  "× unresolved  ·  ★ = π-resolution point")
    ax1.legend(fontsize=8, loc="best")
    ax1.grid(alpha=0.3); ax1.set_xlim(0, 12); ax1.set_ylim(0, 14)

    # (b) finite-step clock
    ax2 = fig.add_subplot(2, 2, 2)
    for k in range(N):
        c = cmap(k % 10)
        ls = "--" if resolved[k] else "-"
        ax2.plot(t_arr, Ch[:, k], color=c, lw=1.4, ls=ls,
                 label=f"body {k+1}")
    ax2.axhline(4.0, color="red", ls=":", lw=1.6,
                label="n = 4  →  π recovered")
    ax2.set_xlabel("t"); ax2.set_ylabel("clock  n$_k$")
    ax2.set_title("(b) finite-step clock  ·  rate ∝ Δ$_f$A(n)·(1+field)")
    ax2.legend(fontsize=7, ncol=2, loc="best")
    ax2.grid(alpha=0.3); ax2.set_ylim(0.9, 4.1)

    # (c) Q,P trace plane toward g_4
    ax3 = fig.add_subplot(2, 2, 3)
    g4 = grid[3]
    for k in range(N):
        c = cmap(k % 10)
        step = max(1, len(Xh) // 60)
        Qs = np.array([q_pair(Xh[s, k], Yh[s, k], g4[0], g4[1])
                       for s in range(0, len(Xh), step)])
        Ps = np.array([p_pair(Xh[s, k], Yh[s, k], g4[0], g4[1])
                       for s in range(0, len(Xh), step)])
        ax3.plot(Qs, Ps, color=c, lw=1.0, alpha=0.7)
        mk = "s" if resolved[k] else "X"
        ax3.scatter([Qs[-1]], [Ps[-1]], color=c, s=110, marker=mk,
                    edgecolor="k", zorder=6)
    ax3.axhline(0, color="k", lw=0.4)
    ax3.axvline(0, color="k", lw=0.4)
    ax3.set_xlabel("Q = Re tr M(x$_k$, g₄)")
    ax3.set_ylabel("P = Im tr M(x$_k$, g₄)")
    ax3.set_title("(c) body flow in (Q,P) trace plane toward g₄")
    ax3.grid(alpha=0.3)

    # (d) stereographic S^3 → R^3
    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    for k in range(N):
        c = cmap(k % 10)
        step = max(1, len(Xh) // 120)
        pts = np.array([project(Xh[s, k], Yh[s, k])
                        for s in range(0, len(Xh), step)])
        ax4.plot(pts[:, 0], pts[:, 1], pts[:, 2],
                 color=c, lw=1.0, alpha=0.75)
        ax4.scatter([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]],
                    color=c, s=90, edgecolor="k", zorder=5)
    p4 = project(*g4)
    ax4.scatter([p4[0]], [p4[1]], [p4[2]], s=400, marker="*",
                color="red", edgecolor="k", linewidth=1.6,
                zorder=10, label="π-resolved  g₄")
    ax4.set_xlabel("x"); ax4.set_ylabel("y"); ax4.set_zlabel("z")
    ax4.set_title("(d) trajectories in S³→R³ (stereographic)  ·  "
                  "lifted from p$_x$, p$_y$")
    ax4.legend(fontsize=8); ax4.set_box_aspect((1, 1, 1))

    plt.suptitle(
        "N-body resolution  ·  continuous complex surface (p$_x$, p$_y$)  ·  "
        "discrete entries = finite-step grid  ·  π re-emerges at $n{=}4$",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == "__main__":
    main()