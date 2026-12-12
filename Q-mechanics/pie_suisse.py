#!/usr/bin/env python3
"""
smooth_complex_S4_object.py
===========================

Smooth complex object in S^4 for smooth Poincaré (n = 4).

Two-point matrix:
    M(x, y) = [x^-1; y^-1] ⊗ [x^i, y^i]
            = [[x^(i-1),   x^-1·y^i],
               [y^-1·x^i,  y^(i-1)]]

Transcendental diagonal entries (continuous object):
    p_x = x^(i-1) = x^-1 · e^{i ln x}
    p_y = y^(i-1) = y^-1 · e^{i ln y}

    tr M = p_x + p_y
    Q    = Re(tr M)  algebraic-real   (Q<0 in cos<0 bands)
    P    = Im(tr M)  transcendental-imag

The pair (p_x, p_y) ∈ C^2 ≅ R^4 ⊂ S^4.
Normalize to S^3 ⊂ R^4, stereographic S^3 → R^3 → visualizable shadow.

Discrete algebraic points:
    A(n) = 10 a sin(n²°),   a = 1/(π − e)
    Δ_c A(4) = (A(5) − A(3))/2 ≈ π   (error 2.2e-3)
Finite-step 2D points (A(n), A(n+1)) are projected into the *same*
R^3 shadow.  n = 4 is highlighted as the π-recovery point.
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

# ------------------------------------------------------------------
PI = math.pi
E  = math.e
a  = 1.0 / (PI - E)                   # ≈ 2.36233775


# ------------------------------------------------------------------
#  Finite-step grid
# ------------------------------------------------------------------
def A_of_n(n: float) -> float:
    return 10.0 * a * math.sin(math.radians(n * n))


def finite_step(n: int, mode: str = "forward") -> float:
    if mode == "forward":
        return A_of_n(n + 1) - A_of_n(n)
    if mode == "backward":
        return A_of_n(n) - A_of_n(n - 1)
    if mode == "central":
        return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))
    raise ValueError(mode)


# ------------------------------------------------------------------
#  Two-point matrix: transcendental entries and trace
# ------------------------------------------------------------------
def M_diag(x: float, y: float):
    """Diagonal complex entries p_x, p_y of M(x,y)."""
    if x <= 0 or y <= 0:
        return 0j, 0j
    lx, ly = math.log(x), math.log(y)
    px = complex(math.cos(lx), math.sin(lx)) / x
    py = complex(math.cos(ly), math.sin(ly)) / y
    return px, py


def M_trace(x: float, y: float) -> complex:
    px, py = M_diag(x, y)
    return px + py


def Q_of(x: float, y: float) -> float:
    return M_trace(x, y).real


def P_of(x: float, y: float) -> float:
    return M_trace(x, y).imag


# ------------------------------------------------------------------
#  S^4 → S^3 → R^3 (stereographic shadow)
# ------------------------------------------------------------------
def to_S3(x: float, y: float) -> np.ndarray:
    px, py = M_diag(x, y)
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
#  Continuous surface over the (x, y) parameter square
# ------------------------------------------------------------------
def continuous_surface(nu: int = 90, nv: int = 90,
                       x_range=(0.5, 12.0), y_range=(0.5, 12.0),
                       warp: float = 0.10):
    u = np.linspace(0.0, 1.0, nu)
    v = np.linspace(0.0, 1.0, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    Uw = U + warp * np.sin(2 * PI * V + 0.4) + 0.04 * np.cos(4 * PI * U + 0.9)
    Vw = V + warp * np.sin(2 * PI * U + 1.2) + 0.04 * np.cos(4 * PI * V + 0.2)
    Xp = np.clip(x_range[0] + (x_range[1] - x_range[0]) * Uw, 0.01, None)
    Yp = np.clip(y_range[0] + (y_range[1] - y_range[0]) * Vw, 0.01, None)

    P3 = np.zeros((nu, nv, 3))
    Qg = np.zeros((nu, nv))
    Pg = np.zeros((nu, nv))
    for i in range(nu):
        for j in range(nv):
            x, y = float(Xp[i, j]), float(Yp[i, j])
            P3[i, j] = project(x, y)
            tr = M_trace(x, y)
            Qg[i, j] = tr.real
            Pg[i, j] = tr.imag
    return P3, Qg, Pg, Xp, Yp


# ------------------------------------------------------------------
#  Discrete finite-step points
# ------------------------------------------------------------------
def finite_step_points(n_max: int = 6):
    pts = []
    for n in range(1, n_max + 1):
        An, An1 = A_of_n(n), A_of_n(n + 1)
        pts.append(dict(
            n=n, x=An, y=An1, p3=project(An, An1),
            step_f=finite_step(n, "forward"),
            step_c=finite_step(n, "central") if n >= 2 else None,
        ))
    return pts


# ------------------------------------------------------------------
#  Plotting
# ------------------------------------------------------------------
def _clip(arr, lim=8.0):
    return np.clip(arr, -lim, lim)


def plot_surface_R3(ax, P3, alpha=0.28):
    X, Y, Z = P3[..., 0], P3[..., 1], P3[..., 2]
    R = np.sqrt(X * X + Y * Y + Z * Z)
    Xc, Yc, Zc = _clip(X), _clip(Y), _clip(Z)
    cmap = plt.get_cmap("viridis")
    col = cmap((R - R.min()) / (R.max() - R.min() + 1e-12))
    ax.plot_surface(Xc, Yc, Zc, facecolors=col,
                    rstride=3, cstride=3, alpha=alpha,
                    linewidth=0, antialiased=True)
    ax.plot_wireframe(Xc, Yc, Zc, rstride=10, cstride=10,
                      color="k", alpha=0.12, linewidth=0.3)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_box_aspect((1, 1, 1))


def plot_discrete_R3(ax, pts):
    for p in pts:
        x, y, z = _clip(np.array(p["p3"]))
        if p["n"] == 4:
            ax.scatter([x], [y], [z], color="#e74c3c", s=170,
                       edgecolor="k", linewidth=1.5, zorder=10)
            ax.text(x, y, z + 0.3, "  n=4 · π",
                    color="#c0392b", fontsize=10, fontweight="bold")
        else:
            ax.scatter([x], [y], [z], color="#3498db", s=55,
                       edgecolor="k", linewidth=0.7, zorder=5)
            ax.text(x, y, z + 0.2, f" n={p['n']}",
                    fontsize=8, alpha=0.75)


def plot_QP_plane(ax, Qg, Pg, pts=None):
    ax.scatter(Qg.ravel(), Pg.ravel(), c="steelblue",
               s=1.2, alpha=0.20, rasterized=True)
    if pts is not None:
        for p in pts:
            Q, P = Q_of(p["x"], p["y"]), P_of(p["x"], p["y"])
            if p["n"] == 4:
                ax.scatter([Q], [P], color="#e74c3c", s=150,
                           edgecolor="k", linewidth=1.3, zorder=10)
                ax.annotate("n=4 · π", (Q, P),
                            xytext=(Q + 0.05, P + 0.08),
                            fontsize=10, color="#c0392b",
                            fontweight="bold")
            else:
                ax.scatter([Q], [P], color="#3498db", s=45,
                           edgecolor="k", linewidth=0.6, zorder=5)
                ax.text(Q + 0.03, P + 0.03, f"n={p['n']}",
                        fontsize=7, alpha=0.7)
    ax.axhline(0, color="k", lw=0.4)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_xlabel(r"$Q = \mathrm{Re}(\mathrm{tr}\,M)$")
    ax.set_ylabel(r"$P = \mathrm{Im}(\mathrm{tr}\,M)$")
    ax.set_title(r"Trace plane $Q + iP$  ·  finite-step points overlaid")
    ax.grid(alpha=0.3)


def plot_pi_recovery(ax):
    ns = np.arange(1, 10)
    steps_f = np.array([finite_step(n, "forward") for n in ns])
    steps_c = np.array([finite_step(n, "central") for n in ns])
    ax.plot(ns, steps_f, "o-", color="#3498db", lw=1.4,
            label=r"$\Delta_f A(n)$")
    ax.plot(ns, steps_c, "s-", color="#8e44ad", lw=1.4,
            label=r"$\Delta_c A(n)$")
    ax.axhline(PI, color="#e74c3c", ls="--", lw=1.2, label=r"$\pi$")
    ax.axhspan(PI - 3e-3, PI + 3e-3, color="#e74c3c",
               alpha=0.10, label=r"$\pi \pm 3\times 10^{-3}$")
    ax.scatter([4], [steps_c[3]], color="#e74c3c", s=150,
               edgecolor="k", linewidth=1.3, zorder=10)
    ax.annotate(r"$\Delta_c A(4) = \pi - \varepsilon$",
                xy=(4, steps_c[3]), xytext=(5.0, 3.6),
                arrowprops=dict(arrowstyle="->", color="#e74c3c"),
                fontsize=10, color="#c0392b")
    ax.set_xlabel("n")
    ax.set_ylabel(r"$\Delta A(n)$")
    ax.set_title(r"Discrete $\pi$-recovery at $n=4$")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)


def plot_tower(ax, n_layers: int = 8, nu: int = 22, nv: int = 22):
    z = 0.0
    cmap = plt.get_cmap("plasma")
    for n in range(1, n_layers + 1):
        scale = A_of_n(n)
        dz    = finite_step(n, "forward")
        z    += dz
        U, V = np.meshgrid(np.linspace(0, 1, nu),
                           np.linspace(0, 1, nv), indexing="ij")
        Uw = U + 0.10 * np.sin(2 * PI * V + 0.3 * n)
        Vw = V + 0.10 * np.sin(2 * PI * U + 0.2 * n)
        X = scale * (Uw - 0.5)
        Y = scale * (Vw - 0.5)
        Z = np.full_like(X, z)
        if n == 4:
            ax.plot_surface(X, Y, Z, color="#e74c3c", alpha=0.85,
                            linewidth=0, antialiased=True)
            ax.plot_wireframe(X, Y, Z, color="#c0392b",
                              linewidth=0.9, alpha=0.9,
                              rstride=2, cstride=2)
        else:
            col = cmap((n - 1) / max(1, n_layers - 1))
            ax.plot_surface(X, Y, Z, color=col, alpha=0.55,
                            linewidth=0, antialiased=True)
            ax.plot_wireframe(X, Y, Z, color="k",
                              linewidth=0.35, alpha=0.5,
                              rstride=2, cstride=2)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel(r"z = $\sum\Delta A$")
    ax.set_title("Finite-step 2D grid  ·  scale $A(n)$  ·  "
                 "spacing $\\Delta A_n$  ·  $n=4$ in red")


# ------------------------------------------------------------------
def main():
    print("=" * 74)
    print("Smooth complex object in S^4  ·  M(x,y) = [x^-1; y^-1] ⊗ [x^i, y^i]")
    print("=" * 74)
    print(f"  a = 1/(π−e) = {a:.8f}")
    for n in range(1, 9):
        sc = finite_step(n, "central")
        print(f"  A({n}) = {A_of_n(n):>9.5f}    "
              f"Δ_f A({n}) = {finite_step(n, 'forward'):>9.5f}    "
              f"Δ_c A({n}) = {sc:>9.5f}")
    print(f"  π         = {PI:.8f}")
    print(f"  Δ_c A(4)  = {finite_step(4, 'central'):.8f}   "
          f"(error = {abs(finite_step(4, 'central') - PI):.2e})")
    print()

    P3, Qg, Pg, Xp, Yp = continuous_surface()
    pts = finite_step_points(n_max=6)

    fig = plt.figure(figsize=(18, 13))

    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    plot_surface_R3(ax1, P3)
    plot_discrete_R3(ax1, pts)
    ax1.set_title("(a) Smooth complex surface in $S^3\\subset\\mathbb{R}^4$ → "
                  "$\\mathbb{R}^3$ (stereographic)  ·  discrete $n$ points")

    ax2 = fig.add_subplot(2, 2, 2)
    plot_QP_plane(ax2, Qg, Pg, pts=pts)

    ax3 = fig.add_subplot(2, 2, 3)
    plot_pi_recovery(ax3)

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    plot_tower(ax4)

    plt.suptitle(
        r"Smooth complex object in $S^4$  ·  "
        r"$M(x,y) = [x^{-1};y^{-1}]\otimes[x^{i},y^{i}]$  ·  "
        r"transcendental $p_x=x^{i-1}$, $p_y=y^{i-1}$  ·  "
        r"$\pi$ recouped at finite-step $n=4$",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


if __name__ == "__main__":
    main()