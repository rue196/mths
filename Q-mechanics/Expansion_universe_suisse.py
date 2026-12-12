#!/usr/bin/env python3
"""
pie_suisse.py  (cosmological extension)
======================================

Smooth complex object in S^4 for smooth Poincaré (n = 4), read as the
expansion / Big Bang of the discrete tower through the stereographic
shadow.

Original panels:
    (a) complex surface S^3 → R^3
    (b) trace plane Q + iP
    (c) π-recovery at n = 4
    (d) finite-step 2-D tower

New cosmological panels:
    (e) expansion history — scale factor a(n)=|p3(n)| and
        conformal factor d(n)=1−u4(n) over cosmic time n
    (f) Big Bang 3-D shadow — trajectory of the finite-step grid
        g(n)=(A(n),A(n+1)) through R^3, colored by n, with
        Big Bang (n=1), inflation peak (n=3), and π-emergence (n=4)
        marked
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

# ------------------------------------------------------------------
PI = math.pi
E  = math.e
a  = 1.0 / (PI - E)


# ------------------------------------------------------------------
#  Finite-step grid  (unchanged)
# ------------------------------------------------------------------
def A_of_n(n: float) -> float:
    return 10.0 * a * math.sin(math.radians(n * n))


def finite_step(n: int, mode: str = "forward") -> float:
    if mode == "forward":  return A_of_n(n + 1) - A_of_n(n)
    if mode == "backward": return A_of_n(n) - A_of_n(n - 1)
    if mode == "central":  return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))
    raise ValueError(mode)


# ------------------------------------------------------------------
#  Complex lift  p_x, p_y  and stereographic shadow  (unchanged)
# ------------------------------------------------------------------
def M_diag(x: float, y: float):
    if x <= 0 or y <= 0:
        return 0j, 0j
    lx, ly = math.log(x), math.log(y)
    return (complex(math.cos(lx), math.sin(lx)) / x,
            complex(math.cos(ly), math.sin(ly)) / y)


def M_trace(x: float, y: float) -> complex:
    px, py = M_diag(x, y)
    return px + py


def Q_of(x, y): return M_trace(x, y).real
def P_of(x, y): return M_trace(x, y).imag


def to_S3(x: float, y: float) -> np.ndarray:
    px, py = M_diag(x, y)
    v = np.array([px.real, px.imag, py.real, py.imag], dtype=float)
    n = np.linalg.norm(v)
    return np.array([0., 0., 0., 1.]) if n < 1e-12 else v / n


def stereo_S3(v: np.ndarray, eps: float = 5e-3) -> np.ndarray:
    u1, u2, u3, u4 = v
    d = 1.0 - u4
    if abs(d) < eps:
        d = eps if d >= 0 else -eps
    return np.array([u1 / d, u2 / d, u3 / d])


def project(x: float, y: float) -> np.ndarray:
    return stereo_S3(to_S3(x, y))


# ------------------------------------------------------------------
#  Continuous surface  (unchanged)
# ------------------------------------------------------------------
def continuous_surface(nu=90, nv=90,
                       x_range=(0.5, 12.0), y_range=(0.5, 12.0),
                       warp=0.10):
    u = np.linspace(0, 1, nu); v = np.linspace(0, 1, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    Uw = U + warp * np.sin(2 * PI * V + 0.4) + 0.04 * np.cos(4 * PI * U + 0.9)
    Vw = V + warp * np.sin(2 * PI * U + 1.2) + 0.04 * np.cos(4 * PI * V + 0.2)
    Xp = np.clip(x_range[0] + (x_range[1] - x_range[0]) * Uw, 0.01, None)
    Yp = np.clip(y_range[0] + (y_range[1] - y_range[0]) * Vw, 0.01, None)
    P3 = np.zeros((nu, nv, 3)); Qg = np.zeros((nu, nv)); Pg = np.zeros((nu, nv))
    for i in range(nu):
        for j in range(nv):
            x, y = float(Xp[i, j]), float(Yp[i, j])
            P3[i, j] = project(x, y)
            tr = M_trace(x, y)
            Qg[i, j], Pg[i, j] = tr.real, tr.imag
    return P3, Qg, Pg, Xp, Yp


def finite_step_points(n_max=6):
    pts = []
    for n in range(1, n_max + 1):
        An, An1 = A_of_n(n), A_of_n(n + 1)
        pts.append(dict(n=n, x=An, y=An1, p3=project(An, An1),
                        step_f=finite_step(n, "forward"),
                        step_c=finite_step(n, "central") if n >= 2 else None))
    return pts


# ------------------------------------------------------------------
#  NEW · cosmology helpers
# ------------------------------------------------------------------
def cosmology_trajectory(n_start: float = 0.5, n_end: float = 15.0,
                         samples: int = 500):
    """
    Continuous trajectory g(t) = (A(t), A(t+1)) for t ∈ [n_start, n_end].
    Returns t_arr, p3_arr, r_arr (scale factor), d_arr (conformal factor),
    u4_arr.
    """
    t_arr  = np.linspace(n_start, n_end, samples)
    p3_arr = np.zeros((samples, 3))
    r_arr  = np.zeros(samples)
    d_arr  = np.zeros(samples)
    u4_arr = np.zeros(samples)
    for i, t in enumerate(t_arr):
        x = max(A_of_n(t),     1e-6)
        y = max(A_of_n(t + 1), 1e-6)
        v  = to_S3(x, y)
        u4 = v[3]
        d  = 1.0 - u4
        if abs(d) < 5e-3:
            d = 5e-3 if d >= 0 else -5e-3
        p3_arr[i] = np.array([v[0] / d, v[1] / d, v[2] / d])
        r_arr[i]  = np.linalg.norm(p3_arr[i])
        d_arr[i]  = d
        u4_arr[i] = u4
    return t_arr, p3_arr, r_arr, d_arr, u4_arr


# ------------------------------------------------------------------
#  Plotting helpers  (original, unchanged)
# ------------------------------------------------------------------
def _clip(a, lim=8.0): return np.clip(a, -lim, lim)


def plot_surface_R3(ax, P3, alpha=0.28):
    X, Y, Z = P3[..., 0], P3[..., 1], P3[..., 2]
    R = np.sqrt(X * X + Y * Y + Z * Z)
    cmap = plt.get_cmap("viridis")
    col = cmap((R - R.min()) / (R.max() - R.min() + 1e-12))
    ax.plot_surface(_clip(X), _clip(Y), _clip(Z), facecolors=col,
                    rstride=3, cstride=3, alpha=alpha,
                    linewidth=0, antialiased=True)
    ax.plot_wireframe(_clip(X), _clip(Y), _clip(Z),
                      rstride=10, cstride=10, color="k",
                      alpha=0.12, linewidth=0.3)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_box_aspect((1, 1, 1))


def plot_discrete_R3(ax, pts):
    for p in pts:
        x, y, z = _clip(np.array(p["p3"]))
        if p["n"] == 4:
            ax.scatter([x], [y], [z], color="#e74c3c", s=170,
                       edgecolor="k", linewidth=1.5, zorder=10)
            ax.text(x, y, z + 0.3, "  n=4 · π", color="#c0392b",
                    fontsize=10, fontweight="bold")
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
    ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)
    ax.set_xlabel(r"$Q = \mathrm{Re}(\mathrm{tr}\,M)$")
    ax.set_ylabel(r"$P = \mathrm{Im}(\mathrm{tr}\,M)$")
    ax.set_title(r"Trace plane $Q + iP$  ·  finite-step points overlaid")
    ax.grid(alpha=0.3)


def plot_pi_recovery(ax):
    ns = np.arange(1, 10)
    sf = np.array([finite_step(n, "forward") for n in ns])
    sc = np.array([finite_step(n, "central") for n in ns])
    ax.plot(ns, sf, "o-", color="#3498db", lw=1.4, label=r"$\Delta_f A(n)$")
    ax.plot(ns, sc, "s-", color="#8e44ad", lw=1.4, label=r"$\Delta_c A(n)$")
    ax.axhline(PI, color="#e74c3c", ls="--", lw=1.2, label=r"$\pi$")
    ax.axhspan(PI - 3e-3, PI + 3e-3, color="#e74c3c", alpha=0.10,
               label=r"$\pi \pm 3\times 10^{-3}$")
    ax.scatter([4], [sc[3]], color="#e74c3c", s=150,
               edgecolor="k", linewidth=1.3, zorder=10)
    ax.annotate(r"$\Delta_c A(4) = \pi - \varepsilon$",
                xy=(4, sc[3]), xytext=(5.0, 3.6),
                arrowprops=dict(arrowstyle="->", color="#e74c3c"),
                fontsize=10, color="#c0392b")
    ax.set_xlabel("n"); ax.set_ylabel(r"$\Delta A(n)$")
    ax.set_title(r"Discrete $\pi$-recovery at $n=4$")
    ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.3)


def plot_tower(ax, n_layers=8, nu=22, nv=22):
    z = 0.0; cmap = plt.get_cmap("plasma")
    for n in range(1, n_layers + 1):
        scale = A_of_n(n); dz = finite_step(n, "forward"); z += dz
        U, V = np.meshgrid(np.linspace(0, 1, nu),
                           np.linspace(0, 1, nv), indexing="ij")
        Uw = U + 0.10 * np.sin(2 * PI * V + 0.3 * n)
        Vw = V + 0.10 * np.sin(2 * PI * U + 0.2 * n)
        X = scale * (Uw - 0.5); Y = scale * (Vw - 0.5)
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
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_zlabel(r"z = $\sum\Delta A$")
    ax.set_title("Finite-step 2D grid  ·  $n=4$ in red")


# ------------------------------------------------------------------
#  NEW · cosmological panels
# ------------------------------------------------------------------
def plot_expansion_history(ax, t_arr, r_arr, d_arr):
    # era shading
    ax.axvspan(t_arr.min(), 1.0, color="#f1c40f", alpha=0.12, zorder=0)
    ax.axvspan(1.0, 3.0,        color="#e67e22", alpha=0.08, zorder=0)
    ax.axvspan(3.0, 4.0,        color="#e74c3c", alpha=0.08, zorder=0)

    # scale factor r(n)
    ax.plot(t_arr, r_arr, color="#c0392b", lw=2.0,
            label=r"$a(n) = |p_3(n)|$  (scale factor)", zorder=3)
    for n_lab, col, lbl, off in [
        (1, "#f39c12", "Big Bang",          ( 0.8,  0.18)),
        (3, "#e67e22", "Inflation peak",    (-1.8,  0.10)),
        (4, "#e74c3c", r"$\pi$-emergence",  ( 1.5, -0.20)),
    ]:
        i = np.argmin(np.abs(t_arr - n_lab))
        ax.scatter([t_arr[i]], [r_arr[i]], color=col, s=160,
                   edgecolor="k", linewidth=1.2, zorder=5)
        ax.annotate(lbl, xy=(t_arr[i], r_arr[i]),
                    xytext=(t_arr[i] + off[0], r_arr[i] + off[1]),
                    fontsize=9, fontweight="bold", color=col,
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    ax.set_xlabel("cosmic time  $n$")
    ax.set_ylabel(r"scale factor  $a(n)$", color="#c0392b")
    ax.tick_params(axis="y", labelcolor="#c0392b")
    ax.grid(alpha=0.3)
    ax.set_title("(e) Cosmological expansion history  ·  "
                 "$a(n)$ and conformal $d(n)$")

    # conformal factor d(n) on right axis
    ax2 = ax.twinx()
    ax2.plot(t_arr, d_arr, color="#2980b9", lw=1.6, ls="--",
             label=r"$d(n) = 1-u_4(n)$  (conformal factor)", zorder=3)
    ax2.set_ylabel(r"conformal factor  $d(n)$", color="#2980b9")
    ax2.tick_params(axis="y", labelcolor="#2980b9")

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="upper right")


def plot_expansion_3d(ax, t_arr, p3_arr):
    from matplotlib import cm
    tnorm = (t_arr - t_arr.min()) / (t_arr.max() - t_arr.min())
    colors = cm.plasma(tnorm)
    # trajectory
    for i in range(len(t_arr) - 1):
        ax.plot(p3_arr[i:i+2, 0], p3_arr[i:i+2, 1], p3_arr[i:i+2, 2],
                color=colors[i], lw=2.2, alpha=0.9, zorder=3)
    # integer markers
    for n_int in range(1, int(t_arr.max()) + 1):
        idx = np.argmin(np.abs(t_arr - n_int))
        is_pi = (n_int == 4)
        is_bb = (n_int == 1)
        sz  = 220 if is_pi else (170 if is_bb else 45)
        col = "#e74c3c" if is_pi else ("#f39c12" if is_bb else "#ecf0f1")
        ax.scatter([p3_arr[idx, 0]], [p3_arr[idx, 1]], [p3_arr[idx, 2]],
                   color=col, s=sz, edgecolor="k",
                   linewidth=1.2, zorder=10)
        lbl = f"n={n_int}" + ("  π" if is_pi else "")
        ax.text(p3_arr[idx, 0], p3_arr[idx, 1], p3_arr[idx, 2] + 0.18,
                lbl, fontsize=9 if (is_pi or is_bb) else 7,
                fontweight="bold" if (is_pi or is_bb) else "normal",
                color="#c0392b" if is_pi else
                      ("#b7950b" if is_bb else "#7f8c8d"))
    idx1 = np.argmin(np.abs(t_arr - 1))
    ax.text(p3_arr[idx1, 0], p3_arr[idx1, 1], p3_arr[idx1, 2] + 0.4,
            "  Big Bang", fontsize=10, color="#b7950b",
            fontweight="bold")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title("(f) Stereographic shadow  ·  expansion of the "
                 "finite-step tower in $\\mathbb{R}^3$")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=40)
    ax.grid(alpha=0.2)


# ------------------------------------------------------------------
def main():
    print("=" * 74)
    print("Smooth complex object in S^4  ·  cosmological reading")
    print("=" * 74)
    print(f"  a = 1/(π−e) = {a:.8f}")
    for n in range(1, 9):
        sc = finite_step(n, "central")
        print(f"  A({n}) = {A_of_n(n):>9.5f}    "
              f"Δ_f A({n}) = {finite_step(n,'forward'):>9.5f}    "
              f"Δ_c A({n}) = {sc:>9.5f}")
    print(f"  π = {PI:.8f}   |Δ_c A(4) − π| = "
          f"{abs(finite_step(4,'central') - PI):.2e}")
    print()

    # ---- cosmological history table ----
    print("Cosmological expansion history:")
    print(f"  {'n':>4s}  {'a(n)=|p3|':>12s}  {'d(n)=1−u4':>12s}  "
          f"{'u4(n)':>10s}")
    print("  " + "-" * 48)
    for n_int in range(1, 13):
        v  = to_S3(A_of_n(n_int), A_of_n(n_int + 1))
        u4 = v[3]
        d  = 1.0 - u4
        r  = np.linalg.norm(np.array([v[0] / d, v[1] / d, v[2] / d]))
        tag = (" ← Big Bang"       if n_int == 1 else
               " ← inflation peak" if n_int == 3 else
               " ← π-emergence"    if n_int == 4 else "")
        print(f"  {n_int:>4d}  {r:>12.4f}  {d:>12.4f}  "
              f"{u4:>10.4f}{tag}")
    print()

    P3, Qg, Pg, Xp, Yp = continuous_surface()
    pts = finite_step_points(n_max=6)
    t_arr, p3_arr, r_arr, d_arr, u4_arr = cosmology_trajectory(
        n_start=0.5, n_end=15.0, samples=500)

    fig = plt.figure(figsize=(18, 18))

    ax1 = fig.add_subplot(3, 2, 1, projection="3d")
    plot_surface_R3(ax1, P3); plot_discrete_R3(ax1, pts)
    ax1.set_title("(a) Smooth complex surface in $S^3$ → $\\mathbb{R}^3$ "
                  "· discrete $n$ points")

    ax2 = fig.add_subplot(3, 2, 2)
    plot_QP_plane(ax2, Qg, Pg, pts=pts)

    ax3 = fig.add_subplot(3, 2, 3)
    plot_pi_recovery(ax3)

    ax4 = fig.add_subplot(3, 2, 4, projection="3d")
    plot_tower(ax4)

    ax5 = fig.add_subplot(3, 2, 5)
    plot_expansion_history(ax5, t_arr, r_arr, d_arr)

    ax6 = fig.add_subplot(3, 2, 6, projection="3d")
    plot_expansion_3d(ax6, t_arr, p3_arr)

    plt.suptitle(
        r"Smooth complex object in $S^4$  ·  "
        r"$M(x,y) = [x^{-1};y^{-1}]\otimes[x^{i},y^{i}]$  ·  "
        r"transcendental $p_x=x^{i-1}$, $p_y=y^{i-1}$  ·  "
        r"stereographic shadow as expanding universe  ·  "
        r"$\pi$ recouped at finite-step $n=4$ (recombination)",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.show()


if __name__ == "__main__":
    main()