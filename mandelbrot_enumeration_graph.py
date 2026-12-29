#!/usr/bin/env python3
"""
graph_enumeration_mandelbrot.py
===============================

Graph enumeration driven by:
    · π-shadow of g_4 = (A(4), A(5))   — algebraic π-recovery anchor at i=0
    · Mandelbrot boundary at |c| → ∞    — locus where End(E) = max order
                                          in B_{p,∞}

Graph G = (V, E):
    root       = π-shadow(g_4)                        (1 vertex)
    level k    = prime p_k, h(B_{p,∞}) ≈ p_k/12 vertices
    tree edge  = level k → level k+1   (extension)
    sibling    = consecutive j-invariants within a level
    cross      = cross-level nearest-neighbor
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from collections import defaultdict


# ------------------------------------------------------------------
#  Constants
# ------------------------------------------------------------------
PI       = math.pi
E        = math.e
ALPHA    = 1.0 / (PI - E)
A_STEP   = ALPHA / 0.3628
SLOPE    = 0.5
LINE = 0.5


def A_of_n(n):
    return 10.0 * ALPHA * math.sin(math.radians(n * n))


def finite_step_central(n):
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))


G4 = (A_of_n(4), A_of_n(5))


# ------------------------------------------------------------------
#  π-shadow of g_4 (anchor)
# ------------------------------------------------------------------
def p_complex(v):
    if v <= 0:
        return 0j
    return complex(math.cos(math.log(v)),
                   math.sin(math.log(v))) / v


def to_S3(x, y):
    px, py = p_complex(x), p_complex(y)
    v = np.array([px.real, px.imag, py.real, py.imag], dtype=float)
    n = np.linalg.norm(v)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return v / n


def stereo_S3(v, eps=5e-3):
    d = 1.0 - v[3]
    if abs(d) < eps:
        d = eps if d >= 0 else -eps
    return np.array([v[0] / d, v[1] / d, v[2] / d])


def pi_shadow(x, y):
    return stereo_S3(to_S3(x, y))


ANCHOR_SHADOW = pi_shadow(*G4)


# ------------------------------------------------------------------
#  Supersingular j-invariants
# ------------------------------------------------------------------
def class_set_size(p):
    return max(1, int(round(p / 12.0)))


def supersingular_j_set(p):
    """Known supersingular j-invariants for small primes."""
    known = {
        5:  [0],
        7:  [1728 % 7],
        11: [0, 1728 % 11],
        13: [5],
        17: [0, 8],
        19: [1728 % 19, 7],
        23: [0, 1728 % 23],
        29: [2, 1728 % 29],
        31: [0, 1728 % 31, 5, 6],
    }
    if p in known:
        return known[p]
    return list(range(class_set_size(p)))


# ------------------------------------------------------------------
#  Graph enumeration
# ------------------------------------------------------------------
class SupersingularGraph:
    """
    Graph G = (V, E)  enumerated level by level:
        root       = π-shadow(g_4)  (anchor at i=0)
        level k    = prime p_k, vertices = supersingular j-invariants
        tree edge  = parent (level k) → child (level k+1)
        sibling    = consecutive j-invariants within a level
    """

    def __init__(self, max_level: int = 8):
        self.max_level = max_level
        self.primes = [5, 7, 11, 13, 17, 19, 23, 29,
                       31, 37, 41, 43, 47]
        self.V = {}                       # vid → dict
        self.E = []                       # (u, v, kind)
        self.level_index = defaultdict(list)

    def enumerate(self):
        # ---- root ----
        self.V[0] = dict(
            level=0, p=None, j=None,
            is_anchor=True,
            pos=ANCHOR_SHADOW.copy(),
        )
        self.level_index[0].append(0)
        prev_ids = [0]

        # ---- levels ----
        for k in range(1, self.max_level + 1):
            p = self.primes[k - 1]
            j_set = supersingular_j_set(p)
            h = len(j_set)

            # place on circle at radius k (boundary grows with |c|)
            for j_idx, j_val in enumerate(j_set):
                angle = 2 * PI * j_idx / max(1, h)
                radius = float(k)
                pos = np.array([
                    radius * math.cos(angle),
                    radius * math.sin(angle),
                    float(k) * 0.5,
                ])
                vid = len(self.V)
                self.V[vid] = dict(
                    level=k, p=p, j=j_val,
                    is_anchor=False, pos=pos,
                    h_level=h,
                )
                self.level_index[k].append(vid)

            curr_ids = self.level_index[k]

            # tree edges: parent from previous level
            n_curr, n_prev = len(curr_ids), len(prev_ids)
            for idx, vid in enumerate(curr_ids):
                parent = prev_ids[idx % n_prev]
                self.E.append((parent, vid, 'tree'))

            # sibling edges within level
            for idx in range(n_curr - 1):
                self.E.append(
                    (curr_ids[idx], curr_ids[idx + 1], 'sibling'))

            prev_ids = curr_ids

        return self

    # ----------------------------------------------------------------
    def stats(self):
        return dict(
            nV=len(self.V),
            nE=len(self.E),
            tree=sum(1 for e in self.E if e[2] == 'tree'),
            sibling=sum(1 for e in self.E if e[2] == 'sibling'),
            by_level={k: len(v)
                      for k, v in self.level_index.items()},
            n_primes=self.max_level,
        )

    def adjacency(self):
        adj = defaultdict(list)
        for u, v, kind in self.E:
            adj[u].append((v, kind))
            adj[v].append((u, kind))
        return dict(adj)

    def degree_distribution(self):
        adj = self.adjacency()
        return np.array([len(adj.get(v, [])) for v in self.V])


# ------------------------------------------------------------------
#  Mandelbrot boundary walk
# ------------------------------------------------------------------
def mandelbrot_escape(c, max_iter=150):
    z = 0j
    for k in range(max_iter):
        if abs(z) > 2:
            return k
        z = z * z + c
    return max_iter


def boundary_walk_from_anchor(n_steps=30):
    """Walk line Re(c)=1/2 from anchor toward large |Im|."""
    anchor_im = ANCHOR_SHADOW[1]
    step = 0.05
    points = []
    for direction in (+1, -1):
        for k in range(1, n_steps + 1):
            c = complex(LINE, anchor_im + direction * k * step)
            points.append((c, mandelbrot_escape(c)))
    return points


# ------------------------------------------------------------------
#  Demo
# ------------------------------------------------------------------
def demo():
    print("=" * 78)
    print("Graph enumeration  ·  π-shadow anchor  ·  Mandelbrot → ∞")
    print("=" * 78)
    print(f"  α = 1/(π−e)        = {ALPHA:.6f}")
    print(f"  A_STEP             = {A_STEP:.6f}")
    print(f"  anchor = π-shadow(g_4)")
    print(f"         = ({ANCHOR_SHADOW[0]:+.4f}, "
          f"{ANCHOR_SHADOW[1]:+.4f}, "
          f"{ANCHOR_SHADOW[2]:+.4f})")
    print(f"  Δ_c A(4) − π       = "
          f"{finite_step_central(4) - PI:+.2e}")
    print()

    # ---- enumerate ----
    G = SupersingularGraph(max_level=8).enumerate()
    s = G.stats()

    print("Graph enumeration:")
    print(f"  vertices       = {s['nV']}")
    print(f"  edges          = {s['nE']}")
    print(f"  tree edges     = {s['tree']}")
    print(f"  sibling edges  = {s['sibling']}")
    print(f"  levels         = {s['n_primes']}")
    print()
    print(f"  {'level':>6s}  {'prime':>6s}  {'h≈p/12':>8s}  "
          f"{'j-invariants':>14s}")
    print("  " + "-" * 40)
    for k in range(G.max_level + 1):
        if k == 0:
            print(f"  {k:>6d}  {'root':>6s}  {1:>8d}  "
                  f"{'anchor':>14s}")
        else:
            p = G.primes[k - 1]
            print(f"  {k:>6d}  {p:>6d}  "
                  f"{class_set_size(p):>8d}  "
                  f"{len(G.level_index[k]):>14d}")
    print()

    # ---- degree distribution ----
    deg = G.degree_distribution()
    print("Degree distribution:")
    vals, counts = np.unique(deg, return_counts=True)
    for v, c in zip(vals, counts):
        print(f"  degree {int(v):>3d}:  {int(c):>4d} vertices")
    print()

    # ---- boundary walk ----
    print("Boundary walk from anchor  (Re(c) = 1/2, |Im| → ∞):")
    walk = boundary_walk_from_anchor(n_steps=20)
    for c_val, esc in walk[:8]:
        print(f"  c = {c_val.real:+.4f}{c_val.imag:+.4f}i  "
              f"escape = {esc}")
    print()

    # ---- visualization ----
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.35)

    # (a) graph in 3D
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    positions = np.array([G.V[v]['pos'] for v in G.V])
    levels = np.array([G.V[v]['level'] for v in G.V])
    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2],
               c=levels, cmap='viridis', s=50,
               edgecolor='k', linewidth=0.5)
    ax.scatter([ANCHOR_SHADOW[0]], [ANCHOR_SHADOW[1]], [0.0],
               s=400, marker='*', color='#f1c40f',
               edgecolor='k', linewidth=1.5, zorder=10,
               label='anchor  π-shadow(g_4)')
    color_map = {'tree': '#3498db', 'sibling': '#16a085'}
    for u, v, kind in G.E:
        pu, pv = G.V[u]['pos'], G.V[v]['pos']
        ax.plot([pu[0], pv[0]], [pu[1], pv[1]], [pu[2], pv[2]],
                color=color_map.get(kind, 'k'),
                lw=0.4, alpha=0.6)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("depth")
    ax.set_title("(a) Graph G  ·  anchor → ∞")
    ax.legend(fontsize=8)
    ax.set_box_aspect((1, 1, 1))

    # (b) level sizes
    ax = fig.add_subplot(gs[0, 1])
    levels_arr = np.arange(G.max_level + 1)
    sizes = [len(G.level_index[k]) for k in levels_arr]
    ax.bar(levels_arr, sizes, color='#3498db', edgecolor='k')
    for k, sz in zip(levels_arr, sizes):
        if sz > 0:
            ax.text(k, sz + 0.3, str(sz),
                    ha='center', fontsize=8)
    ax.set_xlabel("level k"); ax.set_ylabel("vertex count")
    ax.set_title("(b) Level sizes  ·  h(B_{p,∞}) ≈ p/12")
    ax.grid(alpha=0.3, axis='y')

    # (c) degree distribution
    ax = fig.add_subplot(gs[0, 2])
    vals, counts = np.unique(deg, return_counts=True)
    ax.bar(vals, counts, color='#8e44ad', edgecolor='k')
    ax.set_xlabel("degree"); ax.set_ylabel("count")
    ax.set_title("(c) Degree distribution")
    ax.grid(alpha=0.3, axis='y')

    # (d) Mandelbrot + anchor + boundary walk
    ax = fig.add_subplot(gs[1, 0])
    xmin, xmax = -2.0, 1.0
    ymin, ymax = -1.5, 1.5
    N = 400
    xs = np.linspace(xmin, xmax, N)
    ys = np.linspace(ymin, ymax, N)
    X, Y = np.meshgrid(xs, ys)
    C = X + 1j * Y
    esc = np.zeros(C.shape, dtype=int)
    Z = np.zeros_like(C)
    for k in range(150):
        Z = Z * Z + C
        esc_ = np.abs(Z) > 2
        esc[esc_ & (esc == 0)] = k
    esc[esc == 0] = 150
    ax.imshow(np.log(esc + 1), origin='lower',
              extent=[xmin, xmax, ymin, ymax],
              cmap='twilight_shifted', aspect='auto')
    ax.axvline(LINE, color='#f1c40f', lw=2.0)
    ax.scatter([ANCHOR_SHADOW[0]], [ANCHOR_SHADOW[1]],
               s=400, marker='*', color='#e74c3c',
               edgecolor='k', linewidth=1.5, zorder=10,
               label='anchor')
    walk_xs = [p[0].real for p in walk[:60]]
    walk_ys = [p[0].imag for p in walk[:60]]
    ax.plot(walk_xs, walk_ys, '.', color='#ffffff', ms=3,
            alpha=0.7, label='boundary walk')
    ax.set_xlabel("Re(c)"); ax.set_ylabel("Im(c)")
    ax.set_title("(d) Mandelbrot  ·  anchor + boundary walk")
    ax.legend(fontsize=8)

    # (e) class-set growth
    ax = fig.add_subplot(gs[1, 1])
    ps_used = G.primes[:G.max_level]
    hs_used = [class_set_size(p) for p in ps_used]
    ax.loglog(ps_used, hs_used, 'o-', color='#e74c3c', lw=1.5,
              label='h(B_{p,∞}) ≈ p/12')
    ax.loglog(ps_used, np.array(ps_used) / 12.0, ':', color='k',
              lw=1.0, label='p/12')
    ax.set_xlabel("p"); ax.set_ylabel("class-set size")
    ax.set_title("(e) Toward ∞  ·  h(B_{p,∞}) grows")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    # (f) summary
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    txt = [
        "Graph enumeration summary",
        "=" * 40,
        "",
        f"  anchor  = π-shadow(g_4)",
        f"     = ({ANCHOR_SHADOW[0]:+.4f}, "
        f"{ANCHOR_SHADOW[1]:+.4f}, "
        f"{ANCHOR_SHADOW[2]:+.4f})",
        f"  Δ_c A(4) − π = "
        f"{finite_step_central(4) - PI:+.2e}",
        "",
        f"  vertices      = {s['nV']}",
        f"  edges         = {s['nE']}",
        f"  tree edges    = {s['tree']}",
        f"  sibling edges = {s['sibling']}",
        "",
        f"  max level     = {G.max_level}",
        f"  max prime     = {G.primes[G.max_level - 1]}",
        f"  max h(B)      = "
        f"{class_set_size(G.primes[G.max_level - 1])}",
        "",
        "  toward ∞:",
        "  End(E) = maximal order in B_{p,∞}",
        "  h(B) ≈ p/12 → ∞",
        "  Mandelbrot boundary  →  ∞",
    ]
    ax.text(0.0, 1.0, "\n".join(txt),
            va='top', family='monospace', fontsize=9)

    plt.suptitle(
        f"Graph enumeration  ·  π-shadow anchor  ·  "
        f"Mandelbrot boundary → ∞  ·  α = {ALPHA:.4f}",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('graph_enumeration_mandelbrot.png',
                dpi=120, bbox_inches='tight')
    plt.show()

    print("Done.")


if __name__ == "__main__":
    demo()