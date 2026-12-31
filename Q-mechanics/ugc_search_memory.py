#!/usr/bin/env python3
"""
ugc_search_memory.py
====================

O(K log K) UGC search memory with algebraic anchors and
transcendental search probabilities.

Memory cell  x  (discrete log position):

    a_x = −H_{x+1}              algebraic anchor  (R-plane, real)
    b_x = i · α · F(x+1)        transcendental search key  (L-plane)
    h_x = g^x mod p             stored value

    F = μ * H                   O(K log K) Möbius convolution

Search probabilities (from Bloch sphere decomposition):

    P_trans(x) = |b_x|² / (a_x² + |b_x|²)   transcendental probability
    P_alg(x)   =  a_x²  / (a_x² + |b_x|²)   algebraic probability
    w_pi(x)    = exp(−(Q(x) − π)² / 2σ²)    π-recovery weight

    P(x) = w_pi(x) · P_trans(x)              combined search weight

Search:
    direct       O(1)     hash lookup in log_table
    probabilistic O(avg)  scan by decreasing P(x)
    transcendental O(log K)  binary search by b_x (sorted)
    anchor       O(log K)  binary search by a_x (sorted, monotone)
    scan         O(K)     fallback full scan

Build: O(K log K)  —  dominated by F = μ * H
"""

from __future__ import annotations
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import bisect


# ============================================================
#  Constants
# ============================================================
PI     = math.pi
E      = math.e
ALPHA  = 1.0 / (PI - E)
A_STEP = ALPHA / 0.3628
GAMMA  = 0.5772156649015329


# ============================================================
#  O(K log K) Möbius convolution  F = μ * H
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


def harmonic_numbers(K: int) -> np.ndarray:
    H = np.zeros(K + 1)
    if K >= 1: H[1] = 1.0
    for n in range(2, K + 1):
        H[n] = H[n-1] + 1.0/n
    return H


def mu_convolution_H(K: int):
    """F = μ * H in O(K log K)."""
    mu = mobius_sieve(K)
    H = harmonic_numbers(K)
    F = np.zeros(K + 1)
    for d in range(1, K + 1):
        if mu[d] == 0: continue
        md = int(mu[d])
        for m in range(1, K // d + 1):
            F[d * m] += md * H[m]
    return F, mu, H


# ============================================================
#  Finite step  ·  π-recovery
# ============================================================
def A_of_n(n: float) -> float:
    return 10.0 * ALPHA * math.sin(math.radians(n * n))


def finite_step_central(n: int) -> float:
    if n < 2:
        return 0.0
    return 0.5 * (A_of_n(n + 1) - A_of_n(n - 1))


# ============================================================
#  UGC Search Memory
# ============================================================
class UGCSearchMemory:
    """
    O(K log K) UGC search memory.

    Algebraic anchors:  a_x = −H_{x+1}
    Transcendental keys: b_x = i·α·F(x+1)
    Search probability: P_trans(x) = |b|² / (a² + b²)
    """

    def __init__(self, p: int = 89, g: int = 2,
                 precompute_fraction: float = 0.9,
                 sigma: float = 0.1):
        self.p = int(p)
        self.g = int(g)
        self.precompute_fraction = float(precompute_fraction)
        self.sigma = float(sigma)

        t0 = time.perf_counter()
        self._build()
        self.build_time_ms = (time.perf_counter() - t0) * 1e3

    def _build(self):
        """O(K log K) memory build."""
        self.n = self._mult_order(self.g, self.p)
        self.n_keep = max(1, int(self.n * self.precompute_fraction))

        # O(K log K) transcendental source
        self.F, self.mu, self.H = mu_convolution_H(self.n + 3)

        # Powers g^x mod p — O(n)
        self.powers = [1] * self.n
        for x in range(1, self.n):
            self.powers[x] = (self.powers[x-1] * self.g) % self.p
        self.log_table = {h: x for x, h in enumerate(self.powers)}

        # Cells — O(n)
        self.cells = []
        for x in range(self.n):
            n = x + 1
            H_n = float(self.H[n]) if n < len(self.H) else math.log(n) + GAMMA
            F_n = float(self.F[n]) if n < len(self.F) else 0.0

            a = -H_n                              # algebraic anchor
            b_coeff = ALPHA * F_n                 # transcendental coeff
            b_sq = b_coeff ** 2

            # Bloch probabilities
            n2 = a*a + b_sq
            if n2 > 0:
                z_b = (a*a - b_sq) / n2
                p_alg = (1 + z_b) / 2
                p_trans = (1 - z_b) / 2
            else:
                p_alg, p_trans = 1.0, 0.0

            # π-recovery weight
            Q = finite_step_central(n) if n >= 2 else 0.0
            w_pi = math.exp(-(Q - PI)**2 / (2 * self.sigma**2))

            # Combined search weight (transcendental-guided)
            P_search = w_pi * p_trans

            self.cells.append(dict(
                x=x, n=n, h=self.powers[x],
                a=a, b=b_coeff, b_sq=b_sq,
                H_n=H_n, F_n=F_n,
                z_b=z_b, p_alg=p_alg, p_trans=p_trans,
                Q=Q, w_pi=w_pi, P=P_search,
            ))

        # Normalize search probabilities
        s = sum(c['P'] for c in self.cells)
        for c in self.cells:
            c['P'] /= s if s > 0 else 1.0

        # ---- indices ----
        # transcendental: sort by b (ascending)
        self.by_b = sorted(self.cells, key=lambda c: c['b'])
        self.b_arr = np.array([c['b'] for c in self.by_b])

        # algebraic: sort by a (ascending — since a = −H, this is x-descending)
        self.by_a = sorted(self.cells, key=lambda c: c['a'])
        self.a_arr = np.array([c['a'] for c in self.by_a])

        # probability: sort by P descending
        self.by_P = sorted(self.cells, key=lambda c: -c['P'])
        self.P_arr = np.array([c['P'] for c in self.by_P])

    def _mult_order(self, g: int, p: int) -> int:
        h = 1
        for k in range(1, p):
            h = (h * g) % p
            if h == 1:
                return k
        return p - 1

    # ========================================
    #  Query methods
    # ========================================
    def search_direct(self, h_target: int):
        """O(1) hash table lookup."""
        h_target = h_target % self.p
        x = self.log_table.get(h_target)
        return (x, 1) if x is not None else (None, 0)

    def search_probabilistic(self, h_target: int, max_steps: int = None):
        """Scan cells by decreasing P(x) — O(avg), O(K) worst."""
        h_target = h_target % self.p
        if max_steps is None:
            max_steps = self.n
        for steps, cell in enumerate(self.by_P[:max_steps], 1):
            if cell['h'] == h_target:
                return cell['x'], steps
        return None, max_steps

    def search_transcendental(self, b_target: float, tolerance: float = 0.5):
        """
        Binary search by transcendental key b — O(log K).
        Returns cells whose b is within tolerance of b_target.
        """
        idx = bisect.bisect_left(self.b_arr, b_target)
        candidates = []
        for i in [idx - 1, idx, idx + 1]:
            if 0 <= i < len(self.by_b):
                cell = self.by_b[i]
                d = abs(cell['b'] - b_target)
                if d <= tolerance:
                    candidates.append((d, cell))
        candidates.sort(key=lambda t: t[0])
        return candidates

    def search_anchor(self, a_target: float, tolerance: float = 0.5):
        """
        Binary search by algebraic anchor a — O(log K).
        Since a_x = −H_{x+1} is monotone decreasing in x, this
        recovers the closest x to a_target.
        """
        idx = bisect.bisect_left(self.a_arr, a_target)
        candidates = []
        for i in [idx - 1, idx, idx + 1]:
            if 0 <= i < len(self.by_a):
                cell = self.by_a[i]
                d = abs(cell['a'] - a_target)
                if d <= tolerance:
                    candidates.append((d, cell))
        candidates.sort(key=lambda t: t[0])
        return candidates

    def search_scan(self, h_target: int):
        """O(K) full scan."""
        h_target = h_target % self.p
        for cell in self.cells:
            if cell['h'] == h_target:
                return cell['x'], cell['x'] + 1
        return None, self.n

    def search(self, h_target: int, method: str = 'auto'):
        """Multi-strategy search."""
        if method == 'direct':
            x, steps = self.search_direct(h_target)
            return dict(x=x, method='direct', steps=steps,
                        found=x is not None)
        elif method == 'probabilistic':
            x, steps = self.search_probabilistic(h_target)
            return dict(x=x, method='probabilistic', steps=steps,
                        found=x is not None)
        elif method == 'scan':
            x, steps = self.search_scan(h_target)
            return dict(x=x, method='scan', steps=steps,
                        found=x is not None)
        elif method == 'auto':
            x, steps = self.search_direct(h_target)
            if x is not None:
                return dict(x=x, method='direct', steps=steps, found=True)
            x, steps = self.search_probabilistic(h_target)
            if x is not None:
                return dict(x=x, method='probabilistic', steps=steps,
                            found=True)
            x, steps = self.search_scan(h_target)
            return dict(x=x, method='scan', steps=steps,
                        found=x is not None)
        else:
            raise ValueError(f"unknown method: {method}")

    def benchmark(self, n_queries: int = 100, seed: int = 0):
        """Benchmark all query methods."""
        rng = np.random.default_rng(seed)
        targets = rng.integers(0, self.n, size=n_queries)
        targets_h = [self.powers[int(x)] for x in targets]

        results = {}
        for method in ('direct', 'probabilistic', 'scan'):
            t0 = time.perf_counter()
            total_steps = 0
            found = 0
            for h in targets_h:
                r = self.search(int(h), method=method)
                total_steps += r['steps']
                if r['found']:
                    found += 1
            elapsed = (time.perf_counter() - t0) * 1e3
            results[method] = dict(
                time_ms=elapsed,
                found=found,
                avg_steps=total_steps / n_queries,
                n_queries=n_queries,
            )

        # Transcendental binary search: search for a random cell's b value
        t0 = time.perf_counter()
        hits = 0
        for _ in range(n_queries):
            idx = int(rng.integers(0, self.n))
            b_target = self.cells[idx]['b']
            cands = self.search_transcendental(b_target, tolerance=1e-6)
            if cands and cands[0][1]['x'] == idx:
                hits += 1
        elapsed = (time.perf_counter() - t0) * 1e3
        results['transcendental'] = dict(
            time_ms=elapsed, hits=hits, n_queries=n_queries)

        # Anchor binary search
        t0 = time.perf_counter()
        hits_a = 0
        for _ in range(n_queries):
            idx = int(rng.integers(0, self.n))
            a_target = self.cells[idx]['a']
            cands = self.search_anchor(a_target, tolerance=1e-6)
            if cands and cands[0][1]['x'] == idx:
                hits_a += 1
        elapsed = (time.perf_counter() - t0) * 1e3
        results['anchor'] = dict(
            time_ms=elapsed, hits=hits_a, n_queries=n_queries)

        return results

    def report(self):
        lines = [
            "=" * 78,
            "UGC Search Memory",
            "=" * 78,
            f"  p              = {self.p}",
            f"  g              = {self.g}",
            f"  n              = {self.n}  (order of g mod p)",
            f"  n_keep         = {self.n_keep}  (baby/giant boundary)",
            f"  build time     = {self.build_time_ms:.2f} ms  (O(K log K))",
            "",
            "  L/R plane split:",
            f"    a_x  = −H_{{x+1}}               algebraic anchor (R-plane)",
            f"    b_x  = i·α·F(x+1)             transcendental key (L-plane)",
            f"    F    = μ * H                   O(K log K)",
            "",
            "  Bloch decomposition:",
            f"    P_trans(x) = b²/(a²+b²)        transcendental probability",
            f"    P_alg(x)   = a²/(a²+b²)        algebraic probability",
            f"    w_pi(x)    = exp(−(Q−π)²/2σ²)  π-recovery weight",
            f"    P(x)       = w_pi · P_trans    search probability",
            "",
            "  Search complexity:",
            f"    direct        O(1)      hash table",
            f"    probabilistic O(avg)    P-ordered scan",
            f"    transcendental O(log K)  b-sorted binary search",
            f"    anchor        O(log K)  a-sorted binary search",
            f"    scan          O(K)      full scan",
        ]
        return "\n".join(lines)


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("UGC Search Memory  ·  O(K log K)  ·  algebraic anchors × transcendental keys")
    print("=" * 78)
    print(f"  α = 1/(π−e)  = {ALPHA:.6f}")
    print(f"  A_STEP       = {A_STEP:.6f}")
    print()

    mem = UGCSearchMemory(p=89, g=2, precompute_fraction=0.9, sigma=0.1)
    print(mem.report())
    print()

    # ---- Cell table ----
    print("First 12 memory cells:")
    print(f"  {'x':>3s}  {'n':>3s}  {'h=g^x':>7s}  {'a=-H_n':>9s}  "
          f"{'b=α·F':>9s}  {'P_trans':>8s}  {'P(x)':>10s}")
    print("  " + "-" * 58)
    for c in mem.cells[:12]:
        print(f"  {c['x']:>3d}  {c['n']:>3d}  {c['h']:>7d}  "
              f"{c['a']:>+9.4f}  {c['b']:>+9.4f}  "
              f"{c['p_trans']:>8.4f}  {c['P']:>10.6f}")
    print()

    # ---- Top-10 by search probability ----
    print("Top-10 cells by search probability P(x):")
    print(f"  {'x':>3s}  {'h':>7s}  {'a':>9s}  {'b':>9s}  "
          f"{'P_trans':>8s}  {'w_pi':>8s}  {'P(x)':>10s}")
    print("  " + "-" * 60)
    for c in mem.by_P[:10]:
        print(f"  {c['x']:>3d}  {c['h']:>7d}  "
              f"{c['a']:>+9.4f}  {c['b']:>+9.4f}  "
              f"{c['p_trans']:>8.4f}  {c['w_pi']:>8.4f}  "
              f"{c['P']:>10.6f}")
    print()

    # ---- Single-search demo ----
    print("Single search  ·  target h = g^x with known x:")
    test_targets = [0, 3, 10, 25]
    print(f"  {'x_true':>6s}  {'h':>7s}  {'direct':>8s}  "
          f"{'prob.':>8s}  {'scan':>8s}")
    print("  " + "-" * 48)
    for x_true in test_targets:
        if x_true >= mem.n:
            continue
        h = mem.powers[x_true]
        r_d = mem.search(h, 'direct')
        r_p = mem.search(h, 'probabilistic')
        r_s = mem.search(h, 'scan')
        print(f"  {x_true:>6d}  {h:>7d}  "
              f"{str(r_d['x']):>8s}  {str(r_p['x']):>8s}  "
              f"{str(r_s['x']):>8s}")
    print()

    # ---- Benchmark ----
    print("Benchmark  ·  100 queries per method:")
    bm = mem.benchmark(n_queries=100)
    print(f"  {'method':>16s}  {'time (ms)':>10s}  "
          f"{'found':>6s}  {'avg_steps':>10s}  {'complexity':>14s}")
    print("  " + "-" * 68)
    for method in ('direct', 'probabilistic', 'scan'):
        r = bm[method]
        print(f"  {method:>16s}  {r['time_ms']:>10.2f}  "
              f"{r['found']:>6d}  {r['avg_steps']:>10.2f}  "
              f"{'O(1)' if method=='direct' else 'O(avg)' if method=='probabilistic' else 'O(K)':>14s}")
    for method in ('transcendental', 'anchor'):
        r = bm[method]
        print(f"  {method:>16s}  {r['time_ms']:>10.2f}  "
              f"{r['hits']:>6d}  {'—':>10s}  {'O(log K)':>14s}")
    print()

    # ---- Transcendental pattern search demo ----
    print("Transcendental pattern search  ·  find cells with b ≈ target:")
    print(f"  {'target b':>12s}  {'found x':>8s}  {'b_x':>12s}  "
          f"{'distance':>10s}  {'P(x)':>10s}")
    print("  " + "-" * 56)
    # Pick some target b values
    for b_target in [0.0, 1.0, 2.0, -1.0, 3.5]:
        cands = mem.search_transcendental(b_target, tolerance=1.5)
        if cands:
            d, cell = cands[0]
            print(f"  {b_target:>+12.4f}  {cell['x']:>8d}  "
                  f"{cell['b']:>+12.4f}  {d:>10.4f}  "
                  f"{cell['P']:>10.6f}")
        else:
            print(f"  {b_target:>+12.4f}  {'—':>8s}  {'—':>12s}  "
                  f"{'—':>10s}  {'—':>10s}")
    print()

    # ---- Anchor pattern search demo ----
    print("Anchor pattern search  ·  find cells with a ≈ target:")
    print(f"  {'target a':>12s}  {'found x':>8s}  {'a_x':>12s}  "
          f"{'distance':>10s}")
    print("  " + "-" * 46)
    for a_target in [-1.0, -2.0, -3.0, -4.0]:
        cands = mem.search_anchor(a_target, tolerance=0.5)
        if cands:
            d, cell = cands[0]
            print(f"  {a_target:>+12.4f}  {cell['x']:>8d}  "
                  f"{cell['a']:>+12.4f}  {d:>10.4f}")
    print()

    visualize(mem, bm)
    print("Done.")


# ============================================================
#  Visualization
# ============================================================
def visualize(mem, bm):
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    xs = np.arange(mem.n)
    a_arr = np.array([c['a'] for c in mem.cells])
    b_arr = np.array([c['b'] for c in mem.cells])
    p_trans_arr = np.array([c['p_trans'] for c in mem.cells])
    p_arr = np.array([c['P'] for c in mem.cells])
    w_pi_arr = np.array([c['w_pi'] for c in mem.cells])

    # ---- (a) Bloch sphere: cell trajectory ----
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    # Bloch coordinates
    ys_b = -2.0 * a_arr * b_arr / (a_arr**2 + b_arr**2 + 1e-30)
    zs_b = (a_arr**2 - b_arr**2) / (a_arr**2 + b_arr**2 + 1e-30)
    _bloch_wireframe(ax)
    sc = ax.scatter(np.zeros_like(xs), ys_b, zs_b,
                    c=p_trans_arr, cmap='plasma', s=30,
                    edgecolor='k', linewidth=0.3)
    ax.plot(np.zeros_like(xs), ys_b, zs_b,
            color='#8e44ad', lw=0.4, alpha=0.4)
    ax.set_xlabel('x_b'); ax.set_ylabel('y_b'); ax.set_zlabel('z_b')
    ax.set_title('(a) Bloch sphere  ·  cell trajectory\n'
                 'color = P_trans (transcendental probability)')
    ax.set_box_aspect((1, 1, 1))
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.10, label='P_trans')

    # ---- (b) Anchor a_x vs transcendental b_x ----
    ax = fig.add_subplot(gs[0, 1])
    sc = ax.scatter(a_arr, b_arr, c=p_arr,
                    cmap='viridis', s=30, edgecolor='k',
                    linewidth=0.3)
    ax.axhline(0, color='k', lw=0.4)
    ax.axvline(0, color='k', lw=0.4)
    ax.set_xlabel('a = −H_{x+1}  (algebraic anchor)')
    ax.set_ylabel('b = α·F(x+1)  (transcendental key)')
    ax.set_title('(b) Memory cells in (a, b) plane\n'
                 'color = search probability P(x)')
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='P(x)')
    ax.grid(alpha=0.3)

    # ---- (c) Probability distribution ----
    ax = fig.add_subplot(gs[0, 2])
    ax.semilogy(xs, p_arr + 1e-30, 'o-', color='#e74c3c',
                ms=4, lw=0.8, alpha=0.7, label='P(x)')
    ax.semilogy(xs, p_trans_arr + 1e-30, '--', color='#3498db',
                lw=1.2, alpha=0.7, label='P_trans(x)')
    ax.set_xlabel('x  (discrete log position)')
    ax.set_ylabel('probability  (log scale)')
    ax.set_title('(c) Search probability P(x) vs x\n'
                 'π-recovery filter × transcendental probability')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')

    # ---- (d) Transcendental sort index ----
    ax = fig.add_subplot(gs[1, 0])
    b_sorted = mem.b_arr
    x_sorted = np.array([c['x'] for c in mem.by_b])
    ax.plot(b_sorted, x_sorted, '.', color='#8e44ad',
            ms=4, alpha=0.7)
    ax.axvline(0, color='k', lw=0.4)
    ax.set_xlabel('b = α·F(x+1)  (sorted)')
    ax.set_ylabel('x  (discrete log position)')
    ax.set_title('(d) Transcendental index  ·  b-sorted\n'
                 'O(log K) binary search on this index')
    ax.grid(alpha=0.3)

    # ---- (e) Anchor sort index ----
    ax = fig.add_subplot(gs[1, 1])
    a_sorted = mem.a_arr
    x_sorted_a = np.array([c['x'] for c in mem.by_a])
    ax.plot(a_sorted, x_sorted_a, '.', color='#16a085',
            ms=4, alpha=0.7)
    ax.set_xlabel('a = −H_{x+1}  (sorted)')
    ax.set_ylabel('x  (discrete log position)')
    ax.set_title('(e) Algebraic anchor index  ·  a-sorted\n'
                 'monotone in x — binary search recovers x directly')
    ax.grid(alpha=0.3)

    # ---- (f) Benchmark comparison ----
    ax = fig.add_subplot(gs[1, 2])
    methods = ['direct', 'probabilistic', 'scan']
    times = [bm[m]['time_ms'] for m in methods]
    colors = ['#16a085', '#3498db', '#e74c3c']
    bars = ax.bar(methods, times, color=colors, edgecolor='k')
    for i, (b, m) in enumerate(zip(bars, methods)):
        ax.text(i, b.get_height() + max(times) * 0.02,
                f"{bm[m]['time_ms']:.1f}ms\n"
                f"avg {bm[m]['avg_steps']:.1f} steps",
                ha='center', fontsize=8)
    ax.set_ylabel('time (ms)  for 100 queries')
    ax.set_title('(f) Search method benchmark\n'
                 'direct (O(1)) vs probabilistic (O(avg)) vs scan (O(K))')
    ax.grid(alpha=0.3, axis='y')

    plt.suptitle(
        f"UGC Search Memory  ·  O(K log K) build  ·  "
        f"a = −H anchors  ·  b = i·α·F keys  ·  α = {ALPHA:.4f}",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('ugc_search_memory.png', dpi=120, bbox_inches='tight')
    plt.show()


def _bloch_wireframe(ax):
    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 15)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_wireframe(x, y, z, color='lightgray',
                      alpha=0.2, linewidth=0.4)
    ax.plot([-1.2, 1.2], [0, 0], [0, 0], 'k-', alpha=0.3, lw=0.8)
    ax.plot([0, 0], [-1.2, 1.2], [0, 0], 'k-', alpha=0.3, lw=0.8)
    ax.plot([0, 0], [0, 0], [-1.2, 1.2], 'k-', alpha=0.3, lw=0.8)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_zlim(-1.3, 1.3)


if __name__ == "__main__":
    demo()