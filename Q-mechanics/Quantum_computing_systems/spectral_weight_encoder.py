#!/usr/bin/env python3
"""
spectral_weight_codec.py
========================

Weights → negative real algebraic O(K) C[i] array → positive L-plane
transcendental b_i → unpacked in O(M) via M(x, y) trace inversion.

Encoding layers
---------------
ALGEBRAIC (negative real, O(K) array):
    C[i] = −|w_i| · H_{|i|+1}                  (i = 1..K)
    α_i  = α_min + (α_max − α_min) · i / K     (linear interpolation)

TRANSCENDENTAL (positive in L-plane):
    b[i] = α_i · F(|i|),   F = μ*H             (positive for F > 0)
    p[i] = b[i]² / (a[i]² + b[i]²)             (transcendental probability)

M(x, y) TWO-POINT MATRIX (unpacking tool):
    M(x, y) = [x⁻¹; y⁻¹] ⊗ [xⁱ, yⁱ]            (i = imaginary unit)
    tr M(x, y) = x⁻¹ e^{i ln x} + y⁻¹ e^{i ln y} = Q + iP

ENCODE:
    x = |weight|,  y = α_i
    (Q, P) = tr M(|weight|, α_i)

DECODE  (O(M), each inversion O(1) closed-form):
    given (Q, P) and known y = α_i:
        target = (Q + iP) − y⁻¹ e^{i ln y}
        recover  x  via  x = 1/|target|   (branch k=0)
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
# Constants
# ============================================================
PI = math.pi
E = math.e
ALPHA_MIN = 0.3628
ALPHA_MAX = 1.0 / (PI - E)
GAMMA = 0.5772156649015329


# ============================================================
# 1. Sieve + harmonic numbers + F = μ*H  (O(K log K))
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
    H = np.zeros(K + 1, dtype=float)
    if K >= 1:
        H[1] = 1.0
    for n in range(2, K + 1):
        H[n] = H[n - 1] + 1.0 / n
    return H


def mu_convolution_H(K: int):
    mu = mobius_sieve(K)
    H = harmonic_numbers(K)
    F = np.zeros(K + 1, dtype=float)
    for d in range(1, K + 1):
        if mu[d] == 0: continue
        md = int(mu[d])
        for m in range(1, K // d + 1):
            F[d * m] += md * H[m]
    return F, mu, H


# ============================================================
# 2. Two-point matrix M(x, y) trace
# ============================================================
def M_trace(x: float, y: float) -> complex:
    """
    M(x, y) = [x⁻¹; y⁻¹] ⊗ [xⁱ, yⁱ]   (i = imaginary unit)

    tr M = x⁻¹ e^{i ln x} + y⁻¹ e^{i ln y} = Q + iP
    """
    if x <= 0 or y <= 0:
        return 0j
    p_x = complex(math.cos(math.log(x)), math.sin(math.log(x))) / x
    p_y = complex(math.cos(math.log(y)), math.sin(math.log(y))) / y
    return p_x + p_y


def solve_M_x(Q: float, P: float, y: float,
              max_iter: int = 20, tol: float = 1e-12) -> float:
    """
    Solve tr M(x, y) = Q + iP for x, given y.  O(1) closed-form
    with Newton refinement for non-exact input.

    Exact case (from valid encoder):
        target := (Q + iP) − y⁻¹ e^{i ln y}   =  x⁻¹ e^{i ln x}
        |target| = 1/x                        ⇒  x = 1/|target|
        arg(target) = ln x  (branch k=0)      ⇒  consistent

    Inconsistent case (noisy / arbitrary input):
        least-squares x via Newton on  ‖target − x⁻¹ e^{i ln x}‖².
    """
    if y <= 0:
        return 1.0

    p_y = complex(math.cos(math.log(y)), math.sin(math.log(y))) / y
    target = complex(Q, P) - p_y

    R = abs(target)
    if R < 1e-30:
        return 1.0

    # Closed-form: x = 1/|target|
    x0 = 1.0 / R
    if not math.isfinite(x0) or x0 <= 0:
        return 1.0

    # Newton refine for noisy input
    for _ in range(max_iter):
        if x0 <= 0:
            break
        try:
            lnx = math.log(x0)
            px = complex(math.cos(lnx), math.sin(lnx)) / x0
        except (ValueError, OverflowError):
            break
        resid = px - target
        if abs(resid) < tol:
            break
        # d/dx p_x = p_x · (i − 1) / x
        dpx = px * complex(-1, 1) / x0
        if abs(dpx) < 1e-30:
            break
        dx = resid / dpx
        if abs(dx) > 1.0:
            dx = dx / abs(dx)  # dampen
        x0 = x0 - dx.real

    return x0


# ============================================================
# 3. Bloch state from a weight
# ============================================================
@dataclass
class BlochState:
    """Bloch state at position i, encoding a single weight."""
    i: int
    alpha_i: float          # linear interpolation
    a: float                # algebraic amplitude (negative)
    b: float                # transcendental amplitude (L-plane)
    y_b: float              # Bloch y
    z_b: float              # Bloch z
    p_trans: float          # transcendental probability
    Q: float                # M(x, y) trace real part
    P: float                # M(x, y) trace imag part
    weight: float           # original weight (positive)
    L_plane: bool           # True


def alpha_i(i: int, K: int,
            alpha_min: float = ALPHA_MIN,
            alpha_max: float = ALPHA_MAX) -> float:
    frac = max(0.0, min(abs(i) / float(K), 1.0))
    return alpha_min + (alpha_max - alpha_min) * frac


def make_bloch_state(i: int, K: int, weight: float,
                     H: np.ndarray, F: np.ndarray,
                     alpha_min: float = ALPHA_MIN,
                     alpha_max: float = ALPHA_MAX) -> BlochState:
    """
    Construct the Bloch state encoding one positive weight at position i.
    """
    a_i = alpha_i(i, K, alpha_min, alpha_max)
    H_val = float(H[i]) if i < len(H) else math.log(i) + GAMMA
    F_val = float(F[i]) if i < len(F) else 0.0

    # ALGEBRAIC: negative real, scaled by weight magnitude
    a = -abs(weight) * H_val

    # TRANSCENDENTAL: positive in L-plane (uses |F|)
    b = a_i * abs(F_val)

    # Bloch coordinates
    n2 = a * a + b * b
    if n2 > 0:
        y_b = -2.0 * a * b / n2      # > 0 since a<0, b>0
        z_b = (a * a - b * b) / n2
    else:
        y_b, z_b = 0.0, 1.0
    p_trans = (1.0 - z_b) / 2.0

    # M(x, y) trace with x = |weight|, y = α_i
    tr = M_trace(abs(weight), a_i)
    Q, P = tr.real, tr.imag

    return BlochState(
        i=i, alpha_i=a_i, a=a, b=b,
        y_b=y_b, z_b=z_b, p_trans=p_trans,
        Q=Q, P=P, weight=weight, L_plane=True,
    )


# ============================================================
# 4. Codec
# ============================================================
class SpectralWeightCodec:
    """
    Encodes a weight vector into an O(K) algebraic C[i] array plus
    transcendental L-plane embeddings; decodes in O(M) via M(x, y).
    """

    def __init__(self, K: int = 128,
                 alpha_min: float = ALPHA_MIN,
                 alpha_max: float = ALPHA_MAX):
        self.K = K
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.F, self.mu, self.H = mu_convolution_H(K + 3)

    # ---- encode ----
    def encode(self, weights: List[float]) -> Dict:
        M = len(weights)
        if M > self.K:
            raise ValueError(f"Too many weights ({M}) for K={self.K}")
        if any(w <= 0 for w in weights):
            raise ValueError("Weights must be positive (L-plane convention)")

        C, b, Q_list, P_list, alphas, states = [], [], [], [], [], []
        for j, w in enumerate(weights):
            i = j + 1
            st = make_bloch_state(i, self.K, w, self.H, self.F,
                                  self.alpha_min, self.alpha_max)
            C.append(st.a)
            b.append(st.b)
            Q_list.append(st.Q)
            P_list.append(st.P)
            alphas.append(st.alpha_i)
            states.append(st)

        return {
            'C': C, 'b': b,
            'Q': Q_list, 'P': P_list,
            'alphas': alphas,
            'states': states,
            'M': M, 'K': self.K,
            'weights': list(weights),
        }

    # ---- decode ----
    def decode(self, encoded: Dict) -> List[float]:
        """
        Unpack in O(M): each weight is O(1) via closed-form inverse
        of tr M(x, α_i) = Q + iP.
        """
        M = encoded['M']
        Q_list = encoded['Q']
        P_list = encoded['P']
        alphas = encoded['alphas']

        out = []
        for j in range(M):
            x = solve_M_x(Q_list[j], P_list[j], alphas[j])
            out.append(x)
        return out

    # ---- round-trip ----
    def round_trip(self, weights: List[float]) -> Dict:
        enc = self.encode(weights)
        dec = self.decode(enc)
        errs = [abs(w - d) for w, d in zip(weights, dec)]
        return {
            'encoded': enc,
            'decoded': dec,
            'errors': errs,
            'max_error': max(errs) if errs else 0.0,
            'perfect': (max(errs) < 1e-8) if errs else True,
        }


# ============================================================
# 5. Verification
# ============================================================
def verify_M_identities():
    """Sanity checks: trace identity, algebraic/transcendental split."""
    print("  M(x, y) trace identity  tr M = p_x + p_y")
    for (x, y) in [(1.0, 1.0), (2.0, 0.5), (3.0, 1.5)]:
        tr = M_trace(x, y)
        px = complex(math.cos(math.log(x)), math.sin(math.log(x))) / x
        py = complex(math.cos(math.log(y)), math.sin(math.log(y))) / y
        err = abs(tr - (px + py))
        print(f"    M({x}, {y}): |err| = {err:.2e}")

    print()
    print("  Algebraic / transcendental split")
    print("    Re(tr M) = x⁻¹cos(ln x) + y⁻¹cos(ln y)  = Q  (algebraic shadow)")
    print("    Im(tr M) = x⁻¹sin(ln x) + y⁻¹sin(ln y)  = P  (transcendental)")
    print()


# ============================================================
# 6. Visualization
# ============================================================
def visualize(codec: SpectralWeightCodec, rt: Dict, weights: List[float]):
    enc = rt['encoded']
    dec = rt['decoded']
    states = enc['states']
    M = enc['M']

    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    xs = np.arange(1, M + 1)
    alphas = np.array(enc['alphas'])
    C_arr = np.array(enc['C'])
    b_arr = np.array(enc['b'])
    Q_arr = np.array(enc['Q'])
    P_arr = np.array(enc['P'])
    y_arr = np.array([s.y_b for s in states])
    z_arr = np.array([s.z_b for s in states])
    p_trans = np.array([s.p_trans for s in states])
    errs = np.array(rt['errors'])

    # (a) Algebraic C[i] storage
    ax = fig.add_subplot(gs[0, 0])
    ax.bar(xs, C_arr, color='#2c3e50', width=0.7, edgecolor='k')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('position i'); ax.set_ylabel('C[i] = −w_i · H_{i+1}')
    ax.set_title('(a) Algebraic storage C[i] (negative real, O(K))',
                 fontsize=9)
    ax.grid(alpha=0.3)

    # (b) Linear interpolation α_i
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(xs, alphas, 'o-', color='#8e44ad', lw=1.5, ms=6)
    ax.axhline(ALPHA_MIN, color='k', ls=':', lw=0.8,
               label=f'α_min={ALPHA_MIN}')
    ax.axhline(ALPHA_MAX, color='k', ls='--', lw=0.8,
               label=f'α_max≈{ALPHA_MAX:.3f}')
    ax.set_xlabel('position i'); ax.set_ylabel('α_i')
    ax.set_title('(b) Linear interpolation α_i = α_min + Δ·i/K',
                 fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # (c) Transcendental embeddings b_i
    ax = fig.add_subplot(gs[0, 2])
    ax.bar(xs, b_arr, color='#e74c3c', width=0.7, edgecolor='k')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('position i'); ax.set_ylabel('b_i = α_i · |F(i)|')
    ax.set_title('(c) Transcendental embedding (positive, L-plane)',
                 fontsize=9)
    ax.grid(alpha=0.3)

    # (d) Bloch coordinates (yz-plane)
    ax = fig.add_subplot(gs[1, 0])
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(t), np.sin(t), color='lightgray', lw=0.8)
    ax.scatter(y_arr, z_arr, c=xs, cmap='viridis', s=90,
               edgecolor='k', lw=0.7)
    ax.plot(y_arr, z_arr, color='#8e44ad', lw=0.5, alpha=0.4)
    for j, (yb, zb) in enumerate(zip(y_arr, z_arr)):
        ax.annotate(f'{j+1}', (yb, zb), fontsize=6, ha='center')
    ax.scatter([0], [1], s=200, marker='^', color='#16a085',
               edgecolor='k', lw=1.2)
    ax.scatter([0], [-1], s=200, marker='v', color='#e74c3c',
               edgecolor='k', lw=1.2)
    ax.set_xlabel('y_b'); ax.set_ylabel('z_b')
    ax.set_title('(d) Bloch yz-plane · L-plane states', fontsize=9)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal'); ax.grid(alpha=0.3)

    # (e) Trace plane (Q, P)
    ax = fig.add_subplot(gs[1, 1])
    sizes = 30 + 150 * p_trans / max(p_trans.max(), 1e-9)
    sc = ax.scatter(Q_arr, P_arr, c=xs, cmap='viridis',
                    s=sizes, edgecolor='k', lw=0.6)
    for j, (q, p) in enumerate(zip(Q_arr, P_arr)):
        ax.annotate(f'{j+1}', (q, p), fontsize=6, ha='center')
    ax.set_xlabel('Q = Re tr M(x, α_i)')
    ax.set_ylabel('P = Im tr M(x, α_i)')
    ax.set_title('(e) Trace plane · size ∝ p_trans', fontsize=9)
    ax.grid(alpha=0.3)
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='i')

    # (f) Round-trip errors
    ax = fig.add_subplot(gs[1, 2])
    ax.bar(xs, errs + 1e-15, color='#16a085', width=0.7, edgecolor='k')
    ax.set_yscale('log')
    ax.axhline(1e-8, color='k', ls=':', lw=0.8,
               label='perfect threshold')
    ax.set_xlabel('position i'); ax.set_ylabel('|w_i − w_i_decoded|')
    status = "✓ PERFECT" if rt['perfect'] else f"✗ max={rt['max_error']:.2e}"
    ax.set_title(f'(f) Round-trip error  ·  {status}', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.suptitle(
        f"Spectral weight codec  ·  O(K) algebraic + L-plane transc  ·  "
        f"O(M) decode via M(x, y)  ·  K={codec.K}, M={M}",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('spectral_weight_codec.png', dpi=120, bbox_inches='tight')
    plt.show()


# ============================================================
# 7. Demo
# ============================================================
def demo():
    print("=" * 78)
    print("SPECTRAL WEIGHT CODEC")
    print("  Algebraic (negative real, O(K) C[i]) + transcendental (L-plane)")
    print("  Unpacked in O(M) via M(x, y) = [x⁻¹; y⁻¹] ⊗ [xⁱ, yⁱ]")
    print("=" * 78)
    print()

    verify_M_identities()

    K = 64
    codec = SpectralWeightCodec(K=K)

    weights = [0.5, 1.0, 1.5, 2.0, 0.25, 3.0, 0.75, 0.125]
    print(f"Input weights (M={len(weights)}): {weights}")
    print()

    rt = codec.round_trip(weights)
    enc = rt['encoded']

    print(f"ALGEBRAIC C[i] (negative real, O(K)):")
    print(f"  {'i':>3} {'C[i]':>12} {'α_i':>9} {'b[i]':>10} "
          f"{'Q':>10} {'P':>10} {'p_trans':>10}")
    print("  " + "-" * 70)
    for j in range(len(weights)):
        st = enc['states'][j]
        print(f"  {st.i:>3} {enc['C'][j]:>+12.4f} {st.alpha_i:>9.4f} "
              f"{enc['b'][j]:>+10.4f} {enc['Q'][j]:>+10.4f} "
              f"{enc['P'][j]:>+10.4f} {st.p_trans:>10.4f}")
    print()

    print(f"Round-trip:")
    print(f"  Decoded    : {[round(d, 6) for d in rt['decoded']]}")
    print(f"  Max error  : {rt['max_error']:.2e}")
    print(f"  Perfect    : {rt['perfect']}")
    print()

    # O(M) complexity demonstration
    print("O(M) decode cost (each solve O(1)):")
    for scale in [10, 50, 200, 1000]:
        ws = [0.1 + 0.9 * (j % 10) / 10.0 for j in range(min(scale, K))]
        import time
        codec_big = SpectralWeightCodec(K=max(K, scale))
        t0 = time.perf_counter()
        rt_big = codec_big.round_trip(ws)
        elapsed = time.perf_counter() - t0
        print(f"  M={len(ws):>4}: {elapsed * 1e3:>7.2f} ms  "
              f"perfect={rt_big['perfect']}")
    print()

    # Checks
    print("Invariants:")
    all_alg_neg = all(c < 0 for c in enc['C'])
    all_trans_pos = all(b > 0 for b in enc['b'])
    all_L = all(st.L_plane for st in enc['states'])
    print(f"  all C[i] < 0 (negative algebraic)     : {all_alg_neg}")
    print(f"  all b[i] > 0 (positive L-plane transc): {all_trans_pos}")
    print(f"  all in L-plane                         : {all_L}")
    print()

    visualize(codec, rt, weights)
    print("Done.")


if __name__ == "__main__":
    demo()