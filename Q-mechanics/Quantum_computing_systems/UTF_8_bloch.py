#!/usr/bin/env python3
"""
mobius_utf8_bloch_codec.py
==========================

Codec version of UTF_8_dzeta_dt.py:
  - per-vertex α_i = α_min + (α_max − α_min) · |i| / K
  - Bloch sphere encoding with L/R split (from OK_log_K_ugc_mandel.py)
  - encoder: message bytes → Bloch states
  - decoder: Bloch states → message bytes

Encoding scheme (byte b at stream position i → signed index n)
--------------------------------------------------------------
    n ∈ [−K, K] \ {0}   (bijective for K ≥ 128)
    α_i = α_min + (α_max − α_min) · |i| / K

    L-plane (n > 0):  v(+n) = −H_{|n|+1} + i·α_i·F(|n|)
    R-plane (n < 0):  v(−n) = −H_{|n|+1} − i·α_i·F(|n|)

    |ψ_i⟩ = (a|0⟩ + i·b|1⟩) / √(a² + b²)

    y_b = −2·a·b / (a² + b²)     [sign(y_b) = sign(n)]
    z_b = (a² − b²) / (a² + b²)  [encodes |n| given known α_i]

UGC edge property preserved:  Re(v(+n)) = Re(v(−n)) = −H_{|n|+1}

Decoder
-------
  Given (y_b, z_b) and position i (⇒ α_i):
    * sign(n) from sign(y_b)
    * |n| from z_b via known table {(a_mag → z_b(α_i))}
    * byte = signed_index_to_byte(n, K)
"""

from __future__ import annotations
import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


# ============================================================
#  Constants
# ============================================================
PI = math.pi
E = math.e
ALPHA = 1.0 / (PI - E)               # nominal ≈ 2.362
ALPHA_ASYM = 0.3628
A_STEP = ALPHA / ALPHA_ASYM          # ≈ 6.511
GAMMA = 0.5772156649015329

# α_i interpolation range
ALPHA_MIN = 0.50
ALPHA_MAX = 4.50

K_DEFAULT = 128                      # bijective byte encoding needs K ≥ 128


# ============================================================
#  1.  Möbius sieve + harmonic numbers + F = μ*H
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
#  2.  Per-vertex α_i
# ============================================================
def alpha_i(i: int, K: int,
            alpha_min: float = ALPHA_MIN,
            alpha_max: float = ALPHA_MAX) -> float:
    """α_i = α_min + (α_max − α_min) · |i| / K."""
    frac = max(0.0, min(abs(i) / float(K), 1.0))
    return alpha_min + (alpha_max - alpha_min) * frac


# ============================================================
#  3.  Byte ↔ signed index (bijective for K ≥ 128)
# ============================================================
def byte_to_signed_index(b: int, K: int) -> int:
    """Byte → signed index in [−K, K]\\{0}. Bijective if K ≥ 128."""
    if K >= 128:
        return (b - 128) if b < 128 else (b - 127)
    n = -K + int(round(2 * K * b / 255.0))
    return n if n != 0 else 1


def signed_index_to_byte(n: int, K: int) -> int:
    """Inverse of byte_to_signed_index (bijective if K ≥ 128)."""
    if K >= 128:
        return (n + 128) if n < 0 else (n + 127)
    return int(round((n + K) * 255 / (2 * K)))


# ============================================================
#  4.  Bloch sphere — L/R split with per-vertex α_i
# ============================================================
@dataclass
class BlochState:
    """Bloch state at stream position i."""
    i: int
    byte: int
    n: int                              # signed index
    alpha_i: float
    a: float                            # algebraic amplitude (−H)
    b: float                            # transcendental amplitude (±α_i·F)
    y_b: float                          # sign = sign(n)
    z_b: float                          # encodes |n| given α_i
    L_plane: bool                       # True iff n > 0

    def to_dict(self) -> Dict:
        return dict(i=self.i, byte=self.byte, n=self.n,
                    alpha_i=self.alpha_i, a=self.a, b=self.b,
                    y_b=self.y_b, z_b=self.z_b, L_plane=self.L_plane)


def _compute_amplitudes(n: int, alpha: float, H: np.ndarray,
                        F: np.ndarray) -> Tuple[float, float]:
    """
    Compute (a, b) for signed index n at given α.

        a = −H_{|n|+1}                        [algebraic, always < 0]
        b = +α · F(|n|)   if n > 0           [L-plane]
        b = −α · F(|n|)   if n < 0           [R-plane, negated imag]
    """
    a_mag = abs(n)
    H_val = float(H[a_mag]) if a_mag < len(H) else math.log(a_mag) + GAMMA
    F_val = float(F[a_mag]) if a_mag < len(F) else 0.0
    a = -H_val
    sign = 1.0 if n > 0 else -1.0
    b = sign * alpha * F_val
    return a, b


def _bloch_from_amplitudes(a: float, b: float) -> Tuple[float, float]:
    n2 = a * a + b * b
    if n2 <= 0.0:
        return 0.0, 1.0
    y_b = -2.0 * a * b / n2
    z_b = (a * a - b * b) / n2
    return y_b, z_b


def encode_bloch_state(byte: int, i: int, K: int,
                       H: np.ndarray, F: np.ndarray,
                       alpha_min: float = ALPHA_MIN,
                       alpha_max: float = ALPHA_MAX) -> BlochState:
    """Encode byte at position i as a Bloch state with α_i."""
    n = byte_to_signed_index(byte, K)
    a_i = alpha_i(i, K, alpha_min, alpha_max)
    a, b = _compute_amplitudes(n, a_i, H, F)
    y_b, z_b = _bloch_from_amplitudes(a, b)
    return BlochState(i=i, byte=byte, n=n, alpha_i=a_i,
                      a=a, b=b, y_b=y_b, z_b=z_b, L_plane=(n > 0))


def decode_bloch_state(state: BlochState, K: int,
                       H: np.ndarray, F: np.ndarray,
                       alpha_min: float = ALPHA_MIN,
                       alpha_max: float = ALPHA_MAX
                       ) -> Tuple[int, int, float]:
    """
    Decode a Bloch state → (byte, n, residual_error).

    The decoder knows position i → α_i (causal).  Searches |n| ∈ [1, K]
    × sign ∈ {+1, −1} for the closest (y_b, z_b) match.
    """
    a_i = state.alpha_i
    y_obs, z_obs = state.y_b, state.z_b

    best_n, best_err = 1, float('inf')
    max_mag = min(K, len(H) - 1)
    for a_mag in range(1, max_mag + 1):
        for sign in (+1, -1):
            a, b = _compute_amplitudes(sign * a_mag, a_i, H, F)
            y_e, z_e = _bloch_from_amplitudes(a, b)
            err = (y_e - y_obs) ** 2 + (z_e - z_obs) ** 2
            if err < best_err:
                best_err = err
                best_n = sign * a_mag

    byte = signed_index_to_byte(best_n, K)
    return byte, best_n, best_err


# ============================================================
#  5.  Message-level codec
# ============================================================
class BlochCodec:
    """Encode / decode messages through the per-vertex-α Bloch sphere."""

    def __init__(self, K: int = K_DEFAULT,
                 alpha_min: float = ALPHA_MIN,
                 alpha_max: float = ALPHA_MAX):
        self.K = K
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        # Pre-compute tables once (O(K log K))
        self.F, self.mu, self.H = mu_convolution_H(K + 3)

    # ---- encode ----
    def encode(self, message: str) -> List[BlochState]:
        data = message.encode('utf-8')
        return [
            encode_bloch_state(b, i, self.K, self.H, self.F,
                               self.alpha_min, self.alpha_max)
            for i, b in enumerate(data)
        ]

    # ---- decode ----
    def decode(self, states: List[BlochState]) -> str:
        out = []
        for st in states:
            byte, _, _ = decode_bloch_state(st, self.K, self.H, self.F,
                                            self.alpha_min, self.alpha_max)
            out.append(byte)
        return bytes(out).decode('utf-8', errors='replace')

    # ---- round trip with per-byte residuals ----
    def round_trip(self, message: str) -> Dict:
        states = self.encode(message)
        recovered = []
        residuals = []
        for st in states:
            byte, n, err = decode_bloch_state(
                st, self.K, self.H, self.F,
                self.alpha_min, self.alpha_max)
            recovered.append(byte)
            residuals.append(err)
        decoded = bytes(recovered).decode('utf-8', errors='replace')
        return {
            'states': states,
            'decoded': decoded,
            'residuals': residuals,
            'perfect': decoded == message,
        }


# ============================================================
#  6.  Legacy compatibility (particle cloud, ALU, fiber, etc.)
# ============================================================
def signed_value(n: int, H: np.ndarray, F: np.ndarray,
                 alpha: float) -> complex:
    """v(n) with per-call α."""
    if n == 0:
        return 0.0 + 0.0j
    a = abs(n)
    real = -(float(H[a]) if a < H.size else math.log(a) + GAMMA)
    if n < 0:
        # R-plane: negative imaginary (modified to carry sign(n))
        imag = -alpha * (float(F[a]) if a < F.size else 0.0)
        return complex(real, imag)
    imag = alpha * (float(F[a]) if a < F.size else 0.0)
    return complex(real, imag)


@dataclass
class DiscreteParticle:
    i: int
    j: int
    x: float
    y: float
    vx: float
    theta: float

    def __repr__(self):
        return (f"P(i={self.i:>3d}, j={self.j:>3d})  "
                f"x={self.x:+.4f}  y={self.y:+.4f}  vx={self.vx:+.4f}")


def build_particle_cloud(states: List[BlochState], K: int) -> List[DiscreteParticle]:
    """Bloch states → particle cloud."""
    particles = []
    for st in states:
        particles.append(DiscreteParticle(
            i=st.i, j=st.n,
            x=st.a, y=st.b, vx=st.z_b, theta=math.atan2(st.b, st.a),
        ))
    return particles


# ============================================================
#  7.  Visualization
# ============================================================
def plot_codec(codec: BlochCodec, result: Dict, message: str):
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

    states = result['states']
    xs = np.array([s.i for s in states])
    ys = np.array([s.y_b for s in states])
    zs = np.array([s.z_b for s in states])
    alphas = np.array([s.alpha_i for s in states])
    ns = np.array([s.n for s in states])

    # ---- (a) Bloch trajectory (yz-plane) ----
    ax = fig.add_subplot(gs[0, 0])
    # Wireframe circle (Bloch sphere projection onto yz-plane)
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(np.cos(t), np.sin(t), color='lightgray', lw=0.8)
    ax.plot([-1, 1], [0, 0], 'k-', alpha=0.2)
    ax.plot([0, 0], [-1, 1], 'k-', alpha=0.2)

    sc = ax.scatter(ys, zs, c=xs, cmap='viridis', s=40,
                    edgecolor='k', lw=0.5)
    ax.plot(ys, zs, color='#8e44ad', lw=0.6, alpha=0.5)

    # Mark L vs R plane
    L = [i for i, s in enumerate(states) if s.L_plane]
    R = [i for i, s in enumerate(states) if not s.L_plane]
    ax.scatter(ys[L], zs[L], s=80, facecolor='none',
               edgecolor='#16a085', lw=1.5, label=f'L-plane ({len(L)})')
    ax.scatter(ys[R], zs[R], s=80, facecolor='none',
               edgecolor='#e74c3c', lw=1.5, label=f'R-plane ({len(R)})')

    ax.scatter([0], [1], s=200, marker='^', color='#16a085',
               edgecolor='k', lw=1.2, zorder=10)
    ax.scatter([0], [-1], s=200, marker='v', color='#e74c3c',
               edgecolor='k', lw=1.2, zorder=10)
    ax.text(0, 1.12, '|0⟩=alg', ha='center', fontsize=8,
            color='#16a085', fontweight='bold')
    ax.text(0, -1.12, '|1⟩=trans', ha='center', fontsize=8,
            color='#e74c3c', fontweight='bold')

    ax.set_xlabel('y_b (sign = sign(n))')
    ax.set_ylabel('z_b (encodes |n|)')
    ax.set_title('(a) Bloch trajectory in yz-plane\n'
                 'L vs R plane = sign of n', fontsize=9)
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3)
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(alpha=0.3); ax.set_aspect('equal')
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label='stream i')

    # ---- (b) per-position α_i ----
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(xs, alphas, 'o-', color='#8e44ad', ms=4, lw=1.4)
    ax.axhline(ALPHA_MIN, color='k', ls=':', lw=0.8,
               label=f'α_min={ALPHA_MIN}')
    ax.axhline(ALPHA_MAX, color='k', ls='--', lw=0.8,
               label=f'α_max={ALPHA_MAX}')
    ax.set_xlabel('stream position i')
    ax.set_ylabel('α_i')
    ax.set_title('(b) Per-position α_i\n'
                 'α_i = α_min + (α_max − α_min)·|i|/K', fontsize=9)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # ---- (c) amplitudes a, b ----
    ax = fig.add_subplot(gs[0, 2])
    a_arr = np.array([s.a for s in states])
    b_arr = np.array([s.b for s in states])
    ax.plot(xs, a_arr, 'o-', color='#2c3e50', ms=3, lw=1.2,
            label='a = −H_{|n|+1}  (algebraic)')
    ax.plot(xs, b_arr, 's-', color='#e74c3c', ms=3, lw=1.2,
            label='b = ±α_i·F(|n|)  (transcendental)')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('stream position i')
    ax.set_ylabel('amplitude')
    ax.set_title('(c) Bloch amplitudes', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # ---- (d) y_b (signed) ----
    ax = fig.add_subplot(gs[1, 0])
    colors = ['#16a085' if s.L_plane else '#e74c3c' for s in states]
    ax.bar(xs, ys, color=colors, width=0.9, edgecolor='none')
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('stream position i')
    ax.set_ylabel('y_b')
    ax.set_title('(d) y_b · sign encodes sign(n)\n'
                 'green=L-plane (+n)  ·  red=R-plane (−n)', fontsize=9)
    ax.grid(alpha=0.3)

    # ---- (e) z_b ----
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(xs, zs, 'o-', color='#3498db', ms=3, lw=1.2)
    ax.axhline(0, color='k', ls=':', lw=0.6)
    ax.set_xlabel('stream position i')
    ax.set_ylabel('z_b')
    ax.set_title('(e) z_b · encodes |n| given α_i', fontsize=9)
    ax.set_ylim(-1.1, 1.1); ax.grid(alpha=0.3)

    # ---- (f) Round-trip residuals ----
    ax = fig.add_subplot(gs[1, 2])
    res = np.array(result['residuals'])
    ax.semilogy(xs, res + 1e-12, 'o-', color='#e67e22', ms=4, lw=1.2)
    ax.axhline(1e-6, color='k', ls=':', lw=0.8,
               label='perfect-match threshold')
    ax.set_xlabel('stream position i')
    ax.set_ylabel('decoder residual')
    status = "✓ PERFECT" if result['perfect'] else "✗ IMPERFECT"
    ax.set_title(f'(f) Round-trip residual\n{status}', fontsize=9)
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.suptitle(
        f"Bloch codec · α_i ∈ [{ALPHA_MIN}, {ALPHA_MAX}] · "
        f"K={codec.K} · L/R = sign(n) · "
        f"message: {message[:40]!r}",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('bloch_codec.png', dpi=120, bbox_inches='tight')
    plt.show()


# ============================================================
#  8.  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("BLOCH CODEC — per-vertex α_i with L/R split")
    print("=" * 78)
    print(f"  α_min = {ALPHA_MIN},  α_max = {ALPHA_MAX}")
    print(f"  K     = {K_DEFAULT}  (bijective byte encoding)")
    print()

    codec = BlochCodec(K=K_DEFAULT,
                       alpha_min=ALPHA_MIN,
                       alpha_max=ALPHA_MAX)

    message = "Möbius UTF-8 → Bloch L/R codec"
    result = codec.round_trip(message)

    print(f"Original : {message!r}")
    print(f"Decoded  : {result['decoded']!r}")
    print(f"Perfect  : {result['perfect']}")
    print()

    states = result['states']
    print(f"Encoded {len(states)} Bloch states")
    print(f"{'i':>3} {'byte':>5} {'n':>5} {'α_i':>7} {'a':>8} "
          f"{'b':>8} {'y_b':>8} {'z_b':>8} {'plane':>6} {'resid':>10}")
    print("-" * 82)
    for st, res in list(zip(states, result['residuals']))[:15]:
        plane = "L" if st.L_plane else "R"
        print(f"{st.i:>3d} {st.byte:>5d} {st.n:>5d} {st.alpha_i:>7.3f} "
              f"{st.a:>+8.3f} {st.b:>+8.3f} {st.y_b:>+8.4f} "
              f"{st.z_b:>+8.4f} {plane:>6s} {res:>10.2e}")
    print()

    # UGC edge property check
    print("UGC edge property  Re(v(+n)) = Re(v(−n)):")
    for st in states[:5]:
        if st.L_plane:
            n_pos = st.n
        else:
            n_pos = abs(st.n)
        a_pos, b_pos = _compute_amplitudes(+n_pos, st.alpha_i, codec.H, codec.F)
        a_neg, b_neg = _compute_amplitudes(-n_pos, st.alpha_i, codec.H, codec.F)
        ok = abs(a_pos - a_neg) < 1e-12
        print(f"  |n|={n_pos:>3d}  Re(v(+n))={a_pos:+.6f}  "
              f"Re(v(−n))={a_neg:+.6f}  match={ok}")
    print()

    # Max residual
    max_res = max(result['residuals']) if result['residuals'] else 0.0
    print(f"Max decoder residual: {max_res:.2e}")
    print(f"Round-trip perfect:   {result['perfect']}")
    print()

    # Particle cloud (legacy compat)
    particles = build_particle_cloud(states, codec.K)
    print(f"Particle cloud: {len(particles)} particles")
    for p in particles[:3]:
        print(f"  {p!r}")
    print()

    plot_codec(codec, result, message)
    print("Done.")


if __name__ == "__main__":
    demo()
