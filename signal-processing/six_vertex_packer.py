#!/usr/bin/env python3
"""
six_vertex_packer.py
====================

Signal packer bridging:
  quantum_geo_location_2c.py    6-vertex configuration   (packing)
  signal_3d_sat_envelope.py     E(t) carrier + SAT       (propagation)
  receiver_module.py            parity split + UGC mask  (reconstruction)

Frame
-----
    message bytes → 6×6 complex V6 modulating the reference V6_ref:

        V6[i,j] = V6_ref[i,j] + δ[i,j]
        δ[i,j]  = δ_amp · exp(i·δ_phase)
        δ_amp   = 0.1 + 0.4 · payload[2k]   / 255    ∈ [0.1, 0.5]
        δ_phase =       2π · payload[2k+1]  / 255    ∈ [0, 2π)
        k       = i·6 + j

    payload[0:2] = message length (big-endian)
    payload[2:72] = message (padded)

Carrier
-------
    E(t) = (S_νμ + S_ντ) · cos(ω t)

Propagation (72 slots per frame)
--------------------------------
    slot 2k   = Re(δ[i,j]) · E(t)      I-channel
    slot 2k+1 = Im(δ[i,j]) · E(t)      Q-channel
    δ[i,j] transmitted as V6_ref[i,j] + δ[i,j] → no division at rx

Receiver
--------
    δ_est[i,j] = V6_est[i,j] − V6_ref[i,j]
    payload_est = quantize(δ_est)
    message_est = payload_est[2 : 2+L]

Parity split (receiver_module)
------------------------------
    (i+j) even → B-field (bosonic carrier)
    (i+j) odd  → E-field (fermionic signal)

Even-even mask
--------------
    (i, j) both even → cross-check protection
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# --- 6-vertex reference + Levi-Civita (quantum_geo_location_2c.py) ---
from quantum_geo_location_2c import make_vertex_config, levi_civita_6

# --- SAT envelope + Möbius sieve (signal_3d_sat_envelope.py) ---
from signal_3d_sat_envelope import (
    mobius_sieve_linear, build_sat_envelope, SATEnvelope,
)

# --- E(t) carrier (coupling_Q_entanglement.py) ---
from coupling_Q_entanglement import compute_S_mu_tau, ac_carrier_field

# --- DC gate (DC_chirp.py) ---
from DC_chirp import DCMobiusGate


# ============================================================
#  Constants
# ============================================================
PI_         = math.pi
E_          = math.e
ALPHA       = 1.0 / (PI_ - E_)                # ≈ 2.362
A_STEP      = ALPHA / 0.3628                  # ≈ 6.511
DENSITY     = 6.0 / (PI_ * PI_)               # ≈ 0.6079

N_CELLS       = 36                            # 6×6
PAYLOAD_BYTES = 72                            # 36 × 2
MAX_MSG_BYTES = PAYLOAD_BYTES - 2             # 70


# ============================================================
#  Frame
# ============================================================
@dataclass
class SixVertexFrame:
    V6:          np.ndarray                   # (6,6) complex
    amplitudes:  np.ndarray                   # (6,)  row norms
    positions:   np.ndarray                   # (6,2)
    Pi6_ref:     complex
    payload:     bytes
    n_bytes:     int


# ============================================================
#  Packer
# ============================================================
class SixVertexPacker:
    """Pack bytes ↔ 6-vertex configuration (V6 modulates V6_ref)."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.ref  = make_vertex_config(seed=seed, earth=None)

    # ---------- pack ----------
    def pack(self, message: bytes) -> SixVertexFrame:
        L = len(message)
        if L > MAX_MSG_BYTES:
            raise ValueError(
                f"message {L} bytes > max {MAX_MSG_BYTES}")
        framed = struct.pack('>H', L) + \
                 message.ljust(MAX_MSG_BYTES, b'\x00')

        V6 = self.ref.V6.copy()
        for i in range(6):
            for j in range(6):
                k = 2 * (i * 6 + j)
                delta_amp   = 0.1 + 0.4 * framed[k] / 255.0
                delta_phase = framed[k + 1] / 255.0 * 2 * PI_
                V6[i, j]   += delta_amp * np.exp(1j * delta_phase)

        amplitudes = np.linalg.norm(V6, axis=1)
        Pi6_ref    = levi_civita_6(V6)

        angles    = (np.linspace(0, 2 * PI_, 6, endpoint=False)
                     + PI_ * amplitudes)
        R         = 0.8
        positions = np.column_stack([R * np.cos(angles),
                                     R * np.sin(angles)])
        return SixVertexFrame(
            V6=V6, amplitudes=amplitudes, positions=positions,
            Pi6_ref=Pi6_ref, payload=framed, n_bytes=L)

    # ---------- unpack  (must be a METHOD, indent = 4 spaces) ----------
    def unpack(self, V6_est: np.ndarray) -> bytes:
        payload = bytearray()
        for i in range(6):
            for j in range(6):
                delta = V6_est[i, j] - self.ref.V6[i, j]

                # non-finite  →  emit the pack-floor byte pair
                if not np.isfinite(delta):
                    payload.extend((0, 0))
                    continue

                amp = float(abs(delta))
                ph  = (float(np.angle(delta)) % (2 * PI_)
                       if amp > 1e-12 else 0.0)

                amp_c = max(0.1, min(0.5, amp))            # clip to pack range
                a_b   = int(round((amp_c - 0.1) / 0.4 * 255))
                p_b   = int(round((ph     / (2 * PI_)) * 255))

                payload.append(max(0, min(255, a_b)))
                payload.append(max(0, min(255, p_b)))

        L = struct.unpack('>H', bytes(payload[:2]))[0]
        L = min(L, MAX_MSG_BYTES)
        return bytes(payload[2:2 + L])
    
# ============================================================
#  NaN-safe unpack  (was the crash site)
# ============================================================
def unpack(self, V6_est: np.ndarray) -> bytes:
    payload = bytearray()
    for i in range(6):
        for j in range(6):
            delta = V6_est[i, j] - self.ref.V6[i, j]

            # non-finite  →  emit the pack-floor byte pair
            if not np.isfinite(delta):
                payload.extend((0, 0))
                continue

            amp = float(abs(delta))
            ph  = float(np.angle(delta)) % (2 * PI_) if amp > 1e-12 else 0.0

            amp_c = max(0.1, min(0.5, amp))          # clip to pack range
            a_b   = int(round((amp_c - 0.1) / 0.4 * 255))
            p_b   = int(round((ph     / (2 * PI_)) * 255))

            payload.append(max(0, min(255, a_b)))
            payload.append(max(0, min(255, p_b)))

    L = struct.unpack('>H', bytes(payload[:2]))[0]
    L = min(L, MAX_MSG_BYTES)
    return bytes(payload[2:2 + L])

# ============================================================
#  Finite-step helper  ·  A_STEP from alu_finite_step.py
# ============================================================
def finite_step_forward(f_arr: np.ndarray, t_arr: np.ndarray,
                        h: float = A_STEP) -> np.ndarray:
    """
    D⁺_h f(t_i) = (f(t_i + h) − f(t_i)) / h
    evaluated on the sample grid via linear interpolation.
    """
    f_at_h = np.interp(t_arr + h, t_arr, f_arr)
    return (f_at_h - f_arr) / h


# ============================================================
#  E(t) carrier  ·  electron anchor packed at i = 0
# ============================================================
def build_E_carrier(t_samples: int = 256,
                    omega:     float = 1.0,
                    K_ci:      int   = 20,
                    N_events:  int   = 41,
                    c0:        float = 1.0
                    ) -> Tuple[np.ndarray, np.ndarray,
                               np.ndarray, np.ndarray,
                               DCMobiusGate]:
    """
    Carrier with i = 0 packed as a square-free coefficient.

    Structure mirrors OK_conv_tau_muon.OKRealClock:

        c_0            = +1              (electron anchor, packed)
        S_μ(t)         = σ_μ · alt_sum   (μon,  from compute_S_mu_tau)
        S_τ(t)         = σ_τ · alt_sum   (τon,  from compute_S_mu_tau)
        S_electron(t)  = c_0             (constant DC anchor)
        K_sum(t)       = S_μ + S_electron + S_τ
        E(t)           = K_sum(t) · cos(ωt)

    With J_C = 1  (σ_μ = +1, σ_τ = −1)  the μ/τ pair cancels:
        S_μ + S_τ ≡ 0
    but the electron anchor survives:
        K_sum ≡ c_0 = 1
    so E(t) = cos(ωt), a non-degenerate carrier.
    """
    gate   = DCMobiusGate(K=K_ci, smooth=True)
    t_axis = np.linspace(0.0, gate.period, t_samples)

    S_mu, S_tau = compute_S_mu_tau(t_axis, gate, N_events=N_events)

    # ---- pack i = 0 as square-free coefficient (electron anchor) ----
    S_electron = np.full_like(t_axis, c0)              # c_0 = +1

    # ---- K-sum carrier (matches OKRealClock.K_sum) ----
    K_sum = S_mu + S_electron + S_tau
    E_ac  = K_sum * np.cos(omega * t_axis)

    E_rms = float(np.sqrt(np.mean(E_ac ** 2)))
    if not np.isfinite(E_rms) or E_rms < 1e-12:
        raise RuntimeError(
            f"carrier collapsed even with electron anchor "
            f"(E_rms={E_rms}) — check c0={c0}")
    return t_axis, E_ac, S_mu, S_tau, gate

# ============================================================
#  Transmit / receive
# ============================================================
def transmit(frame:  SixVertexFrame,
             E_norm: np.ndarray,
             noise:  float = 0.0,
             rng:    Optional[np.random.Generator] = None
             ) -> np.ndarray:
    """
    72 slots × T samples.
        slot 2k   = Re(δ[i,j]) · E_norm  + noise
        slot 2k+1 = Im(δ[i,j]) · E_norm  + noise
    """
    N = len(E_norm)
    sig = np.zeros((2 * N_CELLS, N), dtype=float)
    for k in range(N_CELLS):
        i, j = k // 6, k % 6
        cell = frame.V6[i, j]
        sig[2 * k]     = np.real(cell) * E_norm
        sig[2 * k + 1] = np.imag(cell) * E_norm
    if noise > 0.0 and rng is not None:
        sig += noise * rng.standard_normal(sig.shape)
    return sig


# ============================================================
#  Guard the matched-filter denominator
# ============================================================
def receive(signals: np.ndarray, E_norm: np.ndarray) -> np.ndarray:
    denom = float(np.sum(E_norm * E_norm))
    if not np.isfinite(denom) or denom < 1e-12:
        raise RuntimeError(
            f"matched-filter denominator invalid ({denom}) — "
            f"carrier is degenerate")
    V6_est = np.zeros((6, 6), dtype=complex)
    for k in range(N_CELLS):
        i, j = k // 6, k % 6
        I = float(np.dot(signals[2 * k],     E_norm)) / denom
        Q = float(np.dot(signals[2 * k + 1], E_norm)) / denom
        V6_est[i, j] = I + 1j * Q
    return V6_est

# ============================================================
#  Parity split + even-even mask
# ============================================================
def parity_split(V6: np.ndarray) -> Dict:
    B = np.zeros((6, 6), dtype=bool)
    E = np.zeros((6, 6), dtype=bool)
    for i in range(6):
        for j in range(6):
            if (i + j) % 2 == 0:
                B[i, j] = True
            else:
                E[i, j] = True
    return dict(
        B=B, E=E,
        B_amps=np.abs(V6[B]),
        E_amps=np.abs(V6[E]),
    )


def even_even_mask() -> np.ndarray:
    m = np.zeros((6, 6), dtype=bool)
    for i in range(6):
        for j in range(6):
            m[i, j] = (i % 2 == 0) and (j % 2 == 0)
    return m


# ============================================================
#  Verification
# ============================================================
def verify(V6_est: np.ndarray, frame: SixVertexFrame) -> Dict:
    amps_est = np.linalg.norm(V6_est, axis=1)
    Pi6_est  = levi_civita_6(V6_est)
    Pi6_err  = abs(Pi6_est - frame.Pi6_ref)
    Pi6_rel  = Pi6_err / (abs(frame.Pi6_ref) + 1e-12)
    ee  = even_even_mask()
    par = parity_split(V6_est)
    return dict(
        amps_est=amps_est,
        amps_err=np.abs(amps_est - frame.amplitudes),
        Pi6_est=Pi6_est,
        Pi6_rel_err=Pi6_rel,
        B_amps_mean=float(np.mean(par['B_amps'])),
        E_amps_mean=float(np.mean(par['E_amps'])),
        ee_amps_mean=float(np.mean(np.abs(V6_est[ee]))),
        nn_amps_mean=float(np.mean(np.abs(V6_est[~ee]))),
    )


# ============================================================
#  SAT envelope diagnostic (signal_3d_sat_envelope.py)
# ============================================================
def sat_envelope_diagnostic(V6: np.ndarray, K: int = 128) -> SATEnvelope:
    amps = np.abs(V6.flatten())
    amps_pad = np.pad(amps, (0, K - len(amps)))[:K]
    mu = mobius_sieve_linear(K)
    return build_sat_envelope(amps_pad, K, mu)


# ============================================================
#  Demo
# ============================================================
def demo():
    packer   = SixVertexPacker(seed=42)
    receiver = SixVertexPacker(seed=42)

    message = b"Six-vertex quantum geo-location!"
    frame   = packer.pack(message)

    # ---- anchor diagnosis  (the money shot) ----
    t_axis, E_ac, S_mu, S_tau, gate = build_E_carrier(
        t_samples=256, omega=1.0, K_ci=20, N_events=41, c0=1.0)

    S_elec = np.ones_like(t_axis)
    K_sum  = S_mu + S_elec + S_tau

    print("=" * 78)
    print("Electron anchor  ·  i = 0 packed as square-free coeff")
    print("=" * 78)
    print(f"  sig_mu                       = +1     (J_C = 1)")
    print(f"  sig_tau                      = -1     (J_C = 1)")
    print(f"  rms(S_νμ + S_ντ)             = "
          f"{np.sqrt(np.mean((S_mu + S_tau)**2)):.3e}   ← cancels")
    print(f"  rms(S_electron)  (c_0=+1)    = "
          f"{np.sqrt(np.mean(S_elec**2)):.3f}   ← anchor")
    print(f"  rms(K_sum)                   = "
          f"{np.sqrt(np.mean(K_sum**2)):.3f}   ← survives")
    print(f"  rms(E(t))                    = "
          f"{np.sqrt(np.mean(E_ac**2)):.3f}   ← non-zero")
    print()

    # ---- the rest of the pipeline now works ----
    E_rms  = float(np.sqrt(np.mean(E_ac**2)))
    E_norm = E_ac / E_rms

    sig    = transmit(frame, E_norm, noise=0.0)
    V6_est = receive(sig, E_norm)
    dec    = receiver.unpack(V6_est)          # ← no NaN
    v      = verify(V6_est, frame)

    print("=" * 78)
    print("Roundtrip  ·  electron anchor carrier")
    print("=" * 78)
    print(f"  |Π6_ref|  = {abs(frame.Pi6_ref):.4e}")
    print(f"  |Π6_est|  = {abs(v['Pi6_est']):.4e}")
    print(f"  rel error = {v['Pi6_rel_err']:.2e}")
    print(f"  message   = {dec == message}")
    print()

    # ---- noise sweep ----
    print(f"  {'σ':>8s}  {'bytes OK':>10s}  {'|Π6_rel|':>12s}")
    print("  " + "-" * 36)
    rng = np.random.default_rng(2024)
    for sigma in (0.0, 0.001, 0.01, 0.05, 0.1):
        sig    = transmit(frame, E_norm, noise=sigma, rng=rng)
        V6_est = receive(sig, E_norm)
        dec    = receiver.unpack(V6_est)
        v      = verify(V6_est, frame)
        n_ok   = sum(1 for a, b in zip(dec, message) if a == b)
        print(f"  {sigma:>8.4f}  {n_ok:>3d}/{len(message):>3d}    "
              f"{v['Pi6_rel_err']:>12.2e}")
    print()

    # ---- anchor is a knob: c0 ≠ 1 gives a richer carrier ----
    print("=" * 78)
    print("Anchor sweep  ·  c_0 varies, carrier stays non-zero")
    print("=" * 78)
    print(f"  {'c_0':>6}  {'rms(E)':>12}  {'rms(S_μ+S_τ)':>16}  "
          f"{'rms(K_sum)':>12}")
    print("  " + "-" * 52)
    for c0 in (0.0, 0.5, 1.0, 2.0, 5.0):
        t, E, Sm, St, _ = build_E_carrier(
            t_samples=256, omega=1.0, K_ci=20,
            N_events=41, c0=c0) if c0 > 0 else (
            np.linspace(0,1,256),
            np.zeros(256), np.zeros(256), np.zeros(256), None)
        if c0 == 0.0:
            # emulate the broken case for comparison
            gate   = DCMobiusGate(K=20, smooth=True)
            t      = np.linspace(0.0, gate.period, 256)
            Sm, St = compute_S_mu_tau(t, gate, N_events=41)
            E      = (Sm + St) * np.cos(t)
            Ks     = Sm + St
        else:
            Ks = Sm + np.full_like(t, c0) + St
        print(f"  {c0:>6.2f}  "
              f"{np.sqrt(np.mean(E**2)):>12.3e}  "
              f"{np.sqrt(np.mean((Sm+St)**2)):>16.3e}  "
              f"{np.sqrt(np.mean(Ks**2)):>12.3e}")
    print()
    print("  c_0 = 0  reproduces the crash  (E_rms = 0 → NaN).")
    print("  c_0 > 0  gives K_sum ≠ 0 for all t.")
    print("  c_0 = 1  matches the OK_conv_tau_muon square-free packing.")

    # ------------------------------------------------------------
    print("=" * 80)
    print("1  ·  pack a message into a 6-vertex configuration")
    print("=" * 80)
    message = b"Six-vertex quantum geo-location!"
    frame   = packer.pack(message)
    print(f"  message bytes       = {len(message)}")
    print(f"  |V6|               = {np.linalg.norm(frame.V6):.6f}")
    print(f"  amplitudes         = "
          f"{[f'{a:.4f}' for a in frame.amplitudes]}")
    print(f"  |Π6_ref|           = {abs(frame.Pi6_ref):.6e}")
    print(f"  arg Π6_ref         = "
          f"{math.atan2(frame.Pi6_ref.imag, frame.Pi6_ref.real):+.6f} rad")
    print()

    # ------------------------------------------------------------
    print("=" * 80)
    print("2  ·  E(t) carrier  ·  (S_νμ + S_ντ) cos(ωt)")
    print("=" * 80)
    t_axis, E_ac, S_mu, S_tau, gate = build_E_carrier(
        t_samples=256, omega=1.0, K_ci=20, N_events=41)
    E_rms  = float(np.sqrt(np.mean(E_ac ** 2)))
    E_norm = E_ac / E_rms
    print(f"  T_gate              = {gate.period:.6f} s")
    print(f"  S_νμ mean/rms       = {S_mu.mean():+.4f} / "
          f"{np.sqrt(np.mean(S_mu**2)):.4f}")
    print(f"  S_ντ mean/rms       = {S_tau.mean():+.4f} / "
          f"{np.sqrt(np.mean(S_tau**2)):.4f}")
    print(f"  E(t) rms            = {E_rms:.6f}")
    print(f"  E_norm rms          = "
          f"{np.sqrt(np.mean(E_norm**2)):.6f}  (≡ 1)")
    print()

    # ------------------------------------------------------------
    print("=" * 80)
    print("3  ·  transmit + receive  ·  noise sweep")
    print("=" * 80)
    print(f"  {'σ':>8s}  {'message OK':>12s}  {'bytes OK':>10s}  "
          f"{'|Π6_rel|':>12s}  {'⟨ee⟩/⟨nn⟩':>12s}")
    print("  " + "-" * 60)
    rng = np.random.default_rng(2024)
    for sigma in (0.0, 0.001, 0.01, 0.05, 0.1):
        sig    = transmit(frame, E_norm, noise=sigma, rng=rng)
        V6_est = receive(sig, E_norm)
        dec    = receiver.unpack(V6_est)
        v      = verify(V6_est, frame)
        ok_msg = (dec == message)
        n_ok   = sum(1 for a, b in zip(dec, message) if a == b)
        ratio  = v['ee_amps_mean'] / (v['nn_amps_mean'] + 1e-12)
        print(f"  {sigma:>8.4f}  {'✓' if ok_msg else '✗':>12s}  "
              f"{n_ok:>3d}/{len(message):>3d}    "
              f"{v['Pi6_rel_err']:>12.2e}  {ratio:>12.4f}")
    print()

    # ------------------------------------------------------------
    print("=" * 80)
    print("4  ·  reference noise-free reconstruction")
    print("=" * 80)
    sig    = transmit(frame, E_norm, noise=0.0)
    V6_est = receive(sig, E_norm)
    v      = verify(V6_est, frame)
    dec    = receiver.unpack(V6_est)
    print(f"  row norms  frame   : "
          f"{[f'{a:.4f}' for a in frame.amplitudes]}")
    print(f"  row norms  est     : "
          f"{[f'{a:.4f}' for a in v['amps_est']]}")
    print(f"  ‖Δamps‖            = {np.linalg.norm(v['amps_err']):.4e}")
    print(f"  |Π6_ref|           = {abs(frame.Pi6_ref):.6e}")
    print(f"  |Π6_est|           = {abs(v['Pi6_est']):.6e}")
    print(f"  rel error          = {v['Pi6_rel_err']:.2e}")
    print(f"  message roundtrip  = {dec == message}")
    print()

    # ------------------------------------------------------------
    print("=" * 80)
    print("5  ·  parity split + even-even mask")
    print("=" * 80)
    par = parity_split(V6_est)
    ee  = even_even_mask()
    print(f"  B-field cells  (i+j even): {int(par['B'].sum())}  "
          f"⟨|V6|⟩ = {np.mean(par['B_amps']):.4f}")
    print(f"  E-field cells  (i+j odd):  {int(par['E'].sum())}  "
          f"⟨|V6|⟩ = {np.mean(par['E_amps']):.4f}")
    print(f"  even-even cells (i,j even):{int(ee.sum())}  "
          f"⟨|V6|⟩ = {v['ee_amps_mean']:.4f}")
    print(f"  other cells:               {int((~ee).sum())}  "
          f"⟨|V6|⟩ = {v['nn_amps_mean']:.4f}")
    print()

    # ------------------------------------------------------------
    print("=" * 80)
    print("6  ·  SAT envelope diagnostic  (signal_3d_sat_envelope.py)")
    print("=" * 80)
    K_sat  = 128
    sat_tx = sat_envelope_diagnostic(frame.V6, K=K_sat)
    sat_rx = sat_envelope_diagnostic(V6_est, K=K_sat)
    print(f"  K                   = {K_sat}")
    print(f"  populated tx slots  = {sat_tx.n_packets}/{K_sat} "
          f"({sat_tx.n_packets / K_sat:.4f})")
    print(f"  populated rx slots  = {sat_rx.n_packets}/{K_sat} "
          f"({sat_rx.n_packets / K_sat:.4f})")
    print(f"  6/π² density        = {DENSITY:.4f}")
    print(f"  ‖env_tx − env_rx‖  = "
          f"{np.linalg.norm(sat_tx.env - sat_rx.env):.4e}")
    print()

    # ============================================================
    #  Visualization
    # ============================================================
    fig = plt.figure(figsize=(16, 12))
    gs  = GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.32)

    # (a-c) V6_ref / V6_packed / V6_est
    for idx, (title, arr) in enumerate([
        ("V6_ref  (baseline)",   packer.ref.V6),
        ("V6_packed  (message)", frame.V6),
        ("V6_est  (received)",   V6_est),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        mag = np.abs(arr)
        im = ax.imshow(mag, origin="lower", cmap="inferno",
                       aspect="equal", vmin=0)
        ax.set_xlabel("j"); ax.set_ylabel("i")
        ax.set_title(f"{title}\n‖·‖ = {np.linalg.norm(arr):.4f}")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (d) 6-vertex positions
    ax = fig.add_subplot(gs[1, 0])
    ax.scatter(frame.positions[:, 0], frame.positions[:, 1],
               s=120, c="#16a085", edgecolors="k", zorder=3)
    for i, (x, y) in enumerate(frame.positions):
        ax.annotate(f"V{i}", (x, y), textcoords="offset points",
                    xytext=(6, 4), fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x (R units)"); ax.set_ylabel("y (R units)")
    ax.set_title("6-vertex positions")
    ax.grid(alpha=0.3)

    # (e) E_norm(t)
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(t_axis, E_norm, color="#16a085", lw=1.2,
            label="E(t)/rms")
    ax.axhline(0, color="gray", lw=0.4)
    ax.set_xlabel("t"); ax.set_ylabel("normalized E")
    ax.set_title("Carrier  ·  E(t) = (S_νμ+S_ντ)cos(ωt)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (f) first slots
    ax = fig.add_subplot(gs[1, 2])
    for slot in range(6):
        ax.plot(t_axis, sig[slot], lw=0.9, alpha=0.85,
                label=f"slot {slot}")
    ax.axhline(0, color="gray", lw=0.4)
    ax.set_xlabel("t"); ax.set_ylabel("signal")
    ax.set_title("First 6 transmission slots")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

    # (g) cell-by-cell magnitude
    ax = fig.add_subplot(gs[2, :2])
    idx_arr = np.arange(N_CELLS)
    tx_flat = frame.V6.flatten()
    rx_flat = V6_est.flatten()
    ax.bar(idx_arr - 0.2, np.abs(tx_flat), width=0.4,
           color="#16a085", label="|V6_packed|")
    ax.bar(idx_arr + 0.2, np.abs(rx_flat), width=0.4,
           color="#3a7bd5", label="|V6_est|")
    ax.set_xlabel("cell index (i·6 + j)")
    ax.set_ylabel("|cell|")
    ax.set_title(f"Cell-by-cell magnitude  ·  "
                 f"‖Δ‖ = {np.linalg.norm(rx_flat - tx_flat):.4e}")
    ax.legend(fontsize=9); ax.grid(alpha=0.3, axis="y")

    # (h) summary
    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    ax.text(0.0, 1.0,
            f"Six-vertex packer\n\n"
            f"  message       = {frame.n_bytes} bytes\n"
            f"  payload       = {PAYLOAD_BYTES} bytes\n"
            f"  cells         = 36 (6×6)\n"
            f"  slots         = 72 (I+Q)\n"
            f"  |Π6_ref|      = {abs(frame.Pi6_ref):.4e}\n"
            f"  |Π6_est|      = {abs(v['Pi6_est']):.4e}\n"
            f"  rel error     = {v['Pi6_rel_err']:.2e}\n"
            f"\n"
            f"  row norm err  = "
            f"{np.linalg.norm(v['amps_err']):.2e}\n"
            f"  even-even ⟨a⟩ = {v['ee_amps_mean']:.4f}\n"
            f"  other ⟨a⟩     = {v['nn_amps_mean']:.4f}\n"
            f"\n"
            f"  SAT tx / rx   = {sat_tx.n_packets} / "
            f"{sat_rx.n_packets}\n"
            f"  6/π²          = {DENSITY:.4f}",
            va="top", family="monospace", fontsize=9)

    plt.suptitle(
        "Six-vertex signal packer  ·  "
        "V6 packs payload  ·  E(t) carrier  ·  "
        "receiver reconstructs V6",
        fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    # ============================================================
    print("=" * 80)
    print("Summary")
    print("=" * 80)
    print("  Packing")
    print("      bytes 0-1     : message length (big-endian)")
    print("      bytes 2-71    : message (padded)")
    print("      cell (i,j)    : V6[i,j] = V6_ref[i,j] + δ[i,j]")
    print("          δ_amp  ∈ [0.1, 0.5]  from payload[2k]")
    print("          δ_phase ∈ [0, 2π)     from payload[2k+1]")
    print("      amplitudes[6] = ‖V6[i,:]‖          (checksum)")
    print("      Π6_ref        = Π_6(V6)             (checksum)")
    print()
    print("  Propagation")
    print("      E(t)        = (S_νμ + S_ντ) cos(ω t)")
    print("      slot 2k     = Re(V6[i,j]) · E(t)    (I)")
    print("      slot 2k+1   = Im(V6[i,j]) · E(t)    (Q)")
    print()
    print("  Receiver")
    print("      V6_est[i,j] = <I_slot, E>/<E,E> + i·<Q_slot, E>/<E,E>")
    print("      δ_est       = V6_est − V6_ref")
    print("      payload_est = quantize(δ_est) → message")
    print()
    print("  Parity split (receiver_module)")
    print("      (i+j) even → B-field (bosonic carrier)")
    print("      (i+j) odd  → E-field (fermionic signal)")
    print()
    print("  Even-even mask (i,j both even) → protected cells")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()