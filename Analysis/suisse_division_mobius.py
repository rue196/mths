#!/usr/bin/env python3
"""
fast_mat_div.py
===============

Fast A · B⁻¹ for Möbius-indexed matrices via the
composite-algebraic / transcendental-pole split.

Composite   μ(k+1) = 0     algebraic backbone, rows vanish
Transcendental μ(k+1) ≠ 0  pole, carries signal

Block form  B = [[B_CC, B_CT], [B_TC, B_TT]]

Case 1  structural zeros  B_CC = B_CT = B_TC = 0
        →  B⁻¹ = [[0, 0], [0, B_TT⁻¹]]
        →  O(n_t³)  vs  O(K³)

Case 2  B_CC invertible  (Schur complement)
        S = B_TT − B_TC·B_CC⁻¹·B_CT
        B⁻¹ = [[B_CC⁻¹ + B_CC⁻¹ B_CT S⁻¹ B_TC B_CC⁻¹, −B_CC⁻¹ B_CT S⁻¹],
               [−S⁻¹ B_TC B_CC⁻¹,                     S⁻¹]]

Case 3  all transcendental  →  single pinv
"""

from __future__ import annotations
import math
import time
from typing import Dict, Tuple

import numpy as np

# ---- parents ----
from alu_finite_step import QuantumALU, mobius_sieve, ALPHA, A_STEP
from complete_planes_spectral_sum import TwoPointMatrix


# ============================================================
#  Fast matrix division
# ============================================================
def fast_mat_div(A: np.ndarray, B: np.ndarray,
                 mu: np.ndarray, K: int | None = None,
                 rcond: float = 1e-12,
                 verbose: bool = False) -> Tuple[np.ndarray, Dict]:
    """
    Fast A @ B⁻¹ via composite / transcendental split.

    mu convention:
        mu[k] = μ(k)           (sieve output, k = 0 .. K)
        matrix index j  ↔  μ(j+1)     (ALU w[j] = gate · cos)

    Parameters
    ----------
    A, B : (K, K) ndarray
    mu   : Möbius sieve of length ≥ K+1
    K    : matrix dimension, default B.shape[0]
    rcond: pseudoinverse cutoff
    verbose : print decomposition stats

    Returns
    -------
    X : (K, K) ndarray, ≈ A @ B⁻¹
    info : dict with decomposition metadata
    """
    if K is None:
        K = B.shape[0]

    # ---- index alignment (j ↔ μ(j+1)) ----
    mu_mat  = mu[1:K+1]
    comp_m  = (mu_mat == 0)
    trans_m = ~comp_m
    comp_idx  = np.where(comp_m)[0]
    trans_idx = np.where(trans_m)[0]
    n_c, n_t  = len(comp_idx), len(trans_idx)

    if verbose:
        print(f"  K={K}  composite={n_c} ({n_c/K:.1%})  "
              f"transcendental={n_t} ({n_t/K:.1%})")

    # ---- reorder: composite block first ----
    perm = np.concatenate([comp_idx, trans_idx])
    A_p  = A[perm][:, perm]
    B_p  = B[perm][:, perm]

    # ---- split ----
    B_CC = B_p[:n_c, :n_c]
    B_CT = B_p[:n_c, n_c:]
    B_TC = B_p[n_c:, :n_c]
    B_TT = B_p[n_c:, n_c:]

    scale = max(1.0, float(np.max(np.abs(B_p))))
    eps   = 1e-12 * scale

    def _is_zero(block) -> bool:
        return block.size == 0 or float(np.max(np.abs(block))) < eps

    CC_z = _is_zero(B_CC)
    CT_z = _is_zero(B_CT)
    TC_z = _is_zero(B_TC)

    if verbose:
        print(f"  zero blocks: CC={CC_z}  CT={CT_z}  TC={TC_z}")

    # ==================================================
    #  Case 1  ·  structural zeros  (Möbius-indexed common case)
    # ==================================================
    if CC_z and CT_z and TC_z:
        B_inv_p = np.zeros_like(B_p)
        if n_t > 0:
            B_inv_p[n_c:, n_c:] = np.linalg.pinv(B_TT, rcond=rcond)
        X_p = A_p @ B_inv_p
        X   = np.zeros_like(A, dtype=A_p.dtype)
        X[np.ix_(perm, perm)] = X_p
        return X, dict(
            case          = 'structural_zero_composite',
            n_c           = n_c,
            n_t           = n_t,
            complexity    = f'O(n_t³) = O({n_t}³)   vs   O(K³) = O({K}³)',
            speedup_theory= (K / max(n_t, 1)) ** 3,
        )

    # ==================================================
    #  Case 2  ·  B_CC invertible  →  Schur complement
    # ==================================================
    if n_c > 0:
        try:
            B_CC_inv = np.linalg.inv(B_CC + eps * np.eye(n_c))
        except np.linalg.LinAlgError:
            B_CC_inv = np.linalg.pinv(B_CC, rcond=rcond)

        if n_t > 0:
            S      = B_TT - B_TC @ B_CC_inv @ B_CT
            S_inv  = np.linalg.pinv(S, rcond=rcond)

            B_inv_CC = B_CC_inv + B_CC_inv @ B_CT @ S_inv @ B_TC @ B_CC_inv
            B_inv_CT = -B_CC_inv @ B_CT @ S_inv
            B_inv_TC = -S_inv @ B_TC @ B_CC_inv
            B_inv_TT = S_inv
            B_inv_p  = np.block([[B_inv_CC, B_inv_CT],
                                 [B_inv_TC, B_inv_TT]])
        else:
            B_inv_p = B_CC_inv
    else:
        B_inv_p = np.linalg.pinv(B_p, rcond=rcond)

    X_p = A_p @ B_inv_p
    X   = np.zeros_like(A, dtype=A_p.dtype)
    X[np.ix_(perm, perm)] = X_p
    return X, dict(
        case       = 'schur_composite',
        n_c        = n_c,
        n_t        = n_t,
        complexity = 'O(n_c³ + n_t³ + n_c²·n_t + n_c·n_t²)',
    )


# ============================================================
#  Fast two-point division  ·  Q (algebraic) / P (transcendental)
# ============================================================
def fast_two_point_div(pairs: list[tuple[float, float]],
                       A_list: list[np.ndarray]
                       ) -> Tuple[list[np.ndarray], Dict]:
    """
    Batch pseudoinverse division on rank-1 two-point matrices.

    M(x, y) = [[x^(j-1), x^-1 y^j], [y^-1 x^j, y^(j-1)]]
    det(M) = 0 → rank-1 → use SVD pseudoinverse.

    Q = Re(tr M) = x^-1 cos lnx + y^-1 cos lny     (algebraic)
    P = Im(tr M) = x^-1 sin lnx + y^-1 sin lny     (transcendental)
    """
    out = []
    for (x, y), A in zip(pairs, A_list):
        if x <= 0 or y <= 0:
            out.append(np.zeros_like(A, dtype=complex))
            continue
        j  = 1j
        lx = math.log(x); ly = math.log(y)
        M = np.array([
            [np.exp(j*lx)/x, np.exp(j*ly)/x],
            [np.exp(j*lx)/y, np.exp(j*ly)/y],
        ], dtype=complex)
        M_pinv = np.linalg.pinv(M, rcond=1e-12)
        out.append(A @ M_pinv)
    return out, dict(case='rank1_pseudoinverse', n=len(pairs))


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Fast matrix division  ·  composite (algebraic) / transcendental (pole)")
    print("=" * 78)
    print(f"  α       = 1/(π−e)  = {ALPHA:.6f}")
    print(f"  A_STEP              = {A_STEP:.6f}")
    print()

    K   = 128
    alu = QuantumALU(K)
    mu  = alu.mu

    # ---- test case 1: Möbius-indexed G with +ε·I safety ----
    x, y = 3.0, 5.0
    sx = x * alu.w
    sy = y * alu.w
    kappa = alu.recon_coupling(sx, sy)
    B = kappa * np.outer(sx, sy) + 0.5 * np.eye(K)
    A = kappa * np.outer(sx, sy) + 0.3 * np.eye(K)

    print("=" * 78)
    print("1  ·  well-conditioned Möbius-indexed matrix")
    print("=" * 78)
    n_c = int(np.sum(mu[1:K+1] == 0))
    n_t = K - n_c
    print(f"  K              = {K}")
    print(f"  composite      = {n_c}  ({n_c/K:.1%})")
    print(f"  transcendental = {n_t}  ({n_t/K:.1%})")
    print()

    # reference
    t0 = time.perf_counter()
    X_ref = A @ np.linalg.inv(B)
    t_ref = time.perf_counter() - t0

    # fast
    t0 = time.perf_counter()
    X_fast, info = fast_mat_div(A, B, mu, K, verbose=True)
    t_fast = time.perf_counter() - t0

    err = float(np.linalg.norm(X_ref - X_fast)
                / (np.linalg.norm(X_ref) + 1e-12))
    print()
    print(f"  rel error   = {err:.2e}")
    print(f"  case        = {info['case']}")
    print(f"  complexity  = {info['complexity']}")
    print(f"  t_ref       = {t_ref*1e3:8.3f} ms")
    print(f"  t_fast      = {t_fast*1e3:8.3f} ms")
    print(f"  speedup     = {t_ref/max(t_fast,1e-12):6.2f}×")
    print()

    # ---- test case 2: pure Möbius (structural zeros, Case 1) ----
    print("=" * 78)
    print("2  ·  pure Möbius matrix  ·  composite block vanishes (Case 1)")
    print("=" * 78)
    B_pure = kappa * np.outer(sx, sy)              # no +I
    A_pure = np.outer(sx, sy) + 0.1 * np.eye(K)    # A invertible

    t0 = time.perf_counter()
    X_ref2 = A_pure @ np.linalg.pinv(B_pure, rcond=1e-12)
    t_ref2 = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_fast2, info2 = fast_mat_div(A_pure, B_pure, mu, K, verbose=True)
    t_fast2 = time.perf_counter() - t0

    err2 = float(np.linalg.norm(X_ref2 - X_fast2)
                 / (np.linalg.norm(X_ref2) + 1e-12))
    print()
    print(f"  rel error       = {err2:.2e}")
    print(f"  case            = {info2['case']}")
    print(f"  complexity      = {info2['complexity']}")
    print(f"  speedup theory  = {info2['speedup_theory']:.2f}×")
    print(f"  t_ref           = {t_ref2*1e3:8.3f} ms")
    print(f"  t_fast          = {t_fast2*1e3:8.3f} ms")
    print(f"  actual speedup  = {t_ref2/max(t_fast2,1e-12):6.2f}×")
    print()

    # ---- test case 3: identity check ----
    print("=" * 78)
    print("3  ·  identity check  ·  B · B⁻¹ ≈ pinv(B)")
    print("=" * 78)
    I_ref = B @ np.linalg.pinv(B)
    X_id, _ = fast_mat_div(B, B, mu, K)
    err_id = float(np.linalg.norm(X_id - I_ref)
                   / (np.linalg.norm(I_ref) + 1e-12))
    print(f"  rel err = {err_id:.2e}")
    print()

    # ---- test case 4: two-point rank-1 ----
    print("=" * 78)
    print("4  ·  two-point M(x, y)  ·  rank-1 pseudoinverse")
    print("=" * 78)
    pairs = [(2.0, 3.0), (5.0, 7.0), (4.0, 6.0)]
    A_2   = [np.array([[1.0, 0.5], [0.3, 1.0]]) for _ in pairs]
    outs, info4 = fast_two_point_div(pairs, A_2)
    for (xv, yv), X in zip(pairs, outs):
        m = TwoPointMatrix(xv, yv)
        print(f"  x={xv}  y={yv}   Q={m.Q():+.4f}  P={m.P():+.4f}   "
              f"‖A·M⁺‖={np.linalg.norm(X):.4e}")
    print()

    # ============================================================
    print("=" * 78)
    print("Summary")
    print("=" * 78)
    print("  Index ↔ μ(k+1) alignment  (matches ALU w[k] = gate·cos):")
    print("    composite      μ(k+1) = 0     row/col vanish algebraically")
    print("    transcendental μ(k+1) ≠ 0     active pole, carries signal")
    print()
    print("  Division  A · B⁻¹:")
    print("    Case 1  structural zeros     O(n_t³)")
    print("    Case 2  B_CC invertible      Schur complement")
    print("    Case 3  all transcendental   single pinv")
    print()
    print("  Two-point M(x,y)  →  rank-1, split into Q (algebraic)")
    print("  and P (transcendental), handled by 2×2 pseudoinverse.")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()