#!/usr/bin/env python3
"""
muon_tau_tuple_sat.py
=====================

Tuple quadratic SAT-envelope signal packing.

For each index k = 1..K:
    a_k = σ_τ · c_{−k}      tau coeff   (Möbius term, ±1 or 0)
    b_k = σ_μ · c_{+k}      muon coeff  (Möbius term, ±1 or 0)
    c₀  = c_K               electron / DC
    sf_k = |μ(k)|           square-free signal ∈ {0, 1}

Each tuple k → one 4-byte block → one square-free carrier.

Carrier pool routed by 512-bit bit-address (piepy_512 e, π, α):
    addr ∈ {0, 3, 6}  →  prime carriers
    addr ∈ {1, 4}     →  composite-sf carriers
    addr ∈ {2, 5, 7}  →  any-sf carriers

All carriers satisfy μ(q) ≠ 0.
In pure Möbius mode:
    sf_k = 1  →  a_k, b_k ∈ {−1, +1}     (Möbius terms)
    sf_k = 0  →  a_k = b_k = 0            (trivial)
    c₀        constant (electron / DC)

Block encoding (4 bytes):
    byte 0:  a_k + 128       (int8 offset)
    byte 1:  b_k + 128
    byte 2:  c₀ + 128
    byte 3:  sf_k ∈ {0, 1}   (signal bit)

Only imports SATEnvelopeCipher + envelope constants from
email_server_mobius_512.py.  Tuple building uses OKRealClock.
"""

from __future__ import annotations

import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---- ONLY these come from email_server_mobius_512 ----
from email_server_mobius_512 import (
    SATEnvelopeCipher,
    K_ENVELOPE,
    BYTES_PER_CARRIER,
    DENSITY,
    mobius_sieve_with_primes,
)

# ---- clock for tuple building ----
from OK_conv_tau_muon_512 import (
    OKRealClock,
    mobius_sieve,
    spin_grade,
    PI, E, ALPHA, A_STEP,
)


# ============================================================
#  Build tuple quadratics from the OK muon/tau clock
# ============================================================
def build_tuples(K: int, J_C: float = 1.0,
                 smooth: bool = False
                 ) -> Tuple[List[Dict], float, float, float]:
    """
    Build K tuple quadratics.

    Returns (tuples, c_0, sigma_mu, sigma_tau).

    Each tuple dict has:
        k     — index 1..K
        a     — tau coefficient  (σ_τ · c_{−k})
        b     — muon coefficient (σ_μ · c_{+k})
        c     — electron / DC coefficient (shared)
        sf_k  — |μ(k)| ∈ {0, 1}
        kind  — 'quadratic' | 'linear' | 'trivial'
    """
    clock = OKRealClock(K=K, J_C=J_C, smooth=smooth, use_fft=False)
    mu = mobius_sieve(K)
    c = clock.c
    c_0 = float(c[K])
    sigma_mu = clock.sigma_mu
    sigma_tau = clock.sigma_tau

    tuples = []
    for k in range(1, K + 1):
        a = sigma_tau * float(c[K - k])
        b = sigma_mu  * float(c[K + k])
        sf_k = abs(int(mu[k])) if k < len(mu) else 1

        if abs(a) < 1e-12 and abs(b) < 1e-12:
            kind = "trivial"
        elif abs(a) < 1e-12:
            kind = "linear"
        else:
            kind = "quadratic"

        tuples.append(dict(k=k, a=a, b=b, c=c_0, sf_k=sf_k, kind=kind))

    return tuples, c_0, sigma_mu, sigma_tau


# ============================================================
#  TupleSATEnvelope  ·  pack/unpack tuples into SAT envelope
# ============================================================
class TupleSATEnvelope:
    """
    Packs tuple quadratics into a bit-addressed SAT envelope.

    Each tuple → one 4-byte block → one square-free carrier.
    Carrier pool chosen by 512-bit bit-address.
    """

    BLOCK_SIZE = 4

    def __init__(self, K: int = 64, J_C: float = 1.0,
                 smooth: bool = False,
                 envelope_K: Optional[int] = None):
        self.K = int(K)
        self.tuples, self.c_0, self.sigma_mu, self.sigma_tau = \
            build_tuples(K, J_C, smooth)

        ek = envelope_K if envelope_K is not None else K_ENVELOPE
        self.cipher = SATEnvelopeCipher(K=ek)
        self.envelope_K = ek

        # each tuple = 1 block = BYTES_PER_CARRIER bytes = 4 bytes
        self.max_tuples = min(
            len(self.cipher.sf_carriers),
            self.cipher.capacity // self.BLOCK_SIZE,
        )
        if self.K > self.max_tuples:
            raise ValueError(
                f"K={K} tuples > capacity {self.max_tuples} "
                f"(envelope_K={ek}); increase envelope_K")

    # --------------------------------------------------------
    def _clamp_int8(self, v: float) -> int:
        """Round to nearest int, clamp to int8 range."""
        v_int = int(round(v))
        return max(-128, min(127, v_int))

    def _encode_tuple(self, t: Dict) -> bytes:
        """4-byte encoding."""
        a_b = self._clamp_int8(t["a"]) + 128
        b_b = self._clamp_int8(t["b"]) + 128
        c_b = self._clamp_int8(t["c"]) + 128
        sf = t["sf_k"] & 1
        return bytes([a_b & 0xFF, b_b & 0xFF, c_b & 0xFF, sf & 0xFF])

    def _decode_tuple(self, block: bytes, k: int) -> Dict:
        """4-byte decoding given the tuple index k (from position)."""
        a = block[0] - 128
        b = block[1] - 128
        c = block[2] - 128
        sf = block[3] & 1

        if abs(a) < 1e-12 and abs(b) < 1e-12:
            kind = "trivial"
        elif abs(a) < 1e-12:
            kind = "linear"
        else:
            kind = "quadratic"

        return dict(k=k, a=a, b=b, c=c, sf_k=sf, kind=kind)

    # --------------------------------------------------------
    def pack(self, key: bytes, nonce: bytes) -> np.ndarray:
        """Pack all K tuples into one SAT envelope."""
        payload = b"".join(self._encode_tuple(t) for t in self.tuples)
        if len(payload) > self.cipher.capacity:
            raise ValueError(
                f"payload {len(payload)} > capacity "
                f"{self.cipher.capacity}")
        return self.cipher.encrypt(payload, key, nonce)

    def unpack(self, env: np.ndarray, key: bytes, nonce: bytes,
               n_tuples: Optional[int] = None) -> List[Dict]:
        """Unpack tuples from a SAT envelope."""
        n = n_tuples if n_tuples is not None else self.K
        payload_len = n * self.BLOCK_SIZE
        payload = self.cipher.decrypt(env, key, nonce, payload_len)
        tuples = []
        for i in range(n):
            start = i * self.BLOCK_SIZE
            block = payload[start:start + self.BLOCK_SIZE]
            if len(block) < self.BLOCK_SIZE:
                break
            tuples.append(self._decode_tuple(block, k=i + 1))
        return tuples

    # --------------------------------------------------------
    def carrier_analysis(self, nonce: bytes) -> Dict:
        """Report carrier pool routing for this nonce."""
        carriers = self.cipher.assign_carriers(self.K, nonce)
        prime_c = [q for q in carriers if self.cipher.is_prime[q]]
        comp_c  = [q for q in carriers if not self.cipher.is_prime[q]]
        all_sf  = all(self.cipher.mu[q] != 0 for q in carriers)
        return dict(
            n_tuples=self.K,
            n_carriers=len(carriers),
            prime_count=len(prime_c),
            comp_count=len(comp_c),
            prime_frac=len(prime_c) / max(self.K, 1),
            all_square_free=all_sf,
            carriers=carriers,
            prime_carriers=prime_c,
            comp_carriers=comp_c,
        )

    # --------------------------------------------------------
    def verify_roundtrip(self, env: np.ndarray, key: bytes,
                         nonce: bytes) -> Dict:
        """Full roundtrip verification."""
        unpacked = self.unpack(env, key, nonce, n_tuples=self.K)
        n_ok = 0
        n_sf_ok = 0
        mismatches = []
        for orig, rec in zip(self.tuples, unpacked):
            a_ok  = abs(int(round(orig["a"])) - rec["a"]) < 1e-9
            b_ok  = abs(int(round(orig["b"])) - rec["b"]) < 1e-9
            c_ok  = abs(int(round(orig["c"])) - rec["c"]) < 1e-9
            sf_ok = orig["sf_k"] == rec["sf_k"]
            if a_ok and b_ok and c_ok and sf_ok:
                n_ok += 1
                if sf_ok:
                    n_sf_ok += 1
            else:
                mismatches.append(dict(
                    k=orig["k"],
                    orig_a=orig["a"], rec_a=rec["a"],
                    orig_b=orig["b"], rec_b=rec["b"],
                    orig_sf=orig["sf_k"], rec_sf=rec["sf_k"],
                ))
        return dict(
            n_tuples=self.K,
            n_ok=n_ok,
            n_sf_ok=n_sf_ok,
            all_ok=(n_ok == self.K),
            mismatches=mismatches[:5],
        )

    # --------------------------------------------------------
    def stats(self) -> Dict:
        """Tuple and envelope statistics."""
        sf_count = sum(1 for t in self.tuples if t["sf_k"] == 1)
        n_quad = sum(1 for t in self.tuples if t["kind"] == "quadratic")
        n_lin  = sum(1 for t in self.tuples if t["kind"] == "linear")
        n_triv = sum(1 for t in self.tuples if t["kind"] == "trivial")

        # In pure Möbius mode, verify sf coefficients are Möbius terms
        sf_mobius_a = sum(
            1 for t in self.tuples
            if t["sf_k"] == 1 and abs(abs(t["a"]) - 1) < 1e-9)
        sf_mobius_b = sum(
            1 for t in self.tuples
            if t["sf_k"] == 1 and abs(abs(t["b"]) - 1) < 1e-9)

        return dict(
            K=self.K,
            c_0=self.c_0,
            sigma_mu=self.sigma_mu,
            sigma_tau=self.sigma_tau,
            sf_count=sf_count,
            sf_density=sf_count / self.K,
            sf_theory=DENSITY,
            n_quad=n_quad, n_lin=n_lin, n_triv=n_triv,
            n_a_mobius=sf_mobius_a,
            n_b_mobius=sf_mobius_b,
            max_tuples=self.max_tuples,
            capacity_bytes=self.cipher.capacity,
        )


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Muon-tau tuple  ·  SAT envelope packing  ·  square-free carriers")
    print("=" * 78)
    print(f"  α              = 1/(π − e)   = {ALPHA:.6f}")
    print(f"  A_STEP                        = {A_STEP:.6f}")
    print(f"  6/π²                          = {DENSITY:.6f}")
    print(f"  K_ENVELOPE                    = {K_ENVELOPE}")
    print(f"  BYTES_PER_CARRIER             = {BYTES_PER_CARRIER}")
    print()

    # ---- 1. build tuples ----
    K = 64
    tse = TupleSATEnvelope(K=K, J_C=1.0, smooth=False)
    st = tse.stats()

    print("=" * 78)
    print(f"1  ·  build tuples  (K = {K}, pure Möbius)")
    print("=" * 78)
    print(f"  σ_μ               = {st['sigma_mu']:+.0f}")
    print(f"  σ_τ               = {st['sigma_tau']:+.0f}")
    print(f"  c₀ (electron/DC)  = {st['c_0']:+.6f}")
    print(f"  sf_count          = {st['sf_count']} / {st['K']}")
    print(f"  sf_density        = {st['sf_density']:.6f}")
    print(f"  6/π² (theory)     = {st['sf_theory']:.6f}")
    print(f"  |Δ|               = "
          f"{abs(st['sf_density'] - st['sf_theory']):.6f}")
    print(f"  quadratic tuples  = {st['n_quad']}")
    print(f"  linear tuples     = {st['n_lin']}")
    print(f"  trivial tuples    = {st['n_triv']}")
    print(f"  sf-tuples w/ |a|=1 = {st['n_a_mobius']} / {st['sf_count']}")
    print(f"  sf-tuples w/ |b|=1 = {st['n_b_mobius']} / {st['sf_count']}")
    print()

    # ---- 2. carrier analysis ----
    key = b"k" * 32
    nonce = b"n" * 12
    ca = tse.carrier_analysis(nonce)

    print("=" * 78)
    print("2  ·  carrier analysis  (bit-address routing)")
    print("=" * 78)
    print(f"  n_tuples          = {ca['n_tuples']}")
    print(f"  n_carriers        = {ca['n_carriers']}")
    print(f"  prime carriers    = {ca['prime_count']}  "
          f"({ca['prime_frac']:.2%})")
    print(f"  composite-sf      = {ca['comp_count']}  "
          f"({1 - ca['prime_frac']:.2%})")
    print(f"  all square-free?  = {ca['all_square_free']}")
    print(f"  example carriers  = {ca['carriers'][:8]} …")
    print()

    # ---- 3. pack ----
    env = tse.pack(key, nonce)
    S = tse.cipher.supertrace(env)
    print("=" * 78)
    print("3  ·  pack into SAT envelope")
    print("=" * 78)
    print(f"  raw payload       = {K * 4} B")
    print(f"  envelope size     = {env.size * 8} B  "
          f"(float64 × {env.size})")
    print(f"  non-zero carriers = {int((env != 0).sum())}")
    print(f"  supertrace        = {S:+.6f}")
    print()

    # ---- 4. unpack + verify ----
    rt = tse.verify_roundtrip(env, key, nonce)
    print("=" * 78)
    print("4  ·  unpack + verify roundtrip")
    print("=" * 78)
    print(f"  tuples unpacked   = {rt['n_tuples']}")
    print(f"  tuples matched    = {rt['n_ok']}")
    print(f"  sf_k matched      = {rt['n_sf_ok']}")
    print(f"  all OK            = {rt['all_ok']}")
    if rt["mismatches"]:
        print("  mismatches:")
        for m in rt["mismatches"]:
            print(f"    {m}")
    print()

    # ---- 5. inspect first 16 ----
    unpacked = tse.unpack(env, key, nonce, n_tuples=K)
    print("=" * 78)
    print("5  ·  first 16 tuples  (recovered from envelope)")
    print("=" * 78)
    print(f"  {'k':>3}  {'a_k':>4}  {'b_k':>4}  {'c₀':>4}  "
          f"{'sf':>3}  {'kind':<9}  carrier  pool")
    print("  " + "-" * 68)
    carriers = ca["carriers"]
    for i, rec in enumerate(unpacked[:16]):
        q = carriers[i]
        pool = "prime" if tse.cipher.is_prime[q] else "composite-sf"
        print(f"  {rec['k']:>3d}  {rec['a']:>+4d}  {rec['b']:>+4d}  "
              f"{rec['c']:>+4d}  {rec['sf_k']:>3d}  {rec['kind']:<9s}  "
              f"{q:>5d}    {pool}")
    print()

    # ---- 6. verify Möbius ±1 property ----
    print("=" * 78)
    print("6  ·  verify: square-free coeffs are Möbius ±1 terms")
    print("=" * 78)
    non_sf_a = [t for t in tse.tuples
                if t["sf_k"] == 1 and abs(abs(t["a"]) - 1) > 1e-9]
    non_sf_b = [t for t in tse.tuples
                if t["sf_k"] == 1 and abs(abs(t["b"]) - 1) > 1e-9]
    print(f"  sf tuples with |a_k| ≠ 1 : {len(non_sf_a)}")
    print(f"  sf tuples with |b_k| ≠ 1 : {len(non_sf_b)}")
    print(f"  ⇒ all sf coeffs are Möbius ±1  : "
          f"{len(non_sf_a) == 0 and len(non_sf_b) == 0}")
    # Also check: non-sf tuples have a=b=0
    bad_ns = [t for t in tse.tuples
              if t["sf_k"] == 0 and (abs(t["a"]) > 1e-9
                                       or abs(t["b"]) > 1e-9)]
    print(f"  non-sf tuples with a≠0 or b≠0  : {len(bad_ns)}")
    print(f"  ⇒ non-sf tuples are trivial    : {len(bad_ns) == 0}")
    print()

    # ---- 7. supertrace across nonces ----
    print("=" * 78)
    print("7  ·  supertrace across 5 nonces")
    print("=" * 78)
    print(f"  {'nonce':<16}  {'prime%':>7}  {'supertrace':>14}  "
          f"{'all_ok':>7}")
    print("  " + "-" * 50)
    for n_i in range(5):
        nc = f"nonce{n_i}".encode() + b"\x00" * (12 - 6)
        ca_i = tse.carrier_analysis(nc)
        env_i = tse.pack(key, nc)
        rt_i = tse.verify_roundtrip(env_i, key, nc)
        S_i = tse.cipher.supertrace(env_i)
        print(f"  {nc.hex()[:14]:<16}  {ca_i['prime_frac']:>6.2%}  "
              f"{S_i:>+14.6f}  {str(rt_i['all_ok']):>7}")
    print()

    # ---- 8. K scaling ----
    print("=" * 78)
    print("8  ·  K scaling  ·  payload vs capacity")
    print("=" * 78)
    print(f"  {'K':>6}  {'payload':>9}  {'capacity':>10}  "
          f"{'sf%':>7}  {'prime%':>7}  {'fits?':>6}")
    print("  " + "-" * 56)
    for K_i in (16, 64, 256, 512, 1024, 2048):
        try:
            tse_i = TupleSATEnvelope(K=K_i, J_C=1.0, smooth=False)
            st_i = tse_i.stats()
            ca_i = tse_i.carrier_analysis(nonce)
            fits = "yes" if K_i * 4 <= tse_i.cipher.capacity else "no"
            print(f"  {K_i:>6d}  {K_i * 4:>9d}  "
                  f"{st_i['capacity_bytes']:>10d}  "
                  f"{st_i['sf_density']:>6.2%}  "
                  f"{ca_i['prime_frac']:>6.2%}  {fits:>6}")
        except ValueError as e:
            print(f"  {K_i:>6d}  ERROR: {e}")
    print()

    # ---- 9. summary ----
    print("=" * 78)
    print("9  ·  summary")
    print("=" * 78)
    print("  Tuple quadratics:")
    print("    a_k = σ_τ · c_{−k}     tau coeff   (Möbius term: ±1 or 0)")
    print("    b_k = σ_μ · c_{+k}     muon coeff  (Möbius term: ±1 or 0)")
    print("    c₀  = c_K              electron / DC")
    print("    sf_k = |μ(k)|          square-free signal ∈ {0, 1}")
    print()
    print("  SAT envelope packing:")
    print("    block_k = (a_k+128, b_k+128, c₀+128, sf_k)")
    print("    carrier_k chosen by 512-bit bit-address of (e, π, α)")
    print("    all carriers square-free (μ(q) ≠ 0)")
    print("    pool by address:")
    print("      {0, 3, 6}  →  prime (is_prime)")
    print("      {1, 4}     →  composite-sf (sf ∧ ¬prime)")
    print("      {2, 5, 7}  →  any-sf")
    print()
    print("  Pure Möbius: sf_k = 1 ⇒ a_k, b_k ∈ {−1, +1}")
    print("               sf_k = 0 ⇒ a_k = b_k = 0  (trivial)")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()