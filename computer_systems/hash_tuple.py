#!/usr/bin/env python3
"""
muon_tau_tuple_hash.py
======================

Hash version of muon_tau_tuple.py.

Same tuple quadratics (unchanged):
    a_k  = σ_τ · c_{−k}       tau coefficient    (Möbius term ±1 or 0)
    b_k  = σ_μ · c_{+k}       muon coefficient   (Möbius term ±1 or 0)
    c₀   = c_K                electron / DC
    sf_k = |μ(k)|             square-free signal ∈ {0, 1}

    Q_k(x) = a_k·x² + b_k·x + c₀
    ρ(t)   = Σ_k sf_k · Q_k( e^{i·t·k/α_k} )

Added hash structures (all SHA-512, 64 B each):

    1. tuple digest    H_k    = SHA-512( k ‖ a ‖ b ‖ c ‖ sf )   (canonical 32 B)
    2. hash chain      h_k    = SHA-512( h_{k−1} ‖ tuple_k ),   h_0 = SHA-512(GENESIS)
    3. Merkle root     M      = binary Merkle tree over {H_k}
    4. fingerprint     F      = SHA-512( ρ(t_1) ‖ … ‖ ρ(t_n) )

Verification:
    verify()          — audit digests / chain / Merkle / fingerprint
    prove(k)          — Merkle inclusion proof for tuple k
    tamper_test(k)    — check which structures catch a single-tuple tamper
    verify_with_tuples — verify CompactHashSignal against original tuples

CompactHashSignal: wire-transmittable hash-only form:
    magic ‖ K ‖ merkle ‖ fingerprint ‖ n_chain ‖ chain

Statistics preserved:
    sf density → 6/π² = 1/ζ(2)   ·   sf coeffs still Möbius ±1
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---- reuse tuple-building from muon_tau_tuple.py ----
from muon_tau_tuple import (
    TupleQuadraticSignal,
    QuadraticTuple,
)
from OK_conv_tau_muon_512 import (
    OKRealClock, mobius_sieve,
    PI, E, ALPHA, A_STEP, DENSITY,
)
from complete_planes_spectral_sum import alpha_at


# ============================================================
#  Constants
# ============================================================
HASH_BYTES        = 64              # SHA-512 → 512 bits
TUPLE_WIRE_FMT    = ">I3dB3x"       # k, a, b, c, sf_k, pad → 32 B
TUPLE_WIRE_BYTES  = struct.calcsize(TUPLE_WIRE_FMT)   # = 32
GENESIS_TAG       = b"MUON_TAU_TUPLE_HASH_GENESIS_v1"


# ============================================================
#  Canonical tuple serialization
# ============================================================
def pack_tuple_bytes(t: QuadraticTuple) -> bytes:
    """
    Canonical 32-byte serialization:
        k (u32) ‖ a (f64) ‖ b (f64) ‖ c (f64) ‖ sf_k (u8) ‖ 3 pad
    """
    return struct.pack(
        TUPLE_WIRE_FMT,
        int(t.k), float(t.a), float(t.b), float(t.c),
        int(t.sf_k) & 0xFF,
    )


def unpack_tuple_bytes(buf: bytes) -> Dict:
    k, a, b, c, sf_k = struct.unpack(TUPLE_WIRE_FMT, buf[:TUPLE_WIRE_BYTES])
    return dict(k=int(k), a=float(a), b=float(b),
                c=float(c), sf_k=int(sf_k))


def tuple_digest(t: QuadraticTuple) -> bytes:
    """SHA-512 digest of the canonical tuple bytes."""
    return hashlib.sha512(pack_tuple_bytes(t)).digest()


# ============================================================
#  Hash chain
# ============================================================
def genesis_hash() -> bytes:
    return hashlib.sha512(GENESIS_TAG).digest()


def build_hash_chain(tuples: List[QuadraticTuple]) -> List[bytes]:
    """
    h_0  = SHA-512(GENESIS)
    h_k  = SHA-512(h_{k−1} ‖ tuple_k)     k = 1..K
    """
    chain: List[bytes] = []
    h = genesis_hash()
    for t in tuples:
        h = hashlib.sha512(h + pack_tuple_bytes(t)).digest()
        chain.append(h)
    return chain


def verify_chain(tuples: List[QuadraticTuple],
                 chain: List[bytes]
                 ) -> Tuple[bool, int]:
    """Verify the chain. Returns (ok, first_bad_index or −1)."""
    if len(tuples) != len(chain):
        return False, min(len(tuples), len(chain))
    h = genesis_hash()
    for i, t in enumerate(tuples):
        h = hashlib.sha512(h + pack_tuple_bytes(t)).digest()
        if h != chain[i]:
            return False, i
    return True, -1


# ============================================================
#  Merkle tree
# ============================================================
def _hash_pair(left: bytes, right: bytes) -> bytes:
    return hashlib.sha512(left + right).digest()


def merkle_root(digests: List[bytes]) -> bytes:
    """Binary Merkle tree root. Odd node promoted by duplicating."""
    if not digests:
        return genesis_hash()
    layer = list(digests)
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        layer = [_hash_pair(layer[i], layer[i + 1])
                 for i in range(0, len(layer), 2)]
    return layer[0]


def merkle_proof(digests: List[bytes], idx: int
                 ) -> List[Tuple[bytes, str]]:
    """
    Merkle inclusion proof for the leaf at position idx.
    Returns list of (sibling_hash, 'L'|'R') pairs.
    """
    n = len(digests)
    if idx < 0 or idx >= n:
        raise ValueError(f"index {idx} out of range [0, {n})")
    layer = list(digests)
    idx_layer = idx
    proof: List[Tuple[bytes, str]] = []
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        sibling = idx_layer ^ 1
        side = "R" if idx_layer % 2 == 0 else "L"
        proof.append((layer[sibling], side))
        idx_layer //= 2
        layer = [_hash_pair(layer[i], layer[i + 1])
                 for i in range(0, len(layer), 2)]
    return proof


def verify_proof(leaf: bytes,
                 proof: List[Tuple[bytes, str]],
                 root: bytes) -> bool:
    h = leaf
    for sibling, side in proof:
        if side == "L":
            h = _hash_pair(sibling, h)
        else:
            h = _hash_pair(h, sibling)
    return h == root


# ============================================================
#  Spectral fingerprint
# ============================================================
def spectral_fingerprint(tq: TupleQuadraticSignal,
                          n_samples: int = 32) -> bytes:
    """
    SHA-512 of ρ(t) sampled at n_samples evenly-spaced t points.
        ρ(t) = Σ_k sf_k · Q_k( e^{i·t·k/α_k} )
    """
    t_grid = np.linspace(0.0, 2.0 * PI, n_samples)
    rho = tq.spectral_density(t_grid)
    buf = bytearray()
    buf.extend(struct.pack(">I", int(n_samples)))
    for z in rho:
        buf.extend(struct.pack(">dd", float(z.real), float(z.imag)))
    return hashlib.sha512(bytes(buf)).digest()


# ============================================================
#  HashedTupleQuadraticSignal
# ============================================================
@dataclass
class HashedSignal:
    tuples:      List[QuadraticTuple]
    digests:     List[bytes]
    chain:       List[bytes]
    merkle:      bytes
    fingerprint: bytes
    K:           int
    sf_density:  float


class HashedTupleQuadraticSignal:
    """
    Tuple quadratics + SHA-512 hash structures.

    Wraps a TupleQuadraticSignal, adds:
        · per-tuple SHA-512 digests
        · hash chain
        · Merkle root
        · spectral fingerprint
    and provides verification / proof / tamper-test helpers.
    """

    def __init__(self, K: int = 64, J_C: float = 1.0,
                 smooth: bool = False, fp_samples: int = 32):
        self.tq = TupleQuadraticSignal(K=K, J_C=J_C, smooth=smooth)
        self.K = int(K)
        self.fp_samples = int(fp_samples)
        self._build_hashes()

    # --------------------------------------------------------
    def _build_hashes(self):
        self.digests     = [tuple_digest(t) for t in self.tq.tuples]
        self.chain       = build_hash_chain(self.tq.tuples)
        self.merkle      = merkle_root(self.digests)
        self.fingerprint = spectral_fingerprint(self.tq, self.fp_samples)

    # --------------------------------------------------------
    def verify(self) -> Dict:
        """Full audit of all hash structures."""
        ok_digest = sum(
            1 for t, d in zip(self.tq.tuples, self.digests)
            if tuple_digest(t) == d
        )
        ok_chain, first_bad = verify_chain(self.tq.tuples, self.chain)
        ok_merkle = merkle_root(self.digests) == self.merkle
        ok_fp     = spectral_fingerprint(self.tq, self.fp_samples) \
                    == self.fingerprint
        return dict(
            n=len(self.tq.tuples),
            digests_ok=ok_digest,
            all_digests_ok=(ok_digest == len(self.tq.tuples)),
            chain_ok=ok_chain,
            first_bad_chain=first_bad,
            merkle_ok=ok_merkle,
            fingerprint_ok=ok_fp,
        )

    # --------------------------------------------------------
    def prove(self, k: int) -> Dict:
        """Merkle inclusion proof for tuple k."""
        if k < 1 or k > self.K:
            raise ValueError(f"k = {k} out of range [1, {self.K}]")
        idx   = k - 1
        proof = merkle_proof(self.digests, idx)
        ok    = verify_proof(self.digests[idx], proof, self.merkle)
        return dict(
            k=k,
            n_steps=len(proof),
            leaf=self.digests[idx].hex()[:32] + "…",
            root=self.merkle.hex()[:32] + "…",
            valid=ok,
        )

    # --------------------------------------------------------
    def tamper_test(self, k: int, delta: float = 0.001) -> Dict:
        """Tamper a single tuple and check which structures catch it."""
        tuples2 = list(self.tq.tuples)
        orig    = tuples2[k - 1]
        tuples2[k - 1] = QuadraticTuple(
            k=orig.k,
            a=orig.a + float(delta),
            b=orig.b, c=orig.c,
            sf_k=orig.sf_k,
            sf_a=orig.sf_a, sf_b=orig.sf_b, sf_c=orig.sf_c,
            chirality_a=orig.chirality_a,
            chirality_b=orig.chirality_b,
        )
        new_digests = [tuple_digest(t) for t in tuples2]
        new_chain   = build_hash_chain(tuples2)
        new_merkle  = merkle_root(new_digests)

        digest_changed = new_digests[k - 1] != self.digests[k - 1]
        chain_bad_at   = -1
        for i in range(len(new_chain)):
            if new_chain[i] != self.chain[i]:
                chain_bad_at = i + 1     # 1-indexed
                break
        merkle_changed = new_merkle != self.merkle
        return dict(
            k=k,
            digest_changed=digest_changed,
            chain_bad_at=chain_bad_at,
            merkle_changed=merkle_changed,
            detection_ok=(digest_changed and chain_bad_at >= 1
                          and merkle_changed),
        )

    # --------------------------------------------------------
    def summary(self) -> str:
        st = self.tq
        return "\n".join([
            "=" * 76,
            "Hashed tuple quadratic  ·  SHA-512  ·  square-free",
            "=" * 76,
            f"  K                 : {self.K}",
            f"  J_C               : {st.J_C}",
            f"  smooth            : {st.smooth}",
            f"  sf density        : {st.sf_density:.6f}",
            f"  6/π²              : {DENSITY:.6f}",
            f"  quadratic         : {st.n_quad}",
            f"  trivial           : {st.n_triv}",
            "",
            f"  digests           : {len(self.digests)} × {HASH_BYTES} B "
            f"= {len(self.digests) * HASH_BYTES} B",
            f"  chain             : {len(self.chain)} × {HASH_BYTES} B",
            f"  merkle root       : {self.merkle.hex()[:32]}…",
            f"  fingerprint       : {self.fingerprint.hex()[:32]}…",
        ])


# ============================================================
#  CompactHashSignal  ·  hash-only wire form
# ============================================================
_COMPACT_MAGIC = b"HTS1"
_COMPACT_FIXED = 4 + 4 + HASH_BYTES + HASH_BYTES + 4    # 140 B


class CompactHashSignal:
    """
    Hash-only wire representation:
        magic ‖ K ‖ merkle ‖ fingerprint ‖ n_chain ‖ chain

    A verifier WITH the original tuples can confirm chain and Merkle.
    A verifier WITHOUT tuples can still check the fingerprint alone.
    """

    def __init__(self, hsig: HashedTupleQuadraticSignal):
        self.chain       = list(hsig.chain)
        self.merkle      = hsig.merkle
        self.fingerprint = hsig.fingerprint
        self.K           = hsig.K

    # --------------------------------------------------------
    def serialize(self) -> bytes:
        buf = bytearray()
        buf.extend(_COMPACT_MAGIC)
        buf.extend(struct.pack(">I", self.K))
        buf.extend(self.merkle)
        buf.extend(self.fingerprint)
        buf.extend(struct.pack(">I", len(self.chain)))
        for h in self.chain:
            buf.extend(h)
        return bytes(buf)

    @classmethod
    def deserialize(cls, data: bytes) -> "CompactHashSignal":
        if data[:4] != _COMPACT_MAGIC:
            raise ValueError(f"bad magic {data[:4]!r}")
        K           = struct.unpack(">I", data[4:8])[0]
        merkle      = data[8:8 + HASH_BYTES]
        fingerprint = data[8 + HASH_BYTES:8 + 2 * HASH_BYTES]
        n_chain     = struct.unpack(
            ">I", data[8 + 2 * HASH_BYTES:8 + 2 * HASH_BYTES + 4])[0]
        off = 8 + 2 * HASH_BYTES + 4
        chain = []
        for _ in range(n_chain):
            chain.append(data[off:off + HASH_BYTES])
            off += HASH_BYTES
        obj = cls.__new__(cls)
        obj.chain       = chain
        obj.merkle      = merkle
        obj.fingerprint = fingerprint
        obj.K           = K
        return obj

    # --------------------------------------------------------
    def verify_with_tuples(self,
                            tuples: List[QuadraticTuple]) -> Dict:
        ok_chain, bad = verify_chain(tuples, self.chain)
        digests   = [tuple_digest(t) for t in tuples]
        ok_merkle = merkle_root(digests) == self.merkle
        return dict(
            chain_ok=ok_chain,
            first_bad=bad,
            merkle_ok=ok_merkle,
            n=len(tuples),
        )

    def verify_fingerprint_only(self,
                                 tq: TupleQuadraticSignal,
                                 n_samples: int = 32) -> bool:
        """Fingerprint-only check — verifier can skip Merkle/chain."""
        return spectral_fingerprint(tq, n_samples) == self.fingerprint

    def size_bytes(self) -> int:
        return _COMPACT_FIXED + len(self.chain) * HASH_BYTES


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 76)
    print("Hashed tuple quadratic  ·  SHA-512  ·  square-free")
    print("=" * 76)
    print(f"  α              = 1/(π − e)   = {ALPHA:.6f}")
    print(f"  A_STEP                        = {A_STEP:.6f}")
    print(f"  6/π²                          = {DENSITY:.6f}")
    print(f"  tuple wire                    = {TUPLE_WIRE_BYTES} B / tuple")
    print(f"  hash                          = SHA-512  ({HASH_BYTES} B)")
    print()

    # ---- 1 · build + hash ----
    K    = 64
    hsig = HashedTupleQuadraticSignal(K=K, J_C=1.0,
                                       smooth=False, fp_samples=32)
    print(hsig.summary())
    print()

    # ---- 2 · verify ----
    print("=" * 76)
    print("2  ·  verify all hash structures")
    print("=" * 76)
    vr = hsig.verify()
    for key, val in vr.items():
        print(f"  {key:<20s} = {val}")
    print()

    # ---- 3 · Merkle proofs ----
    print("=" * 76)
    print("3  ·  Merkle inclusion proof")
    print("=" * 76)
    print(f"  {'k':>3}  {'n_steps':>8}  {'valid':>6}")
    print("  " + "-" * 22)
    for k_probe in (1, 17, 32, 64):
        pr = hsig.prove(k_probe)
        print(f"  {k_probe:>3d}  {pr['n_steps']:>8d}  {pr['valid']:>6}")
    print()

    # ---- 4 · tamper detection ----
    print("=" * 76)
    print("4  ·  tamper detection  (single tuple +Δ)")
    print("=" * 76)
    print(f"  {'k':>3}  {'Δdigest':>8}  {'chain@':>8}  "
          f"{'Δmerkle':>8}  {'caught':>7}")
    print("  " + "-" * 42)
    for k_probe in (1, 17, 32, 64):
        tt = hsig.tamper_test(k_probe)
        print(f"  {k_probe:>3d}  "
              f"{str(tt['digest_changed']):>8}  "
              f"{tt['chain_bad_at']:>8d}  "
              f"{str(tt['merkle_changed']):>8}  "
              f"{str(tt['detection_ok']):>7}")
    print()

    # ---- 5 · compact hash-only wire ----
    print("=" * 76)
    print("5  ·  compact hash-only signal")
    print("=" * 76)
    chs   = CompactHashSignal(hsig)
    wire  = chs.serialize()
    print(f"  K                  = {chs.K}")
    print(f"  chain bytes        = {K * HASH_BYTES} B")
    print(f"  merkle root        = {HASH_BYTES} B")
    print(f"  fingerprint        = {HASH_BYTES} B")
    print(f"  compact wire       = {len(wire)} B")
    chk = chs.verify_with_tuples(hsig.tq.tuples)
    print(f"  verify with tuples :")
    for key, val in chk.items():
        print(f"    {key:<15s} = {val}")
    fp_only = chs.verify_fingerprint_only(hsig.tq, n_samples=32)
    print(f"  fingerprint-only   = {fp_only}")
    print()

    # ---- 6 · serialize roundtrip ----
    print("=" * 76)
    print("6  ·  serialize / deserialize roundtrip")
    print("=" * 76)
    chs2 = CompactHashSignal.deserialize(wire)
    print(f"  K match            = {chs2.K == chs.K}")
    print(f"  merkle match       = {chs2.merkle == chs.merkle}")
    print(f"  fingerprint match  = {chs2.fingerprint == chs.fingerprint}")
    print(f"  chain match        = {chs2.chain == chs.chain}")
    chk2 = chs2.verify_with_tuples(hsig.tq.tuples)
    print(f"  full re-verify     = "
          f"{chk2['chain_ok'] and chk2['merkle_ok']}")
    print()

    # ---- 7 · statistics preserved ----
    print("=" * 76)
    print("7  ·  statistics preserved")
    print("=" * 76)
    st = hsig.tq
    sos = st.signal_of_signals()
    print(f"  sf density         = {st.sf_density:.6f}")
    print(f"  6/π²               = {DENSITY:.6f}")
    print(f"  |Δ|                = "
          f"{abs(st.sf_density - DENSITY):.6f}")
    print(f"  quadratic tuples   = {st.n_quad}")
    print(f"  trivial tuples     = {st.n_triv}")
    print(f"  Σ a_k·sf_k         = {sos[0]:+.6f}")
    print(f"  Σ b_k·sf_k         = {sos[1]:+.6f}")
    print(f"  Σ c₀·sf_k          = {sos[2]:+.6f}")
    print()

    # ---- 8 · Möbius ±1 invariant preserved under hashing ----
    print("=" * 76)
    print("8  ·  Möbius ±1 invariant preserved")
    print("=" * 76)
    sf_tuples = [t for t in hsig.tq.tuples if t.sf_k == 1]
    bad_a     = [t for t in sf_tuples if abs(abs(t.a) - 1) > 1e-9]
    bad_b     = [t for t in sf_tuples if abs(abs(t.b) - 1) > 1e-9]
    print(f"  sf tuples          = {len(sf_tuples)}")
    print(f"  with |a_k| ≠ 1     = {len(bad_a)}")
    print(f"  with |b_k| ≠ 1     = {len(bad_b)}")
    print(f"  ⇒ Möbius ±1 intact = "
          f"{len(bad_a) == 0 and len(bad_b) == 0}")
    print()

    # ---- 9 · K scaling ----
    print("=" * 76)
    print("9  ·  K scaling  ·  wire sizes")
    print("=" * 76)
    print(f"  {'K':>6}  {'tuple_B':>9}  {'hash_B':>9}  "
          f"{'ratio':>7}  {'sf%':>7}")
    print("  " + "-" * 48)
    for K_i in (16, 32, 64, 128, 256, 512):
        h       = HashedTupleQuadraticSignal(K=K_i, smooth=False,
                                               fp_samples=16)
        tuple_B = K_i * TUPLE_WIRE_BYTES
        hash_B  = K_i * HASH_BYTES + 2 * HASH_BYTES + 8
        ratio   = hash_B / max(tuple_B, 1)
        print(f"  {K_i:>6d}  {tuple_B:>9d}  {hash_B:>9d}  "
              f"{ratio:>6.2f}x  {h.tq.sf_density:>6.2%}")
    print()

    # ---- 10 · summary ----
    print("=" * 76)
    print("10  ·  summary")
    print("=" * 76)
    print("  Tuple quadratics  (unchanged from muon_tau_tuple.py):")
    print("    a_k  = σ_τ · c_{−k}      tau      (Möbius term ±1 or 0)")
    print("    b_k  = σ_μ · c_{+k}      muon     (Möbius term ±1 or 0)")
    print("    c₀   = c_K               electron / DC")
    print("    sf_k = |μ(k)|            square-free signal")
    print()
    print("  Hash structures  (new):")
    print("    1. tuple digest   SHA-512(k ‖ a ‖ b ‖ c ‖ sf)  32 B tuple")
    print("    2. hash chain     h_k = SHA-512(h_{k−1} ‖ tuple_k)")
    print("    3. Merkle root    binary tree over {H_k}")
    print("    4. fingerprint    SHA-512 of ρ(t) at n samples")
    print()
    print("  Verification:")
    print("    verify()             audit digests / chain / merkle / fp")
    print("    prove(k)             Merkle inclusion proof")
    print("    tamper_test(k)       single-tuple tamper detection")
    print("    CompactHashSignal    hash-only wire form for transmission")
    print()
    print("  All statistics preserved:  sf density → 6/π², Möbius ±1 intact.")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()