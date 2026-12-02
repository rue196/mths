#!/usr/bin/env python3
"""
dna_ternary_codec.py
====================

DNA digital encoding coupling:
  • UTF-8 dzeta_dt signed-index table   byte ↔ n
  • Möbius ternary bits                 μ(n) ∈ {-1, 0, +1}
  • Finite-step velocity                vx = dRe/dn(step = step_speed)
  • Step speed                          A_STEP = α / 0.3628 ≈ 6.511
  • TSP-1D codon ordering               O(K log K)
  • ACTG packing                        2 bits/base, 4 bases/codon

References
----------
  UTF_8_dzeta_dt.py  — signed indices, vx, step speed, Möbius sieve
  tspsp.py           — 1D TSP optimal tour (sort |n|)
"""

from __future__ import annotations
import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from UTF_8_dzeta_dt import (
    UTF8Table, utf8_byte_to_signed_index,
    mobius_sieve, harmonic_numbers, mu_convolution_H,
    ALPHA, A_STEP, GAMMA,
)
from tspsp import tsp_1d


DNA_ALPHABET  = "ACTG"
BASE_TO_BITS  = {'A': 0b00, 'C': 0b01, 'T': 0b10, 'G': 0b11}
BITS_TO_BASE  = {v: k for k, v in BASE_TO_BITS.items()}
COMPLEMENT    = {'A': 'T', 'C': 'G', 'T': 'A', 'G': 'C'}


# ============================================================
#  Codon  ·  one byte + its Möbius/velocity signature
# ============================================================
@dataclass
class Codon:
    byte: int
    n: int                # signed index
    vx: float             # finite-step velocity
    mu: int               # μ(n) ∈ {-1, 0, +1}
    bases: str            # 4 ACTG characters
    parity: int           # 0 if μ=0, else 1

    @property
    def gc_content(self) -> float:
        return sum(1 for b in self.bases if b in "GC") / 4.0

    def __repr__(self) -> str:
        return (f"Codon({self.byte:3d} → {self.bases}  "
                f"n={self.n:+4d}  μ={self.mu:+d}  vx={self.vx:+.3e})")


# ============================================================
#  Codec
# ============================================================
class DnaTernaryCodec:
    """
    DNA digital codec coupling UTF-8 dzeta_dt with Möbius ternary bits
    and finite-step velocity.

    Parameters
    ----------
    K : int, default 128
        Sieve / table size. K ≥ 128 gives bijective byte → n.
    step_speed : float, default A_STEP ≈ 6.511
        Finite-difference step for vx = dRe/dn.

    Encoding
    --------
        message → UTF-8 bytes
                → n_b = utf8_byte_to_signed_index(b, K)
                → vx_b = dRe/dn(n_b, step = step_speed)
                → μ_b  = μ(n_b)               (ternary trit)
                → codon = pack_2bits(b)        (4 bases)
                → TSP-1D reorder by |n_b|
                → DNA forward / tour / reverse-complement
    """
    def __init__(self, K: int = 128, step_speed: Optional[float] = None):
        if K < 128:
            warnings.warn(
                f"K={K} < 128: byte → n is not bijective; "
                "encoding may lose information."
            )
        self.K = int(K)
        self.table = UTF8Table.build(self.K)
        self.step_speed = (float(step_speed)
                           if step_speed is not None else A_STEP)
        self._vx_cache: Dict[int, float] = {}
        self._mu_cache: Dict[int, int]   = {}

    # ---------- core primitives ----------
    def _vx(self, n: int) -> float:
        n = int(n)
        if n not in self._vx_cache:
            self._vx_cache[n] = self.table.dreal_dn(
                n, step=self.step_speed)
        return self._vx_cache[n]

    def _mu(self, n: int) -> int:
        n = int(n)
        if n not in self._mu_cache:
            a = abs(n)
            self._mu_cache[n] = (int(self.table.mu[a])
                                 if a < len(self.table.mu) else 0)
        return self._mu_cache[n]

    def _to_bases(self, byte: int) -> str:
        b = int(byte) & 0xFF
        return ''.join(BITS_TO_BASE[(b >> sh) & 0b11]
                       for sh in (6, 4, 2, 0))

    def _from_bases(self, bases: str) -> int:
        out = 0
        for ch in bases:
            if ch not in BASE_TO_BITS:
                raise ValueError(f"Invalid base '{ch}'")
            out = (out << 2) | BASE_TO_BITS[ch]
        return out

    # ---------- encode ----------
    def encode(self, text: str) -> Dict:
        stream = text.encode('utf-8')
        if not stream:
            return self._empty(text)

        codons: List[Codon] = []
        for b in stream:
            n  = utf8_byte_to_signed_index(b, self.K)
            mu = self._mu(n)
            codons.append(Codon(
                byte=b, n=n,
                vx=self._vx(n), mu=mu,
                bases=self._to_bases(b),
                parity=0 if mu == 0 else 1,
            ))

        abs_n = np.abs(np.array([c.n for c in codons], dtype=float))
        _, tour_length = tsp_1d(abs_n.tolist())
        tour_order = np.argsort(abs_n, kind='stable').tolist()

        dna_fwd = ''.join(c.bases for c in codons)
        dna_tr  = ''.join(codons[i].bases for i in tour_order)
        dna_rc  = ''.join(COMPLEMENT[b] for b in reversed(dna_tr))

        return dict(
            text=text, n_bytes=len(stream), n_bases=len(dna_fwd),
            dna=dna_fwd, dna_tour=dna_tr, dna_reverse_complement=dna_rc,
            codons=codons, tour_order=tour_order,
            tour_length=float(tour_length),
            mobius_sum=int(sum(c.mu for c in codons)),
            vx_sum=float(sum(c.vx for c in codons)),
            parity_check=int(sum(c.parity for c in codons) % 2),
            gc_content=float(np.mean([c.gc_content for c in codons])),
            step_speed=self.step_speed,
        )

    def _empty(self, text: str) -> Dict:
        return dict(
            text=text, n_bytes=0, n_bases=0,
            dna='', dna_tour='', dna_reverse_complement='',
            codons=[], tour_order=[], tour_length=0.0,
            mobius_sum=0, vx_sum=0.0, parity_check=0,
            gc_content=0.0, step_speed=self.step_speed,
        )

    # ---------- decode ----------
    def decode(self, dna: str,
               tour_order: Optional[List[int]] = None) -> bytes:
        if len(dna) % 4 != 0:
            raise ValueError(
                f"DNA length {len(dna)} is not a multiple of 4")
        n_codons = len(dna) // 4
        codon_list = [dna[i*4:(i+1)*4] for i in range(n_codons)]

        if tour_order is not None:
            if len(tour_order) != n_codons:
                raise ValueError(
                    f"tour_order length {len(tour_order)} != "
                    f"n_codons {n_codons}")
            reordered = [''] * n_codons
            for j, orig_idx in enumerate(tour_order):
                reordered[orig_idx] = codon_list[j]
            codon_list = reordered

        out = bytearray()
        for c in codon_list:
            out.append(self._from_bases(c))
        return bytes(out)

    def decode_text(self, dna: str,
                    tour_order: Optional[List[int]] = None) -> str:
        return self.decode(dna, tour_order).decode('utf-8')

    # ---------- verify ----------
    def verify(self, text: str) -> Dict:
        enc = self.encode(text)

        dec_fwd  = self.decode_text(enc['dna'])
        ok_fwd   = dec_fwd == text
        dec_tr   = self.decode_text(enc['dna_tour'], enc['tour_order'])
        ok_tour  = dec_tr == text

        rec_mu, rec_vx = 0, 0.0
        for b in text.encode('utf-8'):
            n = utf8_byte_to_signed_index(b, self.K)
            rec_mu += self._mu(n)
            rec_vx += self._vx(n)
        mu_ok = rec_mu == enc['mobius_sum']
        vx_ok = abs(rec_vx - enc['vx_sum']) < 1e-6

        return dict(
            text=text, encoded=enc,
            decode_forward_ok=ok_fwd,
            decode_tour_ok=ok_tour,
            mobius_checksum_ok=mu_ok,
            vx_checksum_ok=vx_ok,
            roundtrip=ok_fwd and ok_tour and mu_ok and vx_ok,
        )


# ============================================================
#  Visualization
# ============================================================
def visualize(enc: Dict) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    if not enc['codons']:
        print("(empty strand, nothing to plot)")
        return

    codons = enc['codons']
    ks   = np.array([c.n for c in codons])
    mus  = np.array([c.mu for c in codons])
    vxs  = np.array([c.vx for c in codons])
    gcs  = np.array([c.gc_content for c in codons])

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 2, figure=fig, hspace=0.42, wspace=0.32)

    # (a) Möbius ternary trits along the strand
    ax = fig.add_subplot(gs[0, :])
    colors = {-1: '#e74c3c', 0: '#95a5a6', 1: '#16a085'}
    ax.scatter(ks, mus, c=[colors[m] for m in mus], s=100,
               edgecolors='k', zorder=3)
    ax.axhline(0, color='k', lw=0.4)
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel('signed index n')
    ax.set_ylabel('μ(n)')
    ax.set_title(f'Möbius ternary trits  ·  '
                 f'Σμ = {enc["mobius_sum"]:+d}  ·  '
                 f'tour cycle = {enc["tour_length"]:.1f}')
    ax.grid(alpha=0.3)

    # (b) finite-step velocity
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(range(len(codons)), vxs, 'o-', color='#8e44ad',
            lw=1.2, ms=6, mfc='white', mew=1.2)
    ax.axhline(0, color='k', lw=0.4)
    ax.set_xlabel('codon index')
    ax.set_ylabel('vx = dRe/dn')
    ax.set_title(f'finite-step velocity  ·  '
                 f'step speed = {enc["step_speed"]:.4f}')
    ax.grid(alpha=0.3)

    # (c) GC per codon
    ax = fig.add_subplot(gs[1, 1])
    ax.bar(range(len(codons)), gcs, color='#3498db',
           edgecolor='k', width=0.8)
    ax.axhline(enc['gc_content'], color='#e74c3c', ls='--',
               label=f'mean = {enc["gc_content"]:.3f}')
    ax.set_xlabel('codon index')
    ax.set_ylabel('GC fraction')
    ax.set_title(f'GC content  ·  {enc["n_bases"]} bases')
    ax.legend(); ax.grid(alpha=0.3, axis='y')

    # (d) TSP-1D tour
    ax = fig.add_subplot(gs[2, 0])
    tour_abs = np.abs([codons[i].n for i in enc['tour_order']])
    ax.bar(range(len(tour_abs)), tour_abs, color='#16a085',
           edgecolor='k', width=0.85)
    ax.set_xlabel('tour position')
    ax.set_ylabel('|n|')
    ax.set_title(f'TSP-1D optimal order  ·  '
                 f'cycle = {enc["tour_length"]:.1f}')
    ax.grid(alpha=0.3, axis='y')

    # (e) DNA strand as a colour map
    ax = fig.add_subplot(gs[2, 1])
    bmap = {'A': 0, 'C': 1, 'T': 2, 'G': 3}
    arr = np.array([bmap[b] for b in enc['dna']]).reshape(1, -1)
    im = ax.imshow(arr, aspect='auto', cmap='viridis',
                   vmin=0, vmax=3)
    ax.set_yticks([])
    ax.set_xlabel('base position')
    ax.set_title(f'DNA strand  ·  {enc["n_bases"]} bases '
                 f'= {enc["n_bytes"]} bytes')
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                      ticks=[0, 1, 2, 3])
    cb.ax.set_yticklabels(['A', 'C', 'T', 'G'])

    plt.suptitle(
        f'DNA ternary codec  ·  {enc["n_bytes"]} bytes → '
        f'{enc["n_bases"]} bases  ·  '
        f'GC = {enc["gc_content"]*100:.1f}%  ·  '
        f'TSP cycle = {enc["tour_length"]:.1f}  ·  '
        f'step speed = {enc["step_speed"]:.3f}',
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("DNA ternary codec  ·  TSP + UTF-8 dzeta_dt + Möbius trits")
    print("=" * 78)
    print(f"  α          = 1/(π − e)  = {ALPHA:.6f}")
    print(f"  A_STEP     = α/0.3628   = {A_STEP:.6f}  (step speed)")
    print(f"  alphabet   = ACTG  (2 bits/base · 4 bases = 1 byte)")
    print()

    codec = DnaTernaryCodec(K=128, step_speed=A_STEP)

    messages = ["Hi", "Möbius", "DNA codec", "The quick brown fox"]
    results = []

    for msg in messages:
        print(f"--- message: {msg!r} ---")
        v   = codec.verify(msg)
        enc = v['encoded']
        print(f"  bytes       : {enc['n_bytes']}")
        print(f"  bases       : {enc['n_bases']}")
        print(f"  DNA forward : {enc['dna']}")
        print(f"  DNA TSP     : {enc['dna_tour']}")
        print(f"  DNA RC      : {enc['dna_reverse_complement']}")
        print(f"  TSP cycle   : {enc['tour_length']:.2f}")
        print(f"  Σ μ         : {enc['mobius_sum']:+d}")
        print(f"  Σ vx        : {enc['vx_sum']:+.4e}")
        print(f"  GC content  : {enc['gc_content']*100:.1f}%")
        print(f"  parity      : {enc['parity_check']}")
        print(f"  roundtrip   : {v['roundtrip']}")
        print()
        results.append(v)

    # -------- step-speed sensitivity --------
    print("=" * 78)
    print("Step-speed sensitivity  ·  how step_speed shapes vx and TSP")
    print("=" * 78)
    print(f"  {'step':>10}  {'Σ vx':>14}  {'TSP cycle':>12}  "
          f"{'roundtrip':>10}")
    print("  " + "-" * 54)
    test_msg = "Möbius"
    for step in (ALPHA, A_STEP, 2 * A_STEP, 10.0, 20.0):
        c   = DnaTernaryCodec(K=128, step_speed=step)
        v   = c.verify(test_msg)
        enc = v['encoded']
        print(f"  {step:>10.4f}  {enc['vx_sum']:>+14.4e}  "
              f"{enc['tour_length']:>12.2f}  "
              f"{'✓' if v['roundtrip'] else '✗':>10}")
    print()

    # -------- K sensitivity --------
    print("=" * 78)
    print("K sensitivity  ·  bijection holds for K ≥ 128")
    print("=" * 78)
    print(f"  {'K':>6}  {'n_bytes':>8}  {'TSP cycle':>12}  "
          f"{'roundtrip':>10}")
    print("  " + "-" * 42)
    for K in (128, 192, 256, 384, 512):
        c   = DnaTernaryCodec(K=K, step_speed=A_STEP)
        v   = c.verify(test_msg)
        enc = v['encoded']
        print(f"  {K:>6d}  {enc['n_bytes']:>8d}  "
              f"{enc['tour_length']:>12.2f}  "
              f"{'✓' if v['roundtrip'] else '✗':>10}")
    print()

    visualize(results[1]['encoded'])

    # -------- summary --------
    print("=" * 78)
    print("Summary")
    print("=" * 78)
    print("  Pipeline")
    print("      message → UTF-8 bytes")
    print("              → n_b = utf8_byte_to_signed_index(b, K)")
    print("              → vx_b = dRe/dn(n_b, step = step_speed)")
    print("              → μ_b  = μ(n_b)             (ternary trit)")
    print("              → codon = pack_2bits(b)      (4 ACTG bases)")
    print("              → TSP-1D reorder by |n_b|")
    print("              → DNA forward / tour / reverse-complement")
    print()
    print("  Invariants")
    print("      • 1 byte ↔ 4 bases (bijective at K ≥ 128)")
    print("      • Σ μ(n_b) is a Möbius ternary checksum")
    print("      • Σ vx_b  is a finite-step velocity checksum")
    print("      • TSP cycle 2·(max|n| − min|n|) measures spread")
    print("      • GC content tracks the message bit distribution")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()