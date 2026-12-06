#!/usr/bin/env python3
"""
mosb_nand_ssd.py
================

NAND-flash version of MOSB_SSD_DRAM.py.

Same signal pipeline:
    ALU reg2sig → ALU arclength → even-even coupling → E(t)

Different access model:
    DRAM                                 NAND
    ────                                 ────
    cell read       O(1)                 page read     O(N_half) → page buffer
    cell write      O(1) in place        page program  O(N_half), requires erased
    no erase                             block erase   O(N_blocks) sectors
    no wear                              wear counter  → bad block at threshold
    no ECC                               Möbius trit   (s1, s2) per page
    random cell access                   column reads  from page buffer only

Access primitives
-----------------
    page_read(blk, pg)              O(N_half) → page buffer, t_R ≈ 50 µs
    read_column(col)                O(T)     from page buffer,  t_C ≈ 10 ns
    read_burst(start, n)            O(n·T)   from page buffer
    page_program(blk, pg, vals)     O(N_half), t_P ≈ 400 µs
    block_erase(blk)                O(block), t_E ≈ 3 ms, wear++

Readout
-------
    read_column(col, t) = page_buffer[col] · s_x[row] · E(t)
    E(t)                = (S_νμ + S_ντ) · cos(ω t)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ---- input signal + arclength (alu_finite_step.py) ----
from alu_finite_step import QuantumALU, ALPHA, A_STEP

# ---- coupling / even-even / AC carrier (coupling_Q_entanglement.py) ----
from coupling_Q_entanglement import (
    chiral_angles, entangled_coupling, even_even_mask,
    point_particle_density, compute_S_mu_tau, ac_carrier_field,
    make_geo_events, PI,
)

# ---- DC gate for E(t) ----
from DC_chirp import DCMobiusGate, mobius_sieve


# ============================================================
#  Timing model (NAND-reality, not simulated sleeps)
# ============================================================
NAND_TIMING = dict(
    page_read_us     = 50.0,
    page_program_us  = 400.0,
    block_erase_us   = 3000.0,
    column_read_ns   = 10.0,
)


# ============================================================
#  ALU arclength  (identical to DRAM version)
# ============================================================
def alu_travel(s: np.ndarray) -> np.ndarray:
    ds = np.abs(np.diff(s, prepend=s[0]))
    return np.cumsum(ds) + 1e-9


# ============================================================
#  NAND SSD
# ============================================================
class MOSB_NAND_SSD:
    """
    NAND-flash SSD with page-buffer semantics.

    Physical layout:
        blocks       blk ∈ [0, n_blocks)
        pages        pg  ∈ [0, pages_per_block)
        columns      col ∈ [0, N_half)
        cell(blk, pg, col) → coupling value from even-even G

    Each page = one row of the compact even-even coupling matrix
        G_compact[row, :] with row = blk·pages_per_block + pg
    The signal row associated to that page is s_x[row].

    A page must be programmed before it can be read.  Erase is per
    block and resets all its pages to 1.0 (NAND "all ones" convention)
    while incrementing the block's wear counter.
    """

    def __init__(self,
                 K_alu:           int   = 128,
                 pages_per_block: int   = 8,
                 register_x:      float = 7.0,
                 K_ci:            int   = 20,
                 density_weight:  float = 0.5,
                 omega:           float = 1.0,
                 t_samples:       int   = 256,
                 seed:            int   = 2024,
                 max_pe_cycles:   int   = 100,
                 preload:         bool  = True):
        self.K_alu          = int(K_alu)
        self.register_x     = float(register_x)
        self.density_weight = float(density_weight)
        self.omega          = float(omega)
        self.t_samples      = int(t_samples)
        self.seed           = int(seed)
        self.pages_per_block = int(pages_per_block)
        self.max_pe_cycles  = int(max_pe_cycles)

        # ---------- 1. input signal + arclength ----------
        self.alu      = QuantumALU(self.K_alu)
        self.s_x_full = self.alu.reg2sig(self.register_x)
        self.N        = self.K_alu
        self.N_half   = self.N // 2

        self.L_full = alu_travel(self.s_x_full)
        self.L_ref  = (float(np.median(self.L_full[self.L_full > 1e-9]))
                       if np.any(self.L_full > 1e-9) else 1.0)

        # ---------- 2. event times → chiral bond ----------
        self.t_events, _ = make_geo_events(
            n_events=self.N, seed=self.seed)
        chi_full = chiral_angles(self.t_events)

        # ---------- 3. full coupling matrix ----------
        kappa_full = np.sqrt(
            np.outer(self.L_full, self.L_full)) / self.L_ref
        kappa_full = np.clip(kappa_full, 0.0, 1.0)

        dchi_full = np.abs(chi_full[:, None] - chi_full[None, :])
        dchi_full = (dchi_full + PI) % (2 * PI) - PI
        w_full    = np.abs(dchi_full) / PI

        rho_full = point_particle_density(self.N, self.s_x_full)
        rho_max  = float(np.max(rho_full)) if rho_full.size else 1.0
        rho_norm = (rho_full / (rho_max + 1e-12)
                    if rho_max > 1e-12 else rho_full)
        rho_ij_full = np.sqrt(np.maximum(
            rho_norm[:, None] * rho_norm[None, :], 0.0))
        modulation = ((1.0 - self.density_weight)
                      + self.density_weight * rho_ij_full)

        G_full = w_full * kappa_full * modulation
        np.fill_diagonal(G_full, 0.0)

        # ---------- 4. even-even mask ----------
        self.G_even_full, self.mask = entangled_coupling(G_full)

        # ---------- 5. compact even-even coupling ----------
        self.G_compact = self.G_even_full[::2, ::2].astype(float)
        self.s_x       = self.s_x_full[::2].astype(float)
        self.L         = self.L_full[::2].astype(float)

        # ---------- 6. NAND geometry ----------
        self.n_pages = self.N_half              # one page per row
        if self.n_pages % self.pages_per_block != 0:
            raise ValueError(
                f"N_half = {self.n_pages} is not divisible by "
                f"pages_per_block = {self.pages_per_block}")
        self.n_blocks = self.n_pages // self.pages_per_block

        # ---------- 7. cell array (starts NAND-erased: all 1.0) ----------
        self.cells = np.ones(
            (self.n_blocks, self.pages_per_block, self.N_half),
            dtype=float)
        self.programmed = np.zeros(
            (self.n_blocks, self.pages_per_block), dtype=bool)

        # ---------- 8. wear + bad-block state ----------
        self.wear       = np.zeros(self.n_blocks, dtype=np.int64)
        self.bad_blocks = np.zeros(self.n_blocks, dtype=bool)

        # ---------- 9. ECC (two scalar checksums per page) ----------
        self._mu_sieve = mobius_sieve(max(self.K_alu, 128))
        self._mu_weights = np.array([
            float(self._lookup_mu(k)) for k in range(self.N_half)
        ])
        self.ecc_s1 = np.zeros(
            (self.n_blocks, self.pages_per_block), dtype=np.int64)
        self.ecc_s2 = np.zeros(
            (self.n_blocks, self.pages_per_block), dtype=np.int64)

        # ---------- 10. page buffer ----------
        self.page_buffer      = np.zeros(self.N_half, dtype=float)
        self.buffer_address:  Optional[Tuple[int, int]] = None

        # ---------- 11. AC carrier E(t) = (S_νμ+S_ντ)·cos(ωt) ----------
        self.gate   = DCMobiusGate(K=K_ci)
        self.t_axis = np.linspace(0.0, self.gate.period, self.t_samples)
        self.S_mu, self.S_tau = compute_S_mu_tau(
            self.t_axis, self.gate, N_events=41)
        self.E_ac = ac_carrier_field(
            self.t_axis, self.S_mu, self.S_tau, omega=self.omega)

        # ---------- 12. timing log ----------
        self._timing = {
            'page_read': [], 'page_program': [],
            'block_erase': [], 'column_read': [],
        }

        # ---------- 13. factory preload ----------
        if preload:
            self._factory_preload()

    # ==================================================
    #  Internal helpers
    # ==================================================
    def _lookup_mu(self, k: int) -> int:
        if 0 <= k < len(self._mu_sieve):
            return int(self._mu_sieve[k])
        return 0

    def _compute_ecc(self, values: np.ndarray) -> Tuple[int, int]:
        s1 = int(round(float(np.sum(values)) * 1e6))
        s2 = int(round(float(np.dot(values, self._mu_weights)) * 1e6))
        return s1, s2

    def _check_block(self, blk: int) -> None:
        if not (0 <= blk < self.n_blocks):
            raise ValueError(
                f"block {blk} out of range 0..{self.n_blocks - 1}")

    def _check_page(self, pg: int) -> None:
        if not (0 <= pg < self.pages_per_block):
            raise ValueError(
                f"page {pg} out of range 0..{self.pages_per_block - 1}")

    def _write_page_cells(self, blk: int, pg: int,
                          values: np.ndarray) -> None:
        self.cells[blk, pg, :] = values
        self.programmed[blk, pg] = True
        s1, s2 = self._compute_ecc(values)
        self.ecc_s1[blk, pg] = s1
        self.ecc_s2[blk, pg] = s2

    def _factory_preload(self) -> None:
        for blk in range(self.n_blocks):
            for pg in range(self.pages_per_block):
                row = blk * self.pages_per_block + pg
                self._write_page_cells(blk, pg, self.G_compact[row, :])

    def _row_of(self, blk: int, pg: int) -> int:
        return blk * self.pages_per_block + pg

    # ==================================================
    #  Page read  ·  array → page buffer
    # ==================================================
    def page_read(self, blk: int, pg: int) -> Dict:
        """NAND page read.  Transfers a whole page to the buffer."""
        self._check_block(blk)
        self._check_page(pg)
        if self.bad_blocks[blk]:
            raise RuntimeError(f"block {blk} is bad")
        if not self.programmed[blk, pg]:
            raise RuntimeError(
                f"page ({blk},{pg}) is erased — nothing to read")

        t0 = time.perf_counter()
        s1_stored = self.ecc_s1[blk, pg]
        s2_stored = self.ecc_s2[blk, pg]
        s1_rec, s2_rec = self._compute_ecc(self.cells[blk, pg, :])
        ecc_ok = (s1_rec == s1_stored) and (s2_rec == s2_stored)

        self.page_buffer[:] = self.cells[blk, pg, :]
        self.buffer_address = (blk, pg)

        dt = time.perf_counter() - t0
        self._timing['page_read'].append(dt)
        return dict(
            address=(blk, pg),
            amplitudes=self.page_buffer.copy(),
            ecc_ok=ecc_ok,
            t_real_us=dt * 1e6,
            t_nand_us=NAND_TIMING['page_read_us'],
        )

    # ==================================================
    #  Column read  ·  page buffer → E(t) waveform
    # ==================================================
    def read_column(self, col: int,
                    t: Optional[np.ndarray] = None) -> Dict:
        """Read one column from the page buffer.  O(T) reconstruction."""
        if self.buffer_address is None:
            raise RuntimeError("no page in buffer — page_read first")
        if not (0 <= col < self.N_half):
            raise ValueError(
                f"col {col} out of range 0..{self.N_half - 1}")

        blk, pg = self.buffer_address
        row = self._row_of(blk, pg)

        t0 = time.perf_counter()
        amplitude = float(self.page_buffer[col] * self.s_x[row])
        if t is None:
            E = self.E_ac
        else:
            E = np.interp(np.asarray(t, dtype=float),
                          self.t_axis, self.E_ac)
        waveform = amplitude * E
        dt = time.perf_counter() - t0
        self._timing['column_read'].append(dt)
        return dict(
            col=col, address=(blk, pg),
            amplitude=amplitude, waveform=waveform,
            t_real_ns=dt * 1e9,
            t_nand_ns=NAND_TIMING['column_read_ns'],
        )

    # ==================================================
    #  Burst read  ·  sequential columns from buffer
    # ==================================================
    def read_burst(self, start_col: int, n_cols: int,
                   t: Optional[np.ndarray] = None) -> Dict[int, Dict]:
        end = min(start_col + n_cols, self.N_half)
        return {col: self.read_column(col, t)
                for col in range(start_col, end)}

    # ==================================================
    #  Full page waveform tensor
    # ==================================================
    def read_page_waveforms(self, t: Optional[np.ndarray] = None
                             ) -> np.ndarray:
        """Return the whole buffered page as (N_half, T) waveforms."""
        if self.buffer_address is None:
            raise RuntimeError("no page in buffer — page_read first")
        blk, pg = self.buffer_address
        row = self._row_of(blk, pg)
        amplitudes = self.page_buffer * self.s_x[row]
        if t is None:
            E = self.E_ac
        else:
            E = np.interp(np.asarray(t, dtype=float),
                          self.t_axis, self.E_ac)
        return amplitudes[:, None] * E[None, :]

    # ==================================================
    #  Page program  ·  requires erased page
    # ==================================================
    def page_program(self, blk: int, pg: int,
                     values: np.ndarray) -> Dict:
        self._check_block(blk)
        self._check_page(pg)
        if self.bad_blocks[blk]:
            raise RuntimeError(f"block {blk} is bad")
        if self.programmed[blk, pg]:
            raise RuntimeError(
                f"page ({blk},{pg}) already programmed — erase block first")

        values = np.asarray(values, dtype=float)
        if values.size != self.N_half:
            raise ValueError(
                f"values size {values.size} != page size {self.N_half}")

        t0 = time.perf_counter()
        self._write_page_cells(blk, pg, values)
        dt = time.perf_counter() - t0
        self._timing['page_program'].append(dt)
        return dict(
            address=(blk, pg),
            t_real_us=dt * 1e6,
            t_nand_us=NAND_TIMING['page_program_us'],
        )

    # ==================================================
    #  Block erase  ·  reset pages, wear++, bad-block check
    # ==================================================
    def block_erase(self, blk: int) -> Dict:
        self._check_block(blk)
        if self.bad_blocks[blk]:
            raise RuntimeError(f"block {blk} is bad")

        t0 = time.perf_counter()
        self.cells[blk, :, :]   = 1.0
        self.programmed[blk, :] = False
        self.ecc_s1[blk, :]     = 0
        self.ecc_s2[blk, :]     = 0
        self.wear[blk]         += 1

        newly_bad = False
        if self.wear[blk] > self.max_pe_cycles:
            self.bad_blocks[blk] = True
            newly_bad = True

        if (self.buffer_address is not None
                and self.buffer_address[0] == blk):
            self.buffer_address = None

        dt = time.perf_counter() - t0
        self._timing['block_erase'].append(dt)
        return dict(
            block=blk,
            wear=int(self.wear[blk]),
            bad=bool(self.bad_blocks[blk]),
            newly_bad=newly_bad,
            t_real_ms=dt * 1e3,
            t_nand_ms=NAND_TIMING['block_erase_us'] / 1000.0,
        )

    # ==================================================
    #  Diagnostics
    # ==================================================
    def inject_bit_error(self, blk: int, pg: int, col: int,
                         delta: float = 0.25) -> None:
        """Test hook: flip one cell without touching ECC."""
        self.cells[blk, pg, col] += delta

    def wear_map(self) -> np.ndarray:
        return self.wear.copy()

    def bad_block_list(self) -> List[int]:
        return [int(b) for b in np.where(self.bad_blocks)[0]]

    def stats(self) -> Dict:
        nz = self.cells[self.programmed]
        return dict(
            N           = self.N,
            N_half      = self.N_half,
            K_alu       = self.K_alu,
            n_blocks    = self.n_blocks,
            pages_per_block = self.pages_per_block,
            pages_total = self.n_blocks * self.pages_per_block,
            cells_per_page = self.N_half,
            cell_total  = self.n_blocks * self.pages_per_block * self.N_half,
            programmed_pages = int(np.sum(self.programmed)),
            bad_blocks  = self.bad_block_list(),
            max_wear    = int(self.wear.max()),
            min_wear    = int(self.wear.min()),
            mean_wear   = float(self.wear.mean()),
            cell_min    = float(nz.min()) if nz.size else 0.0,
            cell_max    = float(nz.max()) if nz.size else 0.0,
            cell_mean   = float(nz.mean()) if nz.size else 0.0,
            E_rms       = float(np.sqrt(np.mean(self.E_ac ** 2))),
        )


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("MOSB NAND SSD  ·  page buffer · block erase · wear · ECC")
    print("=" * 78)
    print(f"  ALPHA     = 1/(π − e)      = {ALPHA:.6f}")
    print(f"  A_STEP    = ALPHA/0.3628   = {A_STEP:.6f}")
    print()

    # Use preload=False so we can show the erased→programmed transition
    nand = MOSB_NAND_SSD(
        K_alu=128, pages_per_block=8,
        register_x=7.0, K_ci=20,
        density_weight=0.5, omega=1.0,
        t_samples=256, seed=2024,
        max_pe_cycles=100,
        preload=False,
    )

    # ---------------- 1 · geometry ----------------
    print("=" * 78)
    print("1  ·  NAND geometry")
    print("=" * 78)
    st = nand.stats()
    for k in ("N", "N_half", "K_alu", "n_blocks",
              "pages_per_block", "pages_total", "cells_per_page",
              "cell_total", "programmed_pages", "E_rms"):
        v = st[k]
        print(f"  {k:<18s} = "
              f"{v if not isinstance(v, float) else f'{v:+.6f}'}")
    print()

    # ---------------- 2 · factory state (erased) ----------------
    print("=" * 78)
    print("2  ·  factory state  ·  all pages erased (cells = 1.0)")
    print("=" * 78)
    print(f"  programmed flags  = "
          f"{int(np.sum(nand.programmed))}/{st['pages_total']}")
    print(f"  cell range        = "
          f"[{nand.cells.min():.4f}, {nand.cells.max():.4f}]")
    print()

    # ---------------- 3 · factory preload (sequential program) ----------------
    print("=" * 78)
    print("3  ·  factory preload  ·  program every page")
    print("=" * 78)
    total_programmed = 0
    for blk in range(nand.n_blocks):
        for pg in range(nand.pages_per_block):
            row = blk * nand.pages_per_block + pg
            nand.page_program(blk, pg, nand.G_compact[row, :])
            total_programmed += 1
    st = nand.stats()
    print(f"  programmed pages  = {st['programmed_pages']}/"
          f"{st['pages_total']}")
    print(f"  cell range        = "
          f"[{st['cell_min']:.4f}, {st['cell_max']:.4f}]  "
          f"(mean = {st['cell_mean']:.4f})")
    print()

    # ---------------- 4 · page read → buffer → burst ----------------
    print("=" * 78)
    print("4  ·  page read  →  page buffer  →  burst column reads")
    print("=" * 78)
    pr = nand.page_read(blk=2, pg=3)
    print(f"  page_read(2,3)    : ecc_ok = {pr['ecc_ok']}  "
          f"t_nand ≈ {pr['t_nand_us']:.1f} µs")
    print(f"  buffer address    : {nand.buffer_address}")
    print(f"  amplitudes[0:4]   : "
          f"{[f'{v:+.4f}' for v in pr['amplitudes'][:4]]}")

    burst = nand.read_burst(start_col=0, n_cols=4)
    print(f"  burst cols 0..3   :")
    for col, r in burst.items():
        print(f"    col {col}  amplitude = {r['amplitude']:+.6f}  "
              f"t_nand ≈ {r['t_nand_ns']:.0f} ns")
    print()

    # ---------------- 5 · page-mode sequential read ----------------
    print("=" * 78)
    print("5  ·  page-mode sequential read  (same block, 4 pages)")
    print("=" * 78)
    for pg in range(4):
        r = nand.page_read(blk=2, pg=pg)
        print(f"  page(2,{pg})  amplitudes[0] = "
              f"{r['amplitudes'][0]:+.6f}  "
              f"ecc = {r['ecc_ok']}")
    print()

    # ---------------- 6 · random page access ----------------
    print("=" * 78)
    print("6  ·  random page access  ·  cost per page is fixed")
    print("=" * 78)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    n_random = 8
    for _ in range(n_random):
        blk = int(rng.integers(nand.n_blocks))
        pg  = int(rng.integers(nand.pages_per_block))
        nand.page_read(blk, pg)
    t_rand = (time.perf_counter() - t0) / n_random * 1e6
    print(f"  n_read            = {n_random}")
    print(f"  real avg latency  = {t_rand:.2f} µs / page")
    print(f"  NAND spec         = {NAND_TIMING['page_read_us']:.1f} µs / page")
    print("  (NAND has no row-buffer reuse — sequential = random)")
    print()

    # ---------------- 7 · erase → reprogram ----------------
    print("=" * 78)
    print("7  ·  block erase  →  reprogram")
    print("=" * 78)
    try:
        nand.page_program(blk=2, pg=3,
                          values=np.zeros(nand.N_half))
    except RuntimeError as e:
        print(f"  rewrite without erase  →  blocked  ({e})")

    er = nand.block_erase(blk=2)
    print(f"  block_erase(2)    : wear = {er['wear']}  "
          f"t_nand ≈ {er['t_nand_ms']:.1f} ms")
    print(f"  programmed flags  : "
          f"{int(np.sum(nand.programmed[2]))}/"
          f"{nand.pages_per_block}")

    row = 2 * nand.pages_per_block + 3
    nand.page_program(blk=2, pg=3, values=nand.G_compact[row, :])
    pr = nand.page_read(blk=2, pg=3)
    print(f"  reprogrammed page : ecc_ok = {pr['ecc_ok']}")
    print()

    # ---------------- 8 · wear tracking ----------------
    print("=" * 78)
    print("8  ·  wear tracking  ·  P/E cycles per block")
    print("=" * 78)
    for _ in range(7):
        for blk in range(nand.n_blocks):
            nand.block_erase(blk)
            for pg in range(nand.pages_per_block):
                row = blk * nand.pages_per_block + pg
                nand.page_program(blk, pg, nand.G_compact[row, :])
    wear = nand.wear_map()
    print(f"  {'block':>5}  {'wear':>6}  {'state':>10}")
    print("  " + "-" * 26)
    for blk in range(nand.n_blocks):
        state = "BAD" if nand.bad_blocks[blk] else "ok"
        print(f"  {blk:>5}  {wear[blk]:>6d}  {state:>10}")
    print()

    # ---------------- 9 · bad block detection ----------------
    print("=" * 78)
    print("9  ·  bad-block detection  (drive block 0 past threshold)")
    print("=" * 78)
    print(f"  max_pe_cycles     = {nand.max_pe_cycles}")
    target = 0
    while not nand.bad_blocks[target] and nand.wear[target] <= nand.max_pe_cycles:
        r = nand.block_erase(target)
        if r['newly_bad']:
            print(f"  block {target} flagged BAD at wear = {r['wear']}")
            break
        for pg in range(nand.pages_per_block):
            row = target * nand.pages_per_block + pg
            nand.page_program(target, pg, nand.G_compact[row, :])
    try:
        nand.page_read(target, 0)
    except RuntimeError as e:
        print(f"  read from bad block → blocked ({e})")
    print(f"  bad blocks        = {nand.bad_block_list()}")
    print()

    # ---------------- 10 · ECC detection ----------------
    print("=" * 78)
    print("10 ·  ECC  ·  inject a bit error, observe detection")
    print("=" * 78)
    blk, pg = 1, 2
    pr_ok = nand.page_read(blk, pg)
    print(f"  before flip       : ecc_ok = {pr_ok['ecc_ok']}")
    nand.inject_bit_error(blk, pg, col=5, delta=0.25)
    pr_bad = nand.page_read(blk, pg)
    print(f"  after flip col 5  : ecc_ok = {pr_bad['ecc_ok']}  "
          f"(delta = +0.25)")
    print()

    # ---------------- 11 · latency profile ----------------
    print("=" * 78)
    print("11 ·  NAND vs DRAM  ·  per-access cost")
    print("=" * 78)
    print(f"  {'op':<24s}  {'DRAM':>16s}  {'NAND':>16s}")
    print("  " + "-" * 60)
    print(f"  {'cell read':<24s}  {'O(1) ~10 ns':>16s}  "
          f"{'page read 50 µs':>16s}")
    print(f"  {'cell write':<24s}  {'O(1) ~10 ns':>16s}  "
          f"{'page program 400 µs':>16s}")
    print(f"  {'erase':<24s}  {'not needed':>16s}  "
          f"{'block 3 ms':>16s}")
    print(f"  {'random within page':<24s}  {'O(1)':>16s}  "
          f"{'O(T) from buffer':>16s}")
    print(f"  {'random across pages':<24s}  {'O(1)':>16s}  "
          f"{'full page read':>16s}")
    print()

    # ================================================================
    #  Visualization
    # ================================================================
    fig = plt.figure(figsize=(16, 12))
    gs  = GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.30)

    # (a) cell array (top view across all pages)
    ax = fig.add_subplot(gs[0, 0])
    full = nand.cells.reshape(
        nand.n_blocks * nand.pages_per_block, nand.N_half)
    im = ax.imshow(full, origin="lower", cmap="inferno", aspect="auto")
    ax.set_xlabel("column")
    ax.set_ylabel("row (block·ppb + page)")
    ax.set_title("NAND cell array  ·  all programmed pages")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (b) program state per block/page
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(nand.programmed.astype(int), origin="lower",
                   cmap="Greys", aspect="auto", vmin=0, vmax=1)
    ax.set_xlabel("page in block")
    ax.set_ylabel("block")
    ax.set_title("programmed flags")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 ticks=[0, 1])

    # (c) wear map
    ax = fig.add_subplot(gs[0, 2])
    colors = ["#e74c3c" if nand.bad_blocks[b] else "#16a085"
              for b in range(nand.n_blocks)]
    ax.bar(np.arange(nand.n_blocks), nand.wear, color=colors,
           edgecolor="k")
    ax.axhline(nand.max_pe_cycles, color="#e67e22",
               ls="--", label=f"max PE = {nand.max_pe_cycles}")
    ax.set_xlabel("block"); ax.set_ylabel("P/E cycles")
    ax.set_title("wear  ·  red = bad block")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    # (d) AC carrier E(t)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(nand.t_axis, nand.E_ac, color="#16a085", lw=1.2,
            label="E(t) = (S_νμ+S_ντ)cos(ωt)")
    ax.plot(nand.t_axis, nand.S_mu, "--", lw=0.7, alpha=0.6,
            color="#e74c3c", label="S_νμ")
    ax.plot(nand.t_axis, nand.S_tau, ":", lw=0.7, alpha=0.6,
            color="#3498db", label="S_ντ")
    ax.axhline(0, color="gray", lw=0.4)
    ax.set_xlabel("t"); ax.set_ylabel("E(t)")
    ax.set_title("AC carrier  ·  NAND data-bus waveform")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (e) burst waveforms from page (2,3)
    ax = fig.add_subplot(gs[1, 1])
    nand.page_read(blk=2, pg=3)
    burst = nand.read_burst(0, 4)
    for col, r in burst.items():
        ax.plot(nand.t_axis, r['waveform'], lw=1.0,
                label=f"col {col}  amp={r['amplitude']:+.4f}")
    ax.axhline(0, color="gray", lw=0.4)
    ax.set_xlabel("t"); ax.set_ylabel("readout")
    ax.set_title("burst waveforms  ·  page(2,3)  cols 0–3")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)

    # (f) page buffer amplitudes
    ax = fig.add_subplot(gs[1, 2])
    ax.bar(np.arange(nand.N_half), nand.page_buffer,
           color="#8e44ad", width=0.85)
    ax.set_xlabel("column")
    ax.set_ylabel("buffered cell")
    ax.set_title("page buffer  ·  page(2,3)")
    ax.grid(alpha=0.3, axis="y")

    # (g) full-page waveform tensor
    ax = fig.add_subplot(gs[2, :2])
    arr = nand.read_page_waveforms()
    im = ax.imshow(arr, origin="lower", cmap="viridis",
                   aspect="auto")
    ax.set_xlabel("t sample"); ax.set_ylabel("column")
    ax.set_title("page(2,3) waveforms  ·  (N_half × T)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (h) latency bar
    ax = fig.add_subplot(gs[2, 2])
    names = ["col read", "page read", "page prog", "block erase"]
    vals  = [NAND_TIMING['column_read_ns'] / 1e3,       # µs
             NAND_TIMING['page_read_us'],
             NAND_TIMING['page_program_us'],
             NAND_TIMING['block_erase_us']]
    ax.bar(names, vals,
           color=["#3498db", "#16a085", "#e67e22", "#8e44ad"],
           edgecolor="k")
    ax.set_yscale("log")
    ax.set_ylabel("latency (µs)")
    ax.set_title("NAND latency profile")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(alpha=0.3, axis="y", which="both")

    plt.suptitle(
        "MOSB NAND SSD  ·  page buffer · block erase · wear · "
        "ECC  ·  E(t) = (S_νμ+S_ντ)cos(ωt)  ·  "
        f"A_STEP = {A_STEP:.4f}",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()

    # ================================================================
    print("=" * 78)
    print("Summary")
    print("=" * 78)
    print("  Signal path  (unchanged from DRAM version)")
    print("    s_x[k] = x · μ(k) · cos(A_STEP · k²/K_alu)      (ALU)")
    print("    L_i    = Σ |Δ s_x|                              (ALU.travel)")
    print("    G_ij   = w_ij · κ_ij · (1−w_d + w_d·ρ_ij)       (coupling)")
    print("    mask   = [i ≡ j ≡ 0 (mod 2)]                    (even-even)")
    print()
    print("  NAND access model")
    print("    page_read(blk, pg)      O(N_half),   t ≈ 50 µs")
    print("    read_column(col, t)     O(T),        t ≈ 10 ns from buffer")
    print("    read_burst(start, n)    O(n·T),      sequential from buffer")
    print("    page_program(blk, pg, v)O(N_half),   t ≈ 400 µs")
    print("    block_erase(blk)        O(block),    t ≈ 3 ms   wear++")
    print()
    print("  NAND invariants")
    print("    • Programmed pages must be erased before reprogram")
    print("    • Erase is per block, not per page")
    print("    • Wear counter monotone in P/E cycles → bad block")
    print("    • Möbius-weighted ECC per page detects single flips")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()