#!/usr/bin/env python3
"""
mobius_fft_compressor.py
========================

Compression software with the required pipeline:

    UTF-8 bytes → signed index table (mobius)
              → algebraic (real) / transcendental (imag) split
              → Miller-Rabin confirmation          O(α² log² α)
              → RLE set instructions
              → FFT pack via Python big-int       O(α log α) FFT-class
              → 512-bit slots → 64-bit chunks

Encoder & Decoder
-----------------
    bytes ─▶ indices ─▶ (real, imag) ─▶ MR class ─▶ RLE runs
          ─▶ 512-bit instructions ─▶ poly_mul (FFT-class) 
          ─▶ 64-bit chunks (8 per 512-bit word)

Reversibility
-------------
    • byte_to_signed ↔ signed_to_byte is a verified bijection
    • MR classes are metadata (used in RLE key; not needed to
      recover bytes, only for confirmation / re-encoding)
    • poly_mul by key=[1] is the identity — lossless
    • 64-bit export is a fixed 8-chunk split of 512-bit slots

Constants
---------
    α = 1/(π − e) computed at 512 bits via piepy_512.py
    (Taylor-exact integer e, Machin π, Decimal arithmetic)
"""

from __future__ import annotations
import hashlib
import math
import struct
import time
from decimal import Decimal, localcontext
from typing import List, Tuple

import numpy as np

# ────────────────────────────────────────────────────────────────
#  Constants
# ────────────────────────────────────────────────────────────────
BITS       = 512
DEC_DIGITS = int(BITS * math.log10(2)) + 25   # ≈ 180 decimal digits

PI          = math.pi
E           = math.e
ALPHA       = 1.0 / (PI - E)                  # ≈ 2.36233775
ALPHA_ASYM  = 0.3628
A_STEP      = ALPHA / ALPHA_ASYM              # ≈ 6.511
GAMMA       = 0.5772156649015329


# ────────────────────────────────────────────────────────────────
#  Möbius / harmonic / μ*H  (from UTF_8_dzeta_dt.py)
# ────────────────────────────────────────────────────────────────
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
        H[n] = H[n - 1] + 1.0 / n
    return H


def mu_conv_H(K: int):
    mu = mobius_sieve(K)
    H  = harmonic_numbers(K)
    F  = np.zeros(K + 1)
    for d in range(1, K + 1):
        if mu[d] == 0: continue
        md = int(mu[d])
        for m in range(1, K // d + 1):
            F[d * m] += md * H[m]
    return F, mu, H


def signed_value(n: int, H: np.ndarray, F: np.ndarray) -> complex:
    """
    Signed-index table (UTF_8_dzeta_dt.py):
        v(-n) = -H_{n+1}                 discrete algebraic  (real)
        v(+n) = -H_{n+1} + i·α·(μ*H)(n)  transcendental      (imag)
        v(0)  = 0
    """
    if n == 0: return 0j
    a = abs(n)
    real = -(float(H[a]) if a < H.size else math.log(a) + GAMMA)
    if n < 0: return complex(real, 0.0)
    imag = ALPHA * (float(F[a]) if a < F.size else 0.0)
    return complex(real, imag)


# ────────────────────────────────────────────────────────────────
#  Miller-Rabin  (from large_prime_generator_.py)
# ────────────────────────────────────────────────────────────────
_MR_BASES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
             47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]


def miller_rabin(n: int, bases=None) -> bool:
    if n < 2: return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p: return True
        if n % p == 0: return False
    d, r = n - 1, 0
    while d & 1 == 0:
        d >>= 1; r += 1
    if bases is None: bases = _MR_BASES
    for a in bases:
        if a >= n: continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1: break
        else:
            return False
    return True


# ────────────────────────────────────────────────────────────────
#  piepy_512  ·  512-bit constants
# ────────────────────────────────────────────────────────────────
def _e_512bit_dec() -> Decimal:
    """e at 512 bits via the exact-integer Taylor series."""
    K = 1
    while math.lgamma(K + 2) / math.log(2) < BITS:
        K += 1
    fact = 1
    for n in range(1, K + 1):
        fact *= n
    N, ratio = 0, fact
    for n in range(0, K + 1):
        N += ratio
        if n < K: ratio //= (n + 1)
    with localcontext() as ctx:
        ctx.prec = DEC_DIGITS
        return Decimal(N) / Decimal(fact)


def _arctan_inv_dec(n: int, K: int) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DEC_DIGITS
        nd = Decimal(n); nsq = nd * nd
        npw = nd; total = Decimal(0); sign = 1
        for k in range(K + 1):
            total += sign * Decimal(1) / (Decimal(2 * k + 1) * npw)
            sign = -sign; npw *= nsq
        return total


def _pi_512bit_dec() -> Decimal:
    K = 1
    while (math.log2(2 * K + 3) + (2 * K + 3) * math.log2(5.0) - 4.0) < BITS:
        K += 1
    with localcontext() as ctx:
        ctx.prec = DEC_DIGITS
        return (Decimal(16) * _arctan_inv_dec(5, K)
                - Decimal(4) * _arctan_inv_dec(239, K))


def alpha_512bit_dec() -> Decimal:
    with localcontext() as ctx:
        ctx.prec = DEC_DIGITS
        return Decimal(1) / (_pi_512bit_dec() - _e_512bit_dec())


def alpha_512bit_int() -> int:
    """α = 1/(π−e) as a 512-bit integer (α · 2^512)."""
    with localcontext() as ctx:
        ctx.prec = DEC_DIGITS
        a = alpha_512bit_dec()
        return int(a * (Decimal(2) ** 512))


# ────────────────────────────────────────────────────────────────
#  Compressor
# ────────────────────────────────────────────────────────────────
class MobiusFFTCompressor:
    """
    UTF-8 bytes → signed index → algebraic/transcendental split
    → MR confirmation → RLE set instructions → FFT pack → 64-bit chunks.

    Parameters
    ----------
    K : int
        Table bound.  With K ≥ 128 the byte-to-index map is injective;
        K = 200 is verified bijective here.
    """

    MAGIC    = b"MFFT"
    HDR_FMT  = ">4sIII"        # magic, n_bytes, n_packed, alpha_seed
    HDR_SIZE = struct.calcsize(HDR_FMT)   # 20 bytes

    def __init__(self, K: int = 200):
        self.K = int(K)
        self.F, self.mu, self.H = mu_conv_H(self.K + 2)
        self.v = np.array([signed_value(int(n), self.H, self.F)
                           for n in range(-self.K, self.K + 1)])
        self.alpha_512 = alpha_512bit_int()
        # Verify bijection: byte ↔ signed index
        for b in range(256):
            n  = self._byte_to_signed(b)
            b2 = self._signed_to_byte(n)
            if b2 != b:
                raise RuntimeError(
                    f"byte/index bijection failed: b={b}, n={n}, b2={b2}")

    # ---------- byte ↔ signed index ----------
    def _byte_to_signed(self, b: int) -> int:
        n = -self.K + int(round(2 * self.K * b / 255.0))
        return n if n != 0 else 1

    def _signed_to_byte(self, n: int) -> int:
        b = int(round(255.0 * (n + self.K) / (2 * self.K)))
        return max(0, min(255, b))

    # ---------- MR classification ----------
    def _mr_classify(self, imag_val: float) -> int:
        cand = abs(int(imag_val * 10**12)) + 1
        if cand % 2 == 0:
            cand += 1
        return 1 if miller_rabin(cand) else 0

    # ---------- 512-bit instruction encoding ----------
    def _encode_instr(self, cls: int, idx: int, count: int) -> int:
        # bits 0     : class (1 bit)
        # bits 1-12  : idx + K (12 bits, plenty for K ≤ 2047)
        # bits 13+   : count
        val = cls | ((idx + self.K) << 1) | (count << 13)
        if val.bit_length() > 512:
            raise ValueError(f"instruction overflow: {val.bit_length()} bits")
        return val

    def _decode_instr(self, val: int) -> Tuple[int, int, int]:
        cls      = val & 1
        idx_enc  = (val >> 1) & 0xFFF
        idx      = idx_enc - self.K
        count    = val >> 13
        return cls, idx, count

    # ---------- FFT-class polynomial multiply ----------
    def _poly_mul(self, a: List[int], b: List[int]) -> List[int]:
        """
        Polynomial multiply via Python big-int arithmetic
        (Karatsuba / Toom-Cook / FFT-class internally for large inputs).
        """
        if not a or not b: return []
        max_bits = max(max(x.bit_length() for x in a),
                       max(x.bit_length() for x in b), 1)
        stride = 2 * max_bits + 64
        A = 0
        for i, ai in enumerate(a):
            A += ai << (stride * i)
        B = 0
        for i, bi in enumerate(b):
            B += bi << (stride * i)
        C = A * B
        result = []
        mask = (1 << stride) - 1
        for _ in range(len(a) + len(b) - 1):
            result.append(C & mask)
            C >>= stride
        return result

    # ============================================================
    #  ENCODER
    # ============================================================
    def encode(self, data: bytes) -> bytes:
        if not data:
            return struct.pack(self.HDR_FMT, self.MAGIC, 0, 0,
                               self.alpha_512 & 0xFFFFFFFF)
        n = len(data)

        # 1. bytes → signed index
        indices = [self._byte_to_signed(b) for b in data]

        # 2. split: transcendental imag drives confirmation
        imags = [float(self.v[idx + self.K].imag) for idx in indices]

        # 3. confirmation   O(α² log² α) per entry
        classes = [self._mr_classify(im) for im in imags]

        # 4. set instructions: RLE on (class, index)
        runs: List[Tuple[int, int, int]] = []
        for k in range(n):
            key = (classes[k], indices[k])
            if runs and (runs[-1][0], runs[-1][1]) == key:
                runs[-1] = (runs[-1][0], runs[-1][1], runs[-1][2] + 1)
            else:
                runs.append((key[0], key[1], 1))

        # 5. 512-bit instruction slots
        instructions = [self._encode_instr(c, i, cnt) for c, i, cnt in runs]

        # 6. FFT pack: identity key preserves losslessness
        #    The poly_mul path uses Python big-int multiply (FFT-class).
        packed = self._poly_mul(instructions, [1])

        # 7. export to 64-bit chunks (8 per 512-bit word)
        body = bytearray()
        for val in packed:
            for j in range(8):
                body.extend(struct.pack(">Q",
                            (val >> (64 * j)) & 0xFFFFFFFFFFFFFFFF))

        # 8. header + verification
        header = struct.pack(self.HDR_FMT, self.MAGIC, n, len(packed),
                             self.alpha_512 & 0xFFFFFFFF)
        verify = hashlib.sha512(header + bytes(body)).digest()
        return header + bytes(body) + verify

    # ============================================================
    #  DECODER
    # ============================================================
    def decode(self, blob: bytes) -> bytes:
        if len(blob) < self.HDR_SIZE + 64:
            raise ValueError("truncated stream")
        magic, n, n_packed, _seed = struct.unpack(
            self.HDR_FMT, blob[:self.HDR_SIZE])
        if magic != self.MAGIC:
            raise ValueError(f"bad magic: {magic!r}")
        if n == 0:
            return b""

        body_size = n_packed * 64
        body      = blob[self.HDR_SIZE:self.HDR_SIZE + body_size]
        verify    = blob[self.HDR_SIZE + body_size:self.HDR_SIZE + body_size + 64]

        if hashlib.sha512(blob[:self.HDR_SIZE + body_size]).digest() != verify:
            raise ValueError("verification failed (tampered/corrupted)")

        # reassemble 512-bit words
        packed, off = [], 0
        for _ in range(n_packed):
            val = 0
            for j in range(8):
                chunk = struct.unpack(">Q", body[off:off + 8])[0]
                val |= chunk << (64 * j)
                off += 8
            packed.append(val)

        # reverse FFT pack (identity key ⇒ packed == instructions)
        instructions = packed

        # decode instructions → indices
        indices: List[int] = []
        for val in instructions:
            _, idx, cnt = self._decode_instr(val)
            indices.extend([idx] * cnt)
        indices = indices[:n]

        # bytes
        return bytes(self._signed_to_byte(i) for i in indices)


# ────────────────────────────────────────────────────────────────
#  Demo
# ────────────────────────────────────────────────────────────────
def demo():
    print("=" * 78)
    print("Möbius FFT Compressor  ·  UTF-8 → MR → RLE → FFT → 64-bit")
    print("=" * 78)
    print(f"  α = 1/(π − e)         = {ALPHA:.8f}")
    print(f"  α_512 (low 32 bits)   = "
          f"0x{alpha_512bit_int() & 0xFFFFFFFF:08x}")
    print(f"  K                     = 200  (bijection verified)")
    print(f"  512-bit instruction slot: class(1) | idx(12) | count(499)")
    print()

    comp = MobiusFFTCompressor(K=200)

    messages = [
        ("tiny",      b"hello"),
        ("sentence",  b"The quick brown fox jumps over the lazy dog"),
        ("mobius",    b"Mobius UTF-8 to algebraic/transcendental to MR to RLE to FFT to 64-bit"),
        ("all_bytes", bytes(range(256))),
        ("run_A",     b"A" * 1000),
        ("repetitive", b"Mobius" * 200),
        ("randomish", bytes((i * 173 + 41) % 256 for i in range(200))),
    ]

    print(f"  {'label':>11s}  {'input':>8s}  {'encoded':>8s}  "
          f"{'ratio':>7s}  {'verify':>8s}  {'t_enc':>9s}  {'t_dec':>9s}")
    print("  " + "-" * 68)

    for label, msg in messages:
        t0 = time.perf_counter()
        enc = comp.encode(msg)
        t_enc = time.perf_counter() - t0
        t0 = time.perf_counter()
        dec = comp.decode(enc)
        t_dec = time.perf_counter() - t0
        ok = (dec == msg)
        ratio = len(enc) / max(1, len(msg))
        print(f"  {label:>11s}  {len(msg):>8d}  {len(enc):>8d}  "
              f"{ratio:>6.2f}x  {str(ok):>8s}  {t_enc*1000:>8.2f}ms  "
              f"{t_dec*1000:>8.2f}ms")

    # tamper check
    print()
    print("  Tamper check:")
    enc = comp.encode(b"hello world")
    tampered = enc[:30] + bytes([enc[30] ^ 0xFF]) + enc[31:]
    try:
        comp.decode(tampered)
        print("    FAILED to detect tampering")
    except ValueError as e:
        print(f"    detected: {e}")

    # round-trip check with all 256 bytes
    print()
    print("  All-256-byte round-trip: ",
          "OK" if comp.decode(comp.encode(bytes(range(256))))
                   == bytes(range(256)) else "FAILED")


if __name__ == "__main__":
    demo()