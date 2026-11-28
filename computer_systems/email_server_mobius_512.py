#!/usr/bin/env python3
"""
email_server_mobius.py  ·  bit-addressed edition
================================================

Email server over Möbius TCP.  SAT envelope carrier sequence is
derived from the **512-bit binary expansions** of e, π, α from
piepy_512.py.  Carriers split into prime / composite-square-free /
any-square-free pools using a single Möbius + prime sieve.

Wire protocol  ·  unchanged
---------------------------
    HELLO / ACK / SEND / STATUS / LIST / LIST_RSP / FETCH / FETCH_RSP

SAT envelope  ·  updated addressing
-----------------------------------
    Envelope: float64 array of length K

    Carriers:
        sf(q)        = μ(q) ≠ 0                    (square-free)
        prime(q)     = is_prime[q]
        composite_sf = sf(q) ∧ ¬prime(q)

    512-bit bit addresses:
        pos = (block_idx + nonce_offset) mod 512
        addr = (bit_e(pos) << 2) | (bit_pi(pos) << 1) | bit_alpha(pos)

        bit_e(pos)     = the pos-th bit of ⌊e_512 · 2^512⌋
        bit_pi(pos)    = the pos-th bit of ⌊π_512 · 2^512⌋
        bit_alpha(pos) = the pos-th bit of ⌊α_512 · 2^512⌋

    Pool routing:
        addr ∈ {0, 3, 6}  →  prime carriers   (fallback → any sf)
        addr ∈ {1, 4}     →  composite-sf     (fallback → any sf)
        addr ∈ {2, 5, 7}  →  any sf carrier

    Encoding per carrier:  (uint32_be + 1) / 2^32  ∈ (0, 1]
    Keystream:            SHAKE256("DATA"  + key + nonce)
    Noise-fill:           SHAKE256("NOISE" + key + nonce)
    Supertrace:           S = Σ (−1)^i · envelope[i]

Why bit addresses matter
------------------------
    The 512-bit bits of e / π / α are pseudorandom, deterministic,
    and free (no additional shared state needed).  Using them to
    route blocks to prime vs composite vs any-sf carriers means:
      · the carrier sequence is reproducible from public constants
      · prime positions appear with their natural 25% weighting
      · square-free composites carry another 25%
      · any-sf carries the remaining 50%
    which mirrors the paper's density split  6/π² ≈ 0.6079.
"""

from __future__ import annotations
import hashlib, hmac, math, os, socket, struct, threading, time, json
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------- 512-bit constants ----------
from piepy_512 import (
    e_512bit, pi_512bit, alpha_512bit,
    DEC_DIGITS, BITS as PIE_BITS,
)

# ---------- optional MOSB transport ----------
try:
    from mobius_internet import MobiusTransport
    _HAS_MOSB = True
except ImportError:
    _HAS_MOSB = False


# ============================================================
#  Constants
# ============================================================
PI        = math.pi
E         = math.e
ALPHA     = 1.0 / (PI - E)
DENSITY   = 6.0 / (PI * PI)

K_ENVELOPE        = 4096
K_TRANSPORT       = 512
BYTES_PER_CARRIER = 4
BITS_512          = 512          # ← 512-bit constants from piepy_512

MSG_HELLO     = 0x01
MSG_ACK       = 0x02
MSG_SEND      = 0x10
MSG_STATUS    = 0x11
MSG_LIST      = 0x20
MSG_LIST_RSP  = 0x21
MSG_FETCH     = 0x30
MSG_FETCH_RSP = 0x31
MSG_CLOSE     = 0x04
MSG_ERROR     = 0xFF


# ============================================================
#  Cached 512-bit integer bit-patterns from piepy_512
# ============================================================
def _bit_integers_512() -> Tuple[int, int, int]:
    """
    Return ⌊e · 2^512⌋, ⌊π · 2^512⌋, ⌊α · 2^512⌋ as exact Python ints.
    Each has ~512 bits, capturing the full 512-bit precision.
    """
    e_val  = e_512bit()
    pi_val = pi_512bit()
    al_val = alpha_512bit()
    with localcontext() as ctx:
        ctx.prec = DEC_DIGITS
        two_512 = Decimal(2) ** BITS_512
        e_int   = int(e_val  * two_512)
        pi_int  = int(pi_val * two_512)
        al_int  = int(al_val * two_512)
    return e_int, pi_int, al_int


_E_512_INT, _PI_512_INT, _ALPHA_512_INT = _bit_integers_512()


def bit_at(n: int, pos: int) -> int:
    """Return bit at position pos (0-indexed) of integer n."""
    return (n >> pos) & 1


# ============================================================
#  Möbius + prime sieve  (single O(K) linear pass)
# ============================================================
def mobius_sieve_with_primes(K: int) -> Tuple[List[int], List[bool]]:
    """
    Linear sieve returning (mu, is_prime).

    is_prime[q] = True   iff  q is prime.
    mu[q]      = 0       iff  q has a squared prime factor.
                       = (−1)^k   for q square-free with k prime factors.
    """
    mu       = [0] * (K + 1)
    is_prime = [False] * (K + 1)
    is_comp  = [False] * (K + 1)
    primes: List[int] = []
    if K >= 1:
        mu[1] = 1
    for i in range(2, K + 1):
        if not is_comp[i]:
            primes.append(i)
            mu[i] = -1
            is_prime[i] = True
        for p in primes:
            ip = i * p
            if ip > K:
                break
            is_comp[ip] = True
            if i % p == 0:
                mu[ip] = 0
                break
            else:
                mu[ip] = -mu[i]
    return mu, is_prime


def mobius_sieve(K: int) -> List[int]:
    """Backward-compatible wrapper."""
    return mobius_sieve_with_primes(K)[0]


# ============================================================
#  MOSB transport  ·  unchanged fallback
# ============================================================
if not _HAS_MOSB:
    @dataclass
    class _MOSBFrame:
        bytes_: bytes
        size:   int
        S:      float
        H:      float
        m:      float

    class MobiusTransport:
        MAGIC = b"MOSB"
        FMT   = ">4sIQQddd"
        SIZE  = struct.calcsize(FMT)

        def __init__(self, K: int = 512):
            self.K = K
            self._cid = 0

        @staticmethod
        def _supertrace(data: bytes) -> float:
            S = 0.0
            for t, b in enumerate(data):
                v = (b - 128) / 128.0
                S += v if t % 2 == 0 else -v
            return S

        @staticmethod
        def _entropy_mass(S: float, n: int) -> Tuple[float, float]:
            if S == 0 or n <= 0:
                return 0.0, 0.0
            p = min(abs(S) / n, 0.9999)
            H = -ALPHA * p * math.log(p) if p > 0 else 0.0
            return H, abs(S) * math.exp(-H)

        def frame(self, payload: bytes) -> _MOSBFrame:
            n = len(payload)
            S = self._supertrace(payload)
            H, m = self._entropy_mass(S, n)
            cid = self._cid
            self._cid += 1
            hdr = struct.pack(self.FMT, self.MAGIC, self.K, n,
                              cid, S, H, m)
            raw = hdr + payload
            return _MOSBFrame(bytes_=raw, size=len(raw), S=S, H=H, m=m)

        def deframe(self, raw: bytes) -> Tuple[bytes, _MOSBFrame]:
            if len(raw) < self.SIZE:
                raise ValueError("frame too short")
            magic, K, n, cid, S, H, m = struct.unpack(
                self.FMT, raw[:self.SIZE])
            if magic != self.MAGIC:
                raise ValueError(f"bad magic: {magic!r}")
            payload = raw[self.SIZE:self.SIZE + n]
            if abs(self._supertrace(payload) - S) > 1e-9:
                raise ValueError("supertrace mismatch")
            return payload, _MOSBFrame(bytes_=raw, size=len(raw),
                                       S=S, H=H, m=m)


# ============================================================
#  SAT envelope cipher  ·  bit-addressed edition
# ============================================================
class SATEnvelopeCipher:
    """
    Encrypts bytes into a SAT envelope of length K.

    Carrier sequence is driven by 512-bit bit-addresses from
    piepy_512 (e, π, α).  Carrier pools split by Möbius sieve
    and prime sieve.

    On each side (encrypt / decrypt), `assign_carriers(n_blocks,
    nonce)` recomputes the same sequence deterministically — no
    carrier list is transmitted on the wire.
    """

    _MASK = 2 ** 32

    # 3-bit address → ordered list of candidate pools
    # (first pool has priority; subsequent pools are fallbacks)
    _POOL_ORDER = {
        0: ("prime",       "sf"),
        1: ("composite",   "sf"),
        2: ("sf",),
        3: ("prime",       "sf"),
        4: ("composite",   "sf"),
        5: ("sf",),
        6: ("prime",       "sf"),
        7: ("sf",),
    }

    def __init__(self, K: int = K_ENVELOPE):
        self.K = K
        self.mu, self.is_prime = mobius_sieve_with_primes(K)

        self.sf_carriers        = [q for q in range(K) if self.mu[q] != 0]
        self.prime_carriers     = [q for q in range(K) if self.is_prime[q]]
        self.composite_sf_carriers = [
            q for q in self.sf_carriers if not self.is_prime[q]
        ]

        if not self.sf_carriers:
            raise ValueError(f"K = {K} yields no square-free carriers")
        if not self.prime_carriers:
            raise ValueError(f"K = {K} yields no prime carriers")

        self.capacity = len(self.sf_carriers) * BYTES_PER_CARRIER
        self._pool_cache = self._build_pools()

    # ---- pooled carrier lists  ·  deterministic order ----
    def _build_pools(self) -> Dict[str, List[int]]:
        return {
            "prime":       list(self.prime_carriers),
            "prime_rev":   list(reversed(self.prime_carriers)),
            "composite":   list(self.composite_sf_carriers),
            "composite_rev": list(reversed(self.composite_sf_carriers)),
            "sf":          list(self.sf_carriers),
            "sf_rev":      list(reversed(self.sf_carriers)),
        }

    def _pool_list(self, name: str, reverse: bool = False) -> List[int]:
        return self._pool_cache[f"{name}_rev" if reverse else name]

    # ---- 512-bit bit-address ----
    @staticmethod
    def _nonce_offset(nonce: bytes) -> int:
        return int.from_bytes(nonce[:4], "big") % BITS_512

    def bit_address(self, block_idx: int, nonce: bytes) -> int:
        """
        Return the 3-bit address for this block:
            (bit_e(pos) << 2) | (bit_pi(pos) << 1) | bit_alpha(pos)
        where pos = (block_idx + nonce_offset(nonce)) mod 512.
        """
        pos = (block_idx + self._nonce_offset(nonce)) % BITS_512
        b_e  = bit_at(_E_512_INT,     pos)
        b_pi = bit_at(_PI_512_INT,    pos)
        b_al = bit_at(_ALPHA_512_INT, pos)
        return (b_e << 2) | (b_pi << 1) | b_al

    # ---- carrier assignment ----
    def assign_carriers(self, n_blocks: int, nonce: bytes) -> List[int]:
        """
        Deterministically assign n_blocks distinct carriers.
        Uses the 512-bit bit-address to choose the pool at each
        block, with cyclic walk to avoid collisions.
        """
        if n_blocks > len(self.sf_carriers):
            raise ValueError(
                f"envelope too small: {n_blocks} blocks > "
                f"{len(self.sf_carriers)} carriers")
        used = set()
        out: List[int] = []
        for i in range(n_blocks):
            addr = self.bit_address(i, nonce)
            placed = False
            for pool_name in self._POOL_ORDER[addr]:
                rev    = (addr % 2 == 1)     # odd addresses → reversed pool
                pool   = self._pool_list(pool_name, reverse=rev)
                if not pool:
                    continue
                start = (i + addr) % len(pool)
                for k in range(len(pool)):
                    q = pool[(start + k) % len(pool)]
                    if q not in used:
                        used.add(q)
                        out.append(q)
                        placed = True
                        break
                if placed:
                    break
            if not placed:
                raise ValueError(
                    f"no carrier available at block {i} "
                    f"(addr={addr}, pools tried: "
                    f"{self._POOL_ORDER[addr]})")
        return out

    # ---- 4-byte ↔ float encoding ----
    def _encode_4bytes(self, b: bytes) -> float:
        v = int.from_bytes(b, "big")
        return (v + 1) / self._MASK

    def _decode_4bytes(self, f: float) -> bytes:
        v = int(round(float(f) * self._MASK)) - 1
        v = max(0, min(self._MASK - 1, v))
        return v.to_bytes(4, "big")

    # ---- keystream / noise ----
    @staticmethod
    def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
        return hashlib.shake_256(b"DATA" + key + nonce).digest(length)

    @staticmethod
    def _noise(key: bytes, nonce: bytes, length: int) -> bytes:
        return hashlib.shake_256(b"NOISE" + key + nonce).digest(length)

    # ---- encrypt ----
    def encrypt(self, data: bytes, key: bytes, nonce: bytes) -> np.ndarray:
        n = len(data)
        if n > self.capacity:
            raise ValueError(
                f"data too large: {n} bytes > capacity {self.capacity}")

        ks     = self._keystream(key, nonce, n)
        masked = bytes(a ^ b for a, b in zip(data, ks))

        n_blocks      = (n + BYTES_PER_CARRIER - 1) // BYTES_PER_CARRIER
        carriers      = self.assign_carriers(n_blocks, nonce)
        env           = np.zeros(self.K, dtype=np.float64)

        # write masked blocks into chosen carriers
        for c, q in enumerate(carriers):
            block = masked[c * BYTES_PER_CARRIER:
                           (c + 1) * BYTES_PER_CARRIER]
            if len(block) < BYTES_PER_CARRIER:
                block = block + b"\x00" * (BYTES_PER_CARRIER - len(block))
            env[q] = self._encode_4bytes(block)

        # noise-fill unused carriers  (deterministic from key+nonce)
        used_set      = set(carriers)
        unused        = [q for q in self.sf_carriers if q not in used_set]
        if unused:
            noise = self._noise(key, nonce, len(unused) * BYTES_PER_CARRIER)
            for k, q in enumerate(unused):
                block = noise[k * BYTES_PER_CARRIER:
                              (k + 1) * BYTES_PER_CARRIER]
                env[q] = self._encode_4bytes(block)

        return env

    # ---- decrypt ----
    def decrypt(self, env: np.ndarray, key: bytes, nonce: bytes,
                data_len: int) -> bytes:
        if data_len > self.capacity:
            raise ValueError(
                f"data_len {data_len} > capacity {self.capacity}")

        n_blocks = (data_len + BYTES_PER_CARRIER - 1) // BYTES_PER_CARRIER
        carriers = self.assign_carriers(n_blocks, nonce)

        masked = bytearray()
        for c, q in enumerate(carriers):
            block = self._decode_4bytes(env[q])
            masked.extend(block)

        masked = bytes(masked[:data_len])
        ks     = self._keystream(key, nonce, data_len)
        return bytes(a ^ b for a, b in zip(masked, ks))

    # ---- supertrace ----
    def supertrace(self, env: np.ndarray) -> float:
        S = 0.0
        for i, v in enumerate(env):
            S += v if i % 2 == 0 else -v
        return S

    # ---- diagnostics ----
    def summary(self) -> Dict:
        return dict(
            K=self.K,
            sf_carriers=len(self.sf_carriers),
            prime_carriers=len(self.prime_carriers),
            composite_sf_carriers=len(self.composite_sf_carriers),
            capacity_bytes=self.capacity,
            density=len(self.sf_carriers) / self.K,
            target_density=DENSITY,
            bits=512,
            e_first_bits=format(_E_512_INT & 0xFF, '08b'),
            pi_first_bits=format(_PI_512_INT & 0xFF, '08b'),
            alpha_first_bits=format(_ALPHA_512_INT & 0xFF, '08b'),
        )


# ============================================================
#  EmailMessage / Mailbox  ·  unchanged
# ============================================================
@dataclass
class EmailMessage:
    msg_id:     str
    sender:     str
    recipients: List[str]
    subject:    str
    body:       str
    timestamp:  float = field(default_factory=time.time)

    def serialize(self) -> bytes:
        return json.dumps(
            dict(id=self.msg_id, sender=self.sender,
                 recipients=self.recipients, subject=self.subject,
                 body=self.body, ts=self.timestamp),
            separators=(",", ":"),
        ).encode("utf-8")

    @classmethod
    def deserialize(cls, data: bytes) -> "EmailMessage":
        obj = json.loads(data.decode("utf-8"))
        return cls(
            msg_id=obj["id"], sender=obj["sender"],
            recipients=obj["recipients"], subject=obj["subject"],
            body=obj["body"], timestamp=obj["ts"],
        )


@dataclass
class Mailbox:
    owner:    str
    messages: List[EmailMessage] = field(default_factory=list)

    def deliver(self, msg: EmailMessage) -> None:
        self.messages.append(msg)

    def metadata(self) -> List[Dict]:
        return [dict(msg_id=m.msg_id, sender=m.sender,
                     recipients=m.recipients, subject=m.subject,
                     timestamp=m.timestamp)
                for m in self.messages]

    def fetch(self, msg_id: str) -> Optional[EmailMessage]:
        for m in self.messages:
            if m.msg_id == msg_id:
                return m
        return None


# ============================================================
#  Session key derivation  ·  unchanged
# ============================================================
def derive_session_key(client_id: bytes, client_nonce: bytes,
                       server_fp: bytes, server_nonce: bytes) -> bytes:
    return hashlib.sha256(
        b"SESSION|" + client_id + b"|"
        + client_nonce + b"|" + server_fp + b"|" + server_nonce
    ).digest()


# ============================================================
#  Connection handler  ·  unchanged EXCEPT for cipher reference
# ============================================================
class EmailConnection:
    def __init__(self, sock, server, verbose: bool = False):
        self.sock = sock
        self.server = server
        self.cipher = server.cipher          # ← SATEnvelopeCipher (bit-addressed)
        self.transport = server.transport_class(K=K_TRANSPORT)
        self.session_key: Optional[bytes] = None
        self.client_id: Optional[str] = None
        self.verbose = verbose
        self._nonces: set = set()

    def _log(self, *args):
        if self.verbose:
            print("  " + " ".join(str(a) for a in args))

    def _xor(self, key, nonce, data):
        stream = hashlib.shake_256(key + nonce).digest(len(data))
        return bytes(a ^ b for a, b in zip(data, stream))

    def _send_msg(self, msg_type, payload, session=True):
        if session and self.session_key:
            nonce = os.urandom(12)
            ct  = self._xor(self.session_key, nonce, payload)
            mac = hmac.new(self.session_key, nonce + ct,
                           hashlib.sha256).digest()
            inner = (bytes([msg_type]) + nonce
                     + struct.pack(">H", len(mac)) + mac + ct)
        else:
            inner = bytes([msg_type]) + payload
        frame = self.transport.frame(inner)
        self.sock.sendall(
            struct.pack(">Q", len(frame.bytes_)) + frame.bytes_)

    def _recv_msg(self):
        n = struct.unpack(">Q", self._recv_exact(8))[0]
        raw = self._recv_exact(n)
        inner, _ = self.transport.deframe(raw)
        msg_type = inner[0]
        if self.session_key and msg_type not in (MSG_HELLO, MSG_ACK):
            nonce = inner[1:13]
            mac_len = struct.unpack(">H", inner[13:15])[0]
            mac = inner[15:15 + mac_len]
            ct = inner[15 + mac_len:]
            expected = hmac.new(self.session_key, nonce + ct,
                                hashlib.sha256).digest()
            if not hmac.compare_digest(mac, expected):
                raise RuntimeError("MAC verification failed")
            nh = nonce.hex()
            if nh in self._nonces:
                raise RuntimeError(f"replay nonce {nh[:8]}")
            self._nonces.add(nh)
            payload = self._xor(self.session_key, nonce, ct)
            return msg_type, payload
        return msg_type, inner[1:]

    def _recv_exact(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("socket closed")
            buf += chunk
        return buf

    def handle_hello(self):
        msg_type, payload = self._recv_msg()
        if msg_type != MSG_HELLO:
            raise RuntimeError(f"expected HELLO, got {msg_type:#x}")
        off = 0
        id_len = struct.unpack(">H", payload[off:off+2])[0]; off += 2
        client_id = payload[off:off+id_len].decode("utf-8"); off += id_len
        nonce_len = struct.unpack(">H", payload[off:off+2])[0]; off += 2
        client_nonce = payload[off:off+nonce_len]
        self.client_id = client_id
        server_nonce = os.urandom(16)
        server_fp = hashlib.sha256(
            self.server.server_id.encode() + server_nonce).digest()
        self.session_key = derive_session_key(
            client_id.encode(), client_nonce, server_fp, server_nonce)
        check = hashlib.sha256(self.session_key).digest()
        self._send_msg(MSG_ACK, server_fp + server_nonce + check,
                       session=False)
        self._log(f"HELLO  client={client_id}  "
                  f"key={self.session_key.hex()[:16]}…")

    def handle_send(self, payload):
        off = 0
        env_size = struct.unpack(">I", payload[off:off+4])[0]; off += 4
        env_bytes = payload[off:off+env_size]; off += env_size
        nonce = payload[off:off+12]; off += 12
        msg_len = struct.unpack(">I", payload[off:off+4])[0]; off += 4
        S_expected = struct.unpack(">d", payload[off:off+8])[0]; off += 8

        env = np.frombuffer(env_bytes, dtype=np.float64)
        if env.size != self.cipher.K:
            raise ValueError(f"envelope size {env.size} != {self.cipher.K}")

        if abs(self.cipher.supertrace(env) - S_expected) > 1e-9:
            raise ValueError("envelope supertrace mismatch")

        msg_bytes = self.cipher.decrypt(env, self.session_key,
                                        nonce, msg_len)
        msg = EmailMessage.deserialize(msg_bytes)

        delivered = []
        for r in msg.recipients:
            self.server.get_or_create_mailbox(r).deliver(msg)
            delivered.append(r)

        self._log(f"SEND  from={msg.sender}  to={delivered}  "
                  f"subj={msg.subject!r}")
        ok_msg = (f"OK delivered to {len(delivered)} mailbox(es) "
                  f"(id={msg.msg_id})")
        return struct.pack(">BH", 1, len(ok_msg)) + ok_msg.encode("utf-8")

    def handle_list(self, payload):
        user_len = struct.unpack(">H", payload[:2])[0]
        user = payload[2:2+user_len].decode("utf-8")
        mb = self.server.mailboxes.get(user)
        md = mb.metadata() if mb else []
        out = struct.pack(">I", len(md))
        for m in md:
            mid = m["msg_id"].encode(); snd = m["sender"].encode()
            subj = m["subject"].encode()
            out += struct.pack(">H", len(mid)) + mid
            out += struct.pack(">H", len(snd)) + snd
            out += struct.pack(">H", len(subj)) + subj
            out += struct.pack(">d", m["timestamp"])
        self._log(f"LIST   user={user}  count={len(md)}")
        return out

    def handle_fetch(self, payload):
        id_len = struct.unpack(">H", payload[:2])[0]
        msg_id = payload[2:2+id_len].decode("utf-8")
        found = None
        for mb in self.server.mailboxes.values():
            m = mb.fetch(msg_id)
            if m:
                found = m
                break
        if not found:
            return struct.pack(">I", 0)
        msg_bytes = found.serialize()
        nonce = os.urandom(12)
        env = self.cipher.encrypt(msg_bytes, self.session_key, nonce)
        env_bytes = env.tobytes()
        S = self.cipher.supertrace(env)
        out = struct.pack(">I", len(env_bytes)) + env_bytes
        out += nonce
        out += struct.pack(">I", len(msg_bytes))
        out += struct.pack(">d", S)
        self._log(f"FETCH  id={msg_id}  from={found.sender}")
        return out

    def run(self):
        try:
            self.handle_hello()
            while True:
                try:
                    msg_type, payload = self._recv_msg()
                except ConnectionError:
                    break
                if msg_type == MSG_SEND:
                    self._send_msg(MSG_STATUS, self.handle_send(payload))
                elif msg_type == MSG_LIST:
                    self._send_msg(MSG_LIST_RSP, self.handle_list(payload))
                elif msg_type == MSG_FETCH:
                    self._send_msg(MSG_FETCH_RSP, self.handle_fetch(payload))
                elif msg_type == MSG_CLOSE:
                    break
                else:
                    err = f"unknown message type {msg_type:#x}".encode()
                    self._send_msg(MSG_ERROR,
                                   struct.pack(">H", len(err)) + err)
        except Exception as e:
            self._log(f"error: {e}")
            try:
                err = str(e).encode()
                self._send_msg(MSG_ERROR,
                               struct.pack(">H", len(err)) + err)
            except Exception:
                pass
        finally:
            try:
                self.sock.close()
            except Exception:
                pass


# ============================================================
#  Server  ·  unchanged structure
# ============================================================
class MobiusEmailServer:
    def __init__(self, host="127.0.0.1", port=0,
                 server_id="mobius-mail-01", verbose=True):
        self.host = host
        self.port = port
        self.server_id = server_id
        self.verbose = verbose
        self.cipher = SATEnvelopeCipher(K=K_ENVELOPE)   # ← bit-addressed
        self.transport_class = MobiusTransport
        self.mailboxes: Dict[str, Mailbox] = {}
        self._sock: Optional[socket.socket] = None
        self._running = False

    def get_or_create_mailbox(self, user):
        if user not in self.mailboxes:
            self.mailboxes[user] = Mailbox(owner=user)
        return self.mailboxes[user]

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(8)
        self.port = self._sock.getsockname()[1]
        self._running = True
        threading.Thread(target=self._accept_loop, daemon=True).start()
        if self.verbose:
            s = self.cipher.summary()
            print(f"--- Email server  {self.host}:{self.port} ---")
            print(f"    server_id          = {self.server_id}")
            print(f"    K_envelope         = {s['K']}")
            print(f"    sf carriers        = {s['sf_carriers']}  "
                  f"(density {s['density']:.4f}, target {s['target_density']:.4f})")
            print(f"    prime carriers     = {s['prime_carriers']}")
            print(f"    composite-sf       = {s['composite_sf_carriers']}")
            print(f"    capacity           = {s['capacity_bytes']} bytes / email")
            print(f"    512-bit e (LSB 8)  = {s['e_first_bits']}")
            print(f"    512-bit π (LSB 8)  = {s['pi_first_bits']}")
            print(f"    512-bit α (LSB 8)  = {s['alpha_first_bits']}")
        return self.port

    def _accept_loop(self):
        while self._running:
            try:
                sock, addr = self._sock.accept()
            except OSError:
                break
            if self.verbose:
                print(f"--- accept {addr} ---")
            threading.Thread(target=self._handle, args=(sock, addr),
                             daemon=True).start()

    def _handle(self, sock, addr):
        EmailConnection(sock, self, verbose=self.verbose).run()

    def stop(self):
        self._running = False
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass


# ============================================================
#  Client  ·  unchanged structure
# ============================================================
class MobiusEmailClient:
    def __init__(self, host, port, client_id, verbose=True):
        self.host = host
        self.port = port
        self.client_id = client_id
        self.verbose = verbose
        self.sock: Optional[socket.socket] = None
        self.cipher = SATEnvelopeCipher(K=K_ENVELOPE)   # ← bit-addressed
        self.transport = MobiusTransport(K=K_TRANSPORT)
        self.session_key: Optional[bytes] = None
        self._nonces: set = set()

    def _log(self, *args):
        if self.verbose:
            print("  " + " ".join(str(a) for a in args))

    def _xor(self, key, nonce, data):
        stream = hashlib.shake_256(key + nonce).digest(len(data))
        return bytes(a ^ b for a, b in zip(data, stream))

    def _send_msg(self, msg_type, payload, session=True):
        if session and self.session_key:
            nonce = os.urandom(12)
            ct  = self._xor(self.session_key, nonce, payload)
            mac = hmac.new(self.session_key, nonce + ct,
                           hashlib.sha256).digest()
            inner = (bytes([msg_type]) + nonce
                     + struct.pack(">H", len(mac)) + mac + ct)
        else:
            inner = bytes([msg_type]) + payload
        frame = self.transport.frame(inner)
        self.sock.sendall(
            struct.pack(">Q", len(frame.bytes_)) + frame.bytes_)

    def _recv_msg(self):
        n = struct.unpack(">Q", self._recv_exact(8))[0]
        raw = self._recv_exact(n)
        inner, _ = self.transport.deframe(raw)
        msg_type = inner[0]
        if self.session_key and msg_type not in (MSG_HELLO, MSG_ACK):
            nonce = inner[1:13]
            mac_len = struct.unpack(">H", inner[13:15])[0]
            mac = inner[15:15 + mac_len]
            ct = inner[15 + mac_len:]
            expected = hmac.new(self.session_key, nonce + ct,
                                hashlib.sha256).digest()
            if not hmac.compare_digest(mac, expected):
                raise RuntimeError("MAC verification failed")
            payload = self._xor(self.session_key, nonce, ct)
            return msg_type, payload
        return msg_type, inner[1:]

    def _recv_exact(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("socket closed")
            buf += chunk
        return buf

    def connect(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.connect((self.host, self.port))
        cid = self.client_id.encode()
        client_nonce = os.urandom(16)
        payload = (struct.pack(">H", len(cid)) + cid
                   + struct.pack(">H", len(client_nonce)) + client_nonce)
        self._send_msg(MSG_HELLO, payload, session=False)
        msg_type, response = self._recv_msg()
        if msg_type != MSG_ACK:
            raise RuntimeError(f"expected ACK, got {msg_type:#x}")
        server_fp, server_nonce, check = (response[:32],
                                          response[32:48],
                                          response[48:80])
        self.session_key = derive_session_key(
            cid, client_nonce, server_fp, server_nonce)
        expected = hashlib.sha256(self.session_key).digest()
        if not hmac.compare_digest(check, expected):
            raise RuntimeError("session key check mismatch")
        self._log(f"connected  key={self.session_key.hex()[:16]}…")

    def send_email(self, sender, recipients, subject, body):
        msg = EmailMessage(
            msg_id=hashlib.sha256(
                (sender + "|".join(recipients) + subject
                 + str(time.time())).encode()).hexdigest()[:16],
            sender=sender, recipients=recipients,
            subject=subject, body=body,
        )
        msg_bytes = msg.serialize()
        if len(msg_bytes) > self.cipher.capacity:
            raise ValueError(f"email too large: {len(msg_bytes)} > "
                             f"{self.cipher.capacity}")
        nonce = os.urandom(12)
        env = self.cipher.encrypt(msg_bytes, self.session_key, nonce)
        S = self.cipher.supertrace(env)
        payload = (struct.pack(">I", len(env.tobytes()))
                   + env.tobytes() + nonce
                   + struct.pack(">I", len(msg_bytes))
                   + struct.pack(">d", S))
        self._send_msg(MSG_SEND, payload)
        msg_type, response = self._recv_msg()
        if msg_type != MSG_STATUS:
            raise RuntimeError(f"expected STATUS, got {msg_type:#x}")
        ok = response[0]
        msg_len = struct.unpack(">H", response[1:3])[0]
        text = response[3:3+msg_len].decode()
        self._log(f"SEND {'OK' if ok else 'FAIL'}: {text}")
        return text

    def list_mailbox(self, user):
        ub = user.encode()
        self._send_msg(MSG_LIST, struct.pack(">H", len(ub)) + ub)
        msg_type, response = self._recv_msg()
        if msg_type != MSG_LIST_RSP:
            raise RuntimeError(f"expected LIST_RSP, got {msg_type:#x}")
        count = struct.unpack(">I", response[:4])[0]
        off = 4
        results = []
        for _ in range(count):
            l = struct.unpack(">H", response[off:off+2])[0]; off += 2
            mid = response[off:off+l].decode(); off += l
            l = struct.unpack(">H", response[off:off+2])[0]; off += 2
            snd = response[off:off+l].decode(); off += l
            l = struct.unpack(">H", response[off:off+2])[0]; off += 2
            subj = response[off:off+l].decode(); off += l
            ts = struct.unpack(">d", response[off:off+8])[0]; off += 8
            results.append(dict(msg_id=mid, sender=snd,
                                subject=subj, ts=ts))
        return results

    def fetch_email(self, msg_id):
        mb = msg_id.encode()
        self._send_msg(MSG_FETCH, struct.pack(">H", len(mb)) + mb)
        msg_type, response = self._recv_msg()
        if msg_type != MSG_FETCH_RSP:
            raise RuntimeError(f"expected FETCH_RSP, got {msg_type:#x}")
        env_size = struct.unpack(">I", response[:4])[0]
        if env_size == 0:
            return None
        off = 4
        env_bytes = response[off:off+env_size]; off += env_size
        nonce     = response[off:off+12]; off += 12
        msg_len   = struct.unpack(">I", response[off:off+4])[0]; off += 4
        S_expected = struct.unpack(">d", response[off:off+8])[0]; off += 8
        env = np.frombuffer(env_bytes, dtype=np.float64)
        if abs(self.cipher.supertrace(env) - S_expected) > 1e-9:
            raise RuntimeError("fetched envelope supertrace mismatch")
        msg_bytes = self.cipher.decrypt(env, self.session_key,
                                        nonce, msg_len)
        return EmailMessage.deserialize(msg_bytes)

    def close(self):
        try:
            self._send_msg(MSG_CLOSE, b"")
        except Exception:
            pass
        try:
            self.sock.close()
        except Exception:
            pass


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("Möbius email  ·  bit-address SAT envelope  ·  prime carriers")
    print("=" * 78)
    print(f"  α              = 1/(π − e)   = {ALPHA:.6f}")
    print(f"  6/π²                          = {DENSITY:.6f}")
    print(f"  K_envelope                    = {K_ENVELOPE}")
    print(f"  bytes/carrier                 = {BYTES_PER_CARRIER}")
    print(f"  address bits                  = 512-bit e,π,α (piepy_512)")
    print()

    server = MobiusEmailServer(port=0, verbose=True)
    port = server.start()
    print()

    alice = MobiusEmailClient("127.0.0.1", port,
                              "alice@mobius.local", verbose=True)
    alice.connect()
    print()

    print("--- alice sends ---")
    result = alice.send_email(
        sender="alice@mobius.local",
        recipients=["bob@mobius.local", "carol@mobius.local"],
        subject="Meeting tomorrow",
        body="Hi Bob and Carol,\n\nCan we meet tomorrow at 10am?\n\n- Alice",
    )
    print(f"  result: {result}")
    print()

    print("--- bob checks inbox ---")
    bob = MobiusEmailClient("127.0.0.1", port,
                            "bob@mobius.local", verbose=True)
    bob.connect()
    inbox = bob.list_mailbox("bob@mobius.local")
    print(f"  bob inbox: {len(inbox)} message(s)")
    for m in inbox:
        print(f"    - {m['subject']!r}  from {m['sender']}")
    if inbox:
        msg = bob.fetch_email(inbox[0]["msg_id"])
        if msg:
            print(f"  fetched: {msg.subject!r} from {msg.sender}")
            print(f"  body: {msg.body[:60]!r}…")
    print()

    # ---- carrier distribution diagnostics ----
    print("--- carrier distribution (bit-address driven) ---")
    key = b"k" * 32
    nonce = b"n" * 12
    for msg_len in (100, 500, 2000, 9900):
        data = bytes(msg_len)
        env = alice.cipher.encrypt(data, key, nonce)
        n_blocks = (msg_len + 3) // 4
        carriers = alice.cipher.assign_carriers(n_blocks, nonce)
        n_prime = sum(1 for q in carriers
                      if alice.cipher.is_prime[q])
        n_comp  = sum(1 for q in carriers
                      if not alice.cipher.is_prime[q])
        print(f"  msg_len = {msg_len:>5d}  blocks = {n_blocks:>5d}  "
              f"prime = {n_prime:>4d}  composite = {n_comp:>4d}  "
              f"ratio = {n_prime/max(1,n_blocks):.3f}")
    print()

    alice.close()
    bob.close()
    time.sleep(0.1)
    server.stop()

    print("--- complexity ---")
    print(f"  mobius+prime sieve     O(K)                once per server")
    print(f"  bit-address            O(1)                per block")
    print(f"  carrier walk           O(1) amortized")
    print(f"  encrypt                O(capacity)")
    print(f"  decrypt                O(data_len)")
    print(f"  bit constants (piepy)  O(K)                cached at import")
    print()
    print(f"  capacity / email       ≈ {alice.cipher.capacity} bytes")
    print(f"  envelope wire size     = {K_ENVELOPE * 8} bytes")
    print()
    print("Done.")


if __name__ == "__main__":
    demo()