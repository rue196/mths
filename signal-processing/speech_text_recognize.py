#!/usr/bin/env python3
"""
microphone_speech_attention.py
==============================

Microphone-based audio player with self-dual speech recognition
at the 1/2 threshold.

Two thresholds drive the pipeline:

    syllable threshold   A_7(q) · A_8(q)  >  1/2   →  syllable accepted
    word threshold       Σ_syllables A(q)  >  1/2   →  word completed

    Head §7 (mobius_basel.tex §7 · self-duality)
        keys  = exp(α_i) where α_i is audio spectral centroid mapped
                into [α_min, α_max]
        values = |Q(x_i)|   (two-point matrix diagonal)
        score = balance(i) · alignment(i, q=1/2)
        output A_7 = Σ softmax(score) · |Q(x_i)|

    Head §8 (mobius_basel.tex §8 · modular EC)
        peak frequencies → "primes" p
        peak amplitudes  → Frobenius traces a_p (Hasse-bounded)
        A_8 = A_ζ · A_Φ     (matches L(E, s) = ζ(s) · Φ_E(s))

Audio input:
    MicrophoneStream        — sounddevice if available, else synthetic
    SyllableSegmenter       — energy VAD + zero-crossing syllable split
    ThresholdWordRecognizer — accumulate accepted syllables until
                              Σ A(1/2) crosses 1/2

Audio output pipeline (per syllable chunk, optional):
    MOSB pack/unpack     — MobiusPacker round-trip
    finite-step sampler  — MobiusAudioSampler.sample / .reconstruct
    spectral ζ           — zeta2 over Möbius coefficients
    wire electrons       — AnalogWire driven by the chunk

Usage
-----
    python microphone_speech_attention.py --duration 5 --plot
    python microphone_speech_attention.py --synthetic --plot
    python microphone_speech_attention.py --no-audio-pipeline --plot
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---- re-use audio_player.py primitives ----
from audio_player import (
    MobiusAudioPlayer,
    MobiusPacker,
    MobiusAudioSampler,
    SamplingConfig,
    snr,
    A_STEP,
    ALPHA_SYM,
    ALPHA_USER,
    DENSITY,
)

# ---- re-use attention module ----
from attention_modular_zeta import (
    SelfDualECAttention,
    head7_attention,
    head8_attention,
    two_point_diagonal,
    ALPHA_MIN,
    ALPHA_MAX,
    PI,
    E,
    _softmax,
)


# ============================================================
#  Microphone capture
# ============================================================
class MicrophoneStream:
    """
    Non-blocking microphone capture.

    Backend priority: sounddevice → pyaudio → fallback (no mic).
    The fallback path is exercised by `synthetic_speech_stream`.

    read()  returns one float32 block (block_size samples)
            or None on timeout.
    """

    def __init__(self, fs: int = 16_000,
                 block_size: int = 512,
                 channels: int = 1):
        self.fs = int(fs)
        self.block_size = int(block_size)
        self.channels = int(channels)
        self._q: queue.Queue = queue.Queue()
        self._stream = None
        self._backend = "none"
        self._running = False

    def start(self) -> bool:
        # try sounddevice
        try:
            import sounddevice as sd
            self._stream = sd.InputStream(
                samplerate=self.fs,
                channels=self.channels,
                blocksize=self.block_size,
                dtype="float32",
                callback=self._sd_callback,
            )
            self._stream.start()
            self._backend = "sounddevice"
            self._running = True
            return True
        except Exception:
            self._stream = None

        # try pyaudio
        try:
            import pyaudio
            pa = pyaudio.PyAudio()
            self._pa = pa
            self._stream = pa.open(
                format=pyaudio.paFloat32,
                channels=self.channels,
                rate=self.fs,
                frames_per_buffer=self.block_size,
                input=True,
                stream_callback=self._pa_callback,
            )
            self._stream.start_stream()
            self._backend = "pyaudio"
            self._running = True
            return True
        except Exception:
            self._stream = None

        self._backend = "none"
        self._running = False
        return False

    # ---- callbacks ----
    def _sd_callback(self, indata, frames, t, status):
        block = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
        self._q.put(block.astype(np.float32).copy())

    def _pa_callback(self, in_data, frame_count, t_info, status):
        block = np.frombuffer(in_data, dtype=np.float32)
        if self.channels > 1:
            block = block.reshape(-1, self.channels).mean(axis=1)
        self._q.put(block.copy())
        return (None, pyaudio.paContinue) if "pyaudio" in sys.modules else (None, 0)

    # ---- read / stop ----
    def read(self, timeout: float = 0.5) -> Optional[np.ndarray]:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self):
        self._running = False
        try:
            if self._backend == "sounddevice" and self._stream is not None:
                self._stream.stop(); self._stream.close()
            elif self._backend == "pyaudio" and self._stream is not None:
                self._stream.stop_stream(); self._stream.close()
                if hasattr(self, "_pa"):
                    self._pa.terminate()
        except Exception:
            pass

    @property
    def backend(self) -> str:
        return self._backend


# ============================================================
#  Synthetic speech fallback
# ============================================================
def synthetic_speech_stream(duration_s: float = 5.0,
                            fs: int = 16_000,
                            block_size: int = 512):
    """
    Yields speech-like blocks (vowel formants + consonant bursts)
    matching the MicrophoneStream interface.
    """
    n = int(duration_s * fs)
    t = np.arange(n) / fs

    # f0 with vibrato
    f0 = 120.0 + 15.0 * np.sin(2 * np.pi * 3.0 * t)

    # vowel formants at F1 ≈ 700 Hz, F2 ≈ 1200 Hz
    sig = (0.5 * np.sin(2 * np.pi * f0 * t)
           + 0.3 * np.sin(2 * np.pi * f0 * 2 * t)
           + 0.25 * np.sin(2 * np.pi * 700.0 * t)
           + 0.15 * np.sin(2 * np.pi * 1200.0 * t))

    # syllabic envelope (4 syllables per second)
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t) ** 2

    # consonant bursts at word onsets
    for onset in np.arange(0.2, duration_s, 0.6):
        env *= 1.0 + 0.6 * np.exp(-((t - onset) / 0.015) ** 2)

    # mild noise
    sig = sig * env + 0.03 * np.random.default_rng(2024).standard_normal(n)
    sig = sig / (np.max(np.abs(sig)) + 1e-9) * 0.85
    sig = sig.astype(np.float32)

    for start in range(0, n, block_size):
        yield sig[start:start + block_size].copy()
        time.sleep(block_size / fs)     # real-time pacing


# ============================================================
#  Syllable segmentation
# ============================================================
class SyllableSegmenter:
    """
    Energy + zero-crossing-rate VAD that splits audio into syllables.

    A syllable = contiguous voiced region, ending when RMS energy
    drops below `energy_threshold` for `silence_frames` consecutive
    frames.  Short syllables (< min_duration_s) are discarded as
    noise bursts.
    """

    def __init__(self,
                 fs: int = 16_000,
                 frame_ms: float = 25.0,
                 hop_ms: float = 10.0,
                 energy_threshold: float = 0.03,
                 silence_frames: int = 10,
                 min_duration_s: float = 0.05):
        self.fs = int(fs)
        self.frame_len = int(fs * frame_ms / 1000)
        self.hop_len = int(fs * hop_ms / 1000)
        self.energy_threshold = float(energy_threshold)
        self.silence_frames = int(silence_frames)
        self.min_dur = float(min_duration_s)
        self.carryover = np.zeros(0, dtype=np.float32)

    def _frame_energies(self, audio: np.ndarray) -> np.ndarray:
        n_frames = max(1, (len(audio) - self.frame_len) // self.hop_len + 1)
        out = np.zeros(n_frames, dtype=np.float32)
        for i in range(n_frames):
            frame = audio[i * self.hop_len: i * self.hop_len + self.frame_len]
            out[i] = float(np.sqrt(np.mean(frame * frame)))
        return out

    def segment(self, audio: np.ndarray
                ) -> Tuple[List[np.ndarray], np.ndarray]:
        """
        Split incoming audio into syllables.

        Returns (syllables, carryover).  Carryover is the trailing
        incomplete audio that should be prepended to the next block.
        """
        combined = np.concatenate([self.carryover, audio])
        energies = self._frame_energies(combined)

        syllables: List[np.ndarray] = []
        state = "silence"
        start_frame = 0
        silence_count = 0

        for i, e in enumerate(energies):
            if state == "silence":
                if e > self.energy_threshold:
                    state = "voiced"
                    start_frame = i
                    silence_count = 0
            else:
                if e < self.energy_threshold:
                    silence_count += 1
                    if silence_count >= self.silence_frames:
                        s = start_frame * self.hop_len
                        e_ = i * self.hop_len
                        dur = (e_ - s) / self.fs
                        if dur >= self.min_dur:
                            syllables.append(combined[s:e_].copy())
                        state = "silence"
                        silence_count = 0
                else:
                    silence_count = 0

        # carry trailing voiced region (or last frame_len of silence)
        if state == "voiced":
            s = start_frame * self.hop_len
            tail = combined[s:]
            if len(tail) >= 4 * self.frame_len:
                self.carryover = np.zeros(0, dtype=np.float32)
                # leave it as a pending syllable in the next block
            else:
                self.carryover = tail.astype(np.float32)
        else:
            n = min(self.frame_len, len(combined))
            self.carryover = combined[-n:].astype(np.float32)

        return syllables, self.carryover


# ============================================================
#  Feature extraction  ·  syllable → attention inputs
# ============================================================
def syllable_features(syllable: np.ndarray,
                      fs: int = 16_000,
                      max_peaks: int = 32) -> Optional[Dict]:
    """
    Extract spectral features for the two attention heads.

    Returns
    -------
    centroid_hz   : float        spectral centroid (→ α_i for head §7)
    bandwidth_hz  : float        spectral bandwidth (→ α_i spread)
    peaks_hz      : np.ndarray   peak frequencies (→ "primes" for head §8)
    peaks_amp     : np.ndarray   peak amplitudes (→ a_p for head §8)
    rms           : float        RMS energy
    zcr           : float        zero-crossing rate
    """
    n = len(syllable)
    if n < 64:
        return None

    window = np.hanning(n).astype(np.float32)
    spec = np.abs(np.fft.rfft(syllable * window))
    freqs = np.fft.rfftfreq(n, 1.0 / fs)

    total = float(spec.sum()) + 1e-12
    p = spec / total

    centroid = float(np.sum(freqs * p))
    bandwidth = float(np.sqrt(np.sum((freqs - centroid) ** 2 * p)))

    # ---- peak detection ----
    peaks_hz, peaks_amp = [], []
    thresh = spec.max() * 0.05
    for i in range(1, len(spec) - 1):
        if spec[i] > spec[i - 1] and spec[i] > spec[i + 1] and spec[i] > thresh:
            peaks_hz.append(float(freqs[i]))
            peaks_amp.append(float(spec[i]))
    # sort by amplitude, keep strongest
    order = np.argsort(peaks_amp)[::-1][:max_peaks]
    peaks_hz = np.array([peaks_hz[k] for k in order], dtype=np.float32)
    peaks_amp = np.array([peaks_amp[k] for k in order], dtype=np.float32)

    rms = float(np.sqrt(np.mean(syllable ** 2)))
    zcr = float(np.mean(np.abs(np.diff(np.sign(syllable)))) / 2.0)

    return dict(
        centroid_hz=centroid,
        bandwidth_hz=bandwidth,
        peaks_hz=peaks_hz,
        peaks_amp=peaks_amp,
        rms=rms,
        zcr=zcr,
        n_samples=n,
    )


# ============================================================
#  Head §7  ·  self-duality on syllable features
# ============================================================
def head7_syllable(features: Dict,
                   q: float = 0.5,
                   K: int = 16) -> Dict:
    """
    Run head §7 over syllable features.

    Map spectral centroid (Hz) into α_i position:
        α_i = α_min + (α_max − α_min) · c_norm · (0.7 + 0.3 · |i|/K)
    where c_norm = clip(centroid / 4000, 0, 1).

    Lower centroid (vowels) → α near α_min → closer to self-dual point.
    Higher centroid (consonants) → α near α_max → more transcendental.
    """
    centroid = features["centroid_hz"]
    c_norm = float(np.clip(centroid / 4000.0, 0.0, 1.0))

    positions = np.arange(-K, K + 1, dtype=float)
    ratio = np.abs(positions) / max(K, 1)
    alphas = (ALPHA_MIN
              + (ALPHA_MAX - ALPHA_MIN) * c_norm * (0.7 + 0.3 * ratio))
    alphas = np.maximum(alphas, 1e-6)

    xs = np.exp(alphas)
    Q = np.array([two_point_diagonal(float(x))[0] for x in xs])
    P = np.array([two_point_diagonal(float(x))[1] for x in xs])

    mag_sum = np.abs(Q) + np.abs(P) + 1e-12
    balance = 1.0 - np.abs(np.abs(Q) - np.abs(P)) / mag_sum
    alignment = np.exp(-np.abs(q - (2.0 / PI) * alphas))
    score = balance * alignment
    weights = _softmax(score)
    values = np.abs(Q)
    output = float(np.sum(weights * values))

    return dict(A7=output, balance=float(balance.mean()),
                alignment=float(alignment.mean()),
                alphas=alphas, weights=weights)


# ============================================================
#  Head §8  ·  EC factorization on syllable peaks
# ============================================================
def head8_syllable(features: Dict,
                   q: float = 0.5,
                   max_primes: int = 32) -> Dict:
    """
    Run head §8 over the syllable's peak structure.

    Peak frequencies   → "primes"  p   (log-normalized to [2, ~500])
    Peak amplitudes    → a_p           (signed deviation, Hasse-clipped)

    A_8 = A_ζ · A_Φ   matching L(E, s) = ζ(s) · Φ_E(s).
    """
    peaks_hz = features["peaks_hz"][:max_primes]
    peaks_amp = features["peaks_amp"][:max_primes]

    if len(peaks_hz) == 0:
        return dict(A8=0.0, A_zeta=0.0, A_phi=0.0,
                    n_peaks=0, a_p=np.zeros(0))

    # peak frequencies → "primes"  (log-scale + shift to keep p ≥ 2)
    p_arr = np.log2(peaks_hz + 2.0) + 2.0
    hasse = 2.0 * np.sqrt(p_arr)

    # peak amplitudes → a_p  (signed deviation from mean, Hasse-clipped)
    a_p = peaks_amp - peaks_amp.mean()
    scale = float(np.max(np.abs(a_p) / hasse))
    if scale > 1.0:
        a_p = a_p / scale

    s = complex(q, 0.0)
    zeta_key = np.abs(p_arr ** (-s))
    w_zeta = _softmax(zeta_key)
    out_zeta = float(np.sum(w_zeta * zeta_key))

    phi_key = np.abs(a_p) * zeta_key / hasse
    phi_val = a_p * zeta_key
    w_phi = _softmax(phi_key)
    out_phi = float(np.sum(w_phi * phi_val))

    return dict(A8=out_zeta * out_phi,
                A_zeta=out_zeta, A_phi=out_phi,
                n_peaks=len(peaks_hz), a_p=a_p)


# ============================================================
#  Threshold word recognizer
# ============================================================
class ThresholdWordRecognizer:
    """
    Accumulate syllables into words via 1/2 threshold crossings.

    A syllable is "accepted" when its A(1/2) ≥ syllable_threshold.
    A word completes when the sum of A over the current syllable
    chain crosses word_threshold, and the next syllable drops below
    syllable_threshold (silence-like) OR the chain exceeds max_syl.
    """

    def __init__(self,
                 syllable_threshold: float = 0.5,
                 word_threshold: float = 0.5,
                 max_syllables_per_word: int = 8):
        self.syl_thr = float(syllable_threshold)
        self.word_thr = float(word_threshold)
        self.max_syl = int(max_syllables_per_word)
        self.current: List[Dict] = []
        self.words: List[Dict] = []

    def feed(self, syllable: np.ndarray,
             features: Dict,
             A7: float, A8: float) -> Optional[Dict]:
        """
        Feed one syllable. Returns a completed word dict or None.
        """
        A = A7 * A8
        entry = dict(
            syllable=syllable,
            features=features,
            A7=A7, A8=A8, A=A,
            accepted=(A >= self.syl_thr),
        )

        # dropped syllable acts as a word boundary
        if not entry["accepted"]:
            word = self._flush()
            return word

        self.current.append(entry)
        total = sum(e["A"] for e in self.current)

        # completed word if accumulated crosses word threshold
        if total >= self.word_thr and len(self.current) >= 1:
            # only finalize if the LAST syllable is "settling"
            if A < self.syl_thr * 1.5 or len(self.current) >= self.max_syl:
                return self._flush()

        return None

    def _flush(self) -> Optional[Dict]:
        if not self.current:
            return None
        total = sum(e["A"] for e in self.current)
        word = dict(
            syllables=list(self.current),
            total_A=total,
            n_syllables=len(self.current),
            strong=total >= self.word_thr,
        )
        self.current = []
        if word["strong"]:
            self.words.append(word)
            return word
        return None


# ============================================================
#  Main speech recognizer
# ============================================================
class MicrophoneSpeechAttention:
    """
    Microphone → syllable chunker → two-head attention @ q=1/2
                                       → threshold word recognizer
                                       → per-syllable MOSB pack
                                       → per-chunk audio pipeline
    """

    def __init__(self,
                 fs: int = 16_000,
                 K_attn: int = 16,
                 n_primes: int = 32,
                 energy_threshold: float = 0.03,
                 syllable_threshold: float = 0.5,
                 word_threshold: float = 0.5,
                 run_audio_pipeline: bool = True,
                 verbose: bool = True):
        self.fs = int(fs)
        self.K_attn = int(K_attn)
        self.n_primes = int(n_primes)

        # attention / segmentation / recognition
        self.attn = SelfDualECAttention(K=K_attn, n_primes=n_primes)
        self.segmenter = SyllableSegmenter(
            fs=fs, energy_threshold=energy_threshold)
        self.recognizer = ThresholdWordRecognizer(
            syllable_threshold=syllable_threshold,
            word_threshold=word_threshold)

        # audio pipeline (MOSB, sampler, spectrum, wire)
        self.run_audio_pipeline = bool(run_audio_pipeline)
        if self.run_audio_pipeline:
            self.packer = MobiusPacker(K=512)
            self.sampler = MobiusAudioSampler(
                SamplingConfig(fs=fs, bps=16, K=512,
                               use_mobius=True, use_throughput=True))

        # logs
        self.syllable_log: List[Dict] = []
        self.word_log: List[Dict] = []
        self.chunk_log: List[Dict] = []
        self.verbose = verbose

    # --------------------------------------------------------
    def process_block(self, block: np.ndarray) -> List[Dict]:
        """One microphone block → list of newly completed words."""
        syllables, _ = self.segmenter.segment(block)
        completed: List[Dict] = []

        for syl in syllables:
            feats = syllable_features(syl, fs=self.fs,
                                      max_peaks=self.n_primes)
            if feats is None:
                continue

            h7 = head7_syllable(feats, q=0.5, K=self.K_attn)
            h8 = head8_syllable(feats, q=0.5,
                                max_primes=self.n_primes)

            A7, A8 = h7["A7"], h8["A8"]
            A = A7 * A8

            # MOSB round-trip on the raw syllable bytes
            mosb_meta = None
            if self.run_audio_pipeline:
                pcm = (np.clip(syl, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
                packed, S, H, m = self.packer.pack(pcm)
                raw, S2, H2, m2, cid = self.packer.unpack(packed)
                assert raw == pcm, "MOSB round-trip failed"
                mosb_meta = dict(S=S2, H=H2, m=m2, cid=cid)

            # syllable accepted?
            accepted = A >= self.recognizer.syl_thr

            self.syllable_log.append(dict(
                n_samples=len(syl),
                centroid_hz=feats["centroid_hz"],
                bandwidth_hz=feats["bandwidth_hz"],
                rms=feats["rms"],
                zcr=feats["zcr"],
                n_peaks=h8["n_peaks"],
                A7=A7, A8=A8, A=A,
                accepted=accepted,
                mosb=mosb_meta,
            ))

            if self.verbose:
                mark = "✓" if accepted else "·"
                print(f"  syll {len(self.syllable_log):>3d}  {mark}  "
                      f"A7={A7:+.3f}  A8={A8:+.3f}  A={A:+.3f}  "
                      f"f0={feats['centroid_hz']:>6.0f}Hz  "
                      f"peaks={h8['n_peaks']:>2d}")

            word = self.recognizer.feed(syl, feats, A7, A8)
            if word is not None:
                self.word_log.append(word)
                completed.append(word)
                if self.verbose:
                    print(f"  ► WORD #{len(self.word_log):>3d}  "
                          f"syllables={word['n_syllables']:>2d}  "
                          f"total_A={word['total_A']:.4f}")

        return completed

    # --------------------------------------------------------
    def finalize(self) -> Optional[Dict]:
        """Flush any pending word."""
        word = self.recognizer._flush()
        if word is not None:
            self.word_log.append(word)
        return word

    # --------------------------------------------------------
    def summary(self) -> Dict:
        sA = np.array([s["A"] for s in self.syllable_log]) \
            if self.syllable_log else np.zeros(0)
        return dict(
            n_syllables=len(self.syllable_log),
            n_accepted=int(np.sum(sA >= self.recognizer.syl_thr))
            if sA.size else 0,
            n_words=len(self.word_log),
            syllable_A_mean=float(sA.mean()) if sA.size else 0.0,
            syllable_A_max=float(sA.max()) if sA.size else 0.0,
            syllable_A_std=float(sA.std()) if sA.size else 0.0,
            words=self.word_log,
        )


# ============================================================
#  MobiusMicrophonePlayer  ·  audio_player.py with mic input
# ============================================================
class MobiusMicrophonePlayer(MobiusAudioPlayer):
    """
    Audio player whose input source is the microphone, not a file.

    Overrides load_from_path with capture_microphone.  All audio
    pipeline methods (_process_chunk, _wire_transmit,
    _spectral_analysis) are inherited unchanged.
    """

    def __init__(self,
                 fs: int = 16_000,
                 K_stream: int = 512,
                 chunk_size: int = 1024,
                 bps: int = 16,
                 wire_length: float = 1.0,
                 N_electrons: int = 8,
                 K_attn: int = 16,
                 n_primes: int = 32,
                 energy_threshold: float = 0.03,
                 run_audio_pipeline: bool = True,
                 verbose: bool = True):
        super().__init__(
            K_stream=K_stream,
            chunk_size=chunk_size,
            fs=fs,
            bps=bps,
            wire_length=wire_length,
            N_electrons=N_electrons,
            verbose=verbose,
        )
        self.mic_fs = int(fs)
        self.speech = MicrophoneSpeechAttention(
            fs=fs, K_attn=K_attn, n_primes=n_primes,
            energy_threshold=energy_threshold,
            run_audio_pipeline=run_audio_pipeline,
            verbose=verbose)
        self.mic = MicrophoneStream(fs=fs, block_size=512)

    # --------------------------------------------------------
    def capture_microphone(self,
                           duration_s: float = 5.0,
                           use_synthetic: bool = False
                           ) -> int:
        """
        Capture from the microphone for `duration_s` seconds.

        For each block:
            · feed to speech recognizer (syllable → word)
            · buffer into chunk_size, run audio player pipeline

        Returns number of chunks processed.
        """
        realtime = self.mic.start() and not use_synthetic
        if realtime:
            print(f"  microphone backend: {self.mic.backend}  "
                  f"fs={self.mic_fs}")
            print(f"  capturing for {duration_s:.1f} s — speak now...")
        else:
            print(f"  microphone unavailable; using synthetic speech  "
                  f"fs={self.mic_fs}")

        chunk_buffer: List[np.ndarray] = []
        chunk_samples = 0
        n_chunks = 0
        t_start = time.time()

        # ---- block source ----
        if realtime:
            block_iter = None
            deadline = t_start + duration_s
        else:
            block_iter = synthetic_speech_stream(
                duration_s=duration_s, fs=self.mic_fs, block_size=512)
            deadline = t_start + duration_s

        while time.time() - deadline < 0:
            # read a block
            if realtime:
                block = self.mic.read(timeout=0.2)
                if block is None:
                    continue
            else:
                try:
                    block = next(block_iter)
                except StopIteration:
                    break

            # speech recognition per block
            self.speech.process_block(block)

            # chunk buffer → audio player pipeline
            chunk_buffer.append(block)
            chunk_samples += len(block)
            bytes_needed = self.chunk_size  # samples, not bytes
            if chunk_samples >= bytes_needed:
                audio = np.concatenate(chunk_buffer)[:bytes_needed]
                chunk_buffer = [np.concatenate(chunk_buffer)[bytes_needed:]]
                chunk_samples = len(chunk_buffer[0]) if chunk_buffer else 0

                if len(audio) == bytes_needed:
                    S, H, m = 0.0, 0.0, 0.0
                    cid = n_chunks
                    self._process_chunk(audio, S, H, m, cid, n_chunks)
                    n_chunks += 1
                    if self.verbose:
                        print(f"  chunk {n_chunks:>3d}  "
                              f"rms={np.sqrt(np.mean(audio**2)):.3f}  "
                              f"recon_snr={self.snr_list[-1]:>5.1f}dB")

        # finalize any pending word
        self.speech.finalize()

        if realtime:
            self.mic.stop()

        if self.verbose:
            print()
            print(f"  blocks captured:  {n_chunks} chunks  "
                  f"({chunk_samples + n_chunks * self.chunk_size} samples)")

        return n_chunks

    # --------------------------------------------------------
    def speech_summary(self) -> Dict:
        return self.speech.summary()


# ============================================================
#  Demo
# ============================================================
def run_microphone_demo(duration_s: float = 5.0,
                        fs: int = 16_000,
                        K_attn: int = 16,
                        n_primes: int = 32,
                        syllable_threshold: float = 0.5,
                        word_threshold: float = 0.5,
                        run_audio_pipeline: bool = True,
                        use_synthetic: bool = False) -> MobiusMicrophonePlayer:
    print("=" * 78)
    print("Microphone speech recognition  ·  q = 1/2 self-dual threshold")
    print("=" * 78)
    print(f"  α_min             = {ALPHA_MIN:.6f}")
    print(f"  α_max             = {ALPHA_MAX:.6f}   (1/(π−e))")
    print(f"  self-dual α*      = π/4 = {PI/4:.6f}")
    print(f"  K_attn            = {K_attn}")
    print(f"  n_primes          = {n_primes}")
    print(f"  syllable_thr      = {syllable_threshold}")
    print(f"  word_thr          = {word_threshold}")
    print(f"  audio_pipeline    = {run_audio_pipeline}")
    print(f"  duration          = {duration_s:.1f} s")
    print()

    player = MobiusMicrophonePlayer(
        fs=fs, K_stream=512, chunk_size=1024, bps=16,
        wire_length=1.0, N_electrons=8,
        K_attn=K_attn, n_primes=n_primes,
        energy_threshold=0.03,
        run_audio_pipeline=run_audio_pipeline,
        verbose=True,
    )
    player.capture_microphone(duration_s, use_synthetic=use_synthetic)

    print()
    print("=" * 78)
    print("Speech recognition summary")
    print("=" * 78)
    s = player.speech_summary()
    print(f"  syllables detected       = {s['n_syllables']}")
    print(f"  syllables accepted (A≥½) = {s['n_accepted']}")
    print(f"  words recognized         = {s['n_words']}")
    print(f"  mean syllable A(1/2)     = {s['syllable_A_mean']:.4f}")
    print(f"  max  syllable A(1/2)     = {s['syllable_A_max']:.4f}")
    print(f"  std  syllable A(1/2)     = {s['syllable_A_std']:.4f}")
    print()

    if s["words"]:
        print("--- recognized words ---")
        for i, w in enumerate(s["words"]):
            print(f"  word #{i+1:>3d}  "
                  f"syllables={w['n_syllables']:>2d}  "
                  f"total_A={w['total_A']:.4f}")

    return player


# ============================================================
#  Visualization
# ============================================================
def visualize_recognition(player: MobiusMicrophonePlayer):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    sp = player.speech
    if not sp.syllable_log:
        print("  (no syllables — nothing to plot)")
        return

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.32)

    A7s = np.array([s["A7"] for s in sp.syllable_log])
    A8s = np.array([s["A8"] for s in sp.syllable_log])
    As = np.array([s["A"] for s in sp.syllable_log])
    cents = np.array([s["centroid_hz"] for s in sp.syllable_log])
    bws = np.array([s["bandwidth_hz"] for s in sp.syllable_log])
    n_peaks = np.array([s["n_peaks"] for s in sp.syllable_log])

    # (a) syllable A across time
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(As, "o-", color="#8e44ad", lw=1.2, ms=6)
    ax.axhline(0.5, color="k", ls=":", lw=1.0, label="threshold 1/2")
    ax.set_xlabel("syllable index"); ax.set_ylabel("A(1/2)")
    ax.set_title(f"Syllable activation  ·  n={len(As)}")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (b) A_7 vs A_8 feature space
    ax = fig.add_subplot(gs[0, 1])
    colors = np.where(As >= 0.5, "#16a085", "#e74c3c")
    ax.scatter(A7s, A8s, c=colors, s=50, edgecolors="k")
    ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)
    ax.set_xlabel("A_7(1/2)  self-duality")
    ax.set_ylabel("A_8(1/2)  EC factorization")
    ax.set_title("Syllable feature space  ·  green = word-like")
    ax.grid(alpha=0.3)

    # (c) Word totals
    ax = fig.add_subplot(gs[0, 2])
    if sp.word_log:
        word_totals = [w["total_A"] for w in sp.word_log]
        ax.bar(range(len(word_totals)), word_totals,
               color="#3498db", edgecolor="k")
        ax.axhline(0.5, color="k", ls=":", label="word threshold 1/2")
        ax.set_xlabel("word index"); ax.set_ylabel("total A")
        ax.set_title(f"Recognized words  ·  n={len(word_totals)}")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    else:
        ax.text(0.5, 0.5, "no words recognized",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")

    # (d) spectral centroid vs bandwidth, colored by A
    ax = fig.add_subplot(gs[1, 0])
    sc = ax.scatter(cents, bws, c=As, cmap="viridis",
                    s=50, edgecolors="k")
    ax.set_xlabel("spectral centroid (Hz)")
    ax.set_ylabel("bandwidth (Hz)")
    ax.set_title("Syllable spectral features")
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="A(1/2)")
    ax.grid(alpha=0.3)

    # (e) A_7, A_8 over time
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(A7s, color="#3498db", lw=1.2, label="A_7")
    ax.plot(A8s, color="#e74c3c", lw=1.2, label="A_8")
    ax.plot(As, color="#2c3e50", lw=1.4, ls="--", label="A = A_7·A_8")
    ax.axhline(0, color="k", lw=0.4)
    ax.set_xlabel("syllable index"); ax.set_ylabel("sub-head output")
    ax.set_title("Head outputs per syllable")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (f) syllable length distribution
    ax = fig.add_subplot(gs[1, 2])
    durations = np.array([s["n_samples"] for s in sp.syllable_log]) / sp.fs * 1e3
    ax.hist(durations, bins=15, color="#16a085",
            edgecolor="k", alpha=0.75)
    ax.set_xlabel("syllable duration (ms)")
    ax.set_ylabel("count")
    ax.set_title(f"Syllable durations  ·  mean={durations.mean():.0f} ms")
    ax.grid(alpha=0.3, axis="y")

    # (g) audio player SNR if pipeline ran
    ax = fig.add_subplot(gs[2, 0])
    if player.snr_list:
        ax.plot(player.snr_list, "o-", color="#e67e22",
                lw=1.2, ms=5)
        ax.set_xlabel("chunk index"); ax.set_ylabel("SNR (dB)")
        ax.set_title(f"MOSB round-trip SNR  ·  "
                     f"mean={np.mean(player.snr_list):.1f} dB")
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "audio pipeline disabled",
                ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")

    # (h) number of peaks per syllable
    ax = fig.add_subplot(gs[2, 1])
    ax.bar(np.arange(len(n_peaks)), n_peaks,
           color="#8e44ad", edgecolor="k", linewidth=0.3)
    ax.set_xlabel("syllable index"); ax.set_ylabel("# peaks")
    ax.set_title(f"Detected spectral peaks  ·  mean={n_peaks.mean():.1f}")
    ax.grid(alpha=0.3, axis="y")

    # (i) summary text
    ax = fig.add_subplot(gs[2, 2])
    ax.axis("off")
    s = sp.summary()
    txt = (
        f"q = 1/2 self-dual attention\n\n"
        f"syllables      = {s['n_syllables']}\n"
        f"accepted (≥½)  = {s['n_accepted']}\n"
        f"words (≥½)     = {s['n_words']}\n\n"
        f"mean A(1/2)    = {s['syllable_A_mean']:.4f}\n"
        f"max  A(1/2)    = {s['syllable_A_max']:.4f}\n"
        f"std  A(1/2)    = {s['syllable_A_std']:.4f}\n\n"
        f"α* = π/4       = {PI/4:.4f}\n"
        f"α_min / α_max  = {ALPHA_MIN:.3f} / {ALPHA_MAX:.3f}\n"
    )
    ax.text(0.0, 1.0, txt, va="top", family="monospace", fontsize=9)

    plt.suptitle(
        f"Microphone speech recognition  ·  q = 1/2  ·  "
        f"syllables → words via threshold crossing  ·  "
        f"α ∈ [{ALPHA_MIN:.3f}, {ALPHA_MAX:.3f}]",
        fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()


# ============================================================
#  CLI
# ============================================================
def main(argv=None):
    p = argparse.ArgumentParser(
        prog="microphone_speech_attention",
        description="Microphone speech recognition at q = 1/2 "
                    "self-dual threshold")
    p.add_argument("--duration", type=float, default=5.0,
                   help="capture duration in seconds (default 5)")
    p.add_argument("--fs", type=int, default=16_000,
                   help="sample rate (default 16000)")
    p.add_argument("--K-attn", type=int, default=16,
                   help="attention radius (default 16)")
    p.add_argument("--n-primes", type=int, default=32,
                   help="max primes for head §8 (default 32)")
    p.add_argument("--syllable-threshold", type=float, default=0.5,
                   help="A threshold for syllable acceptance (default 0.5)")
    p.add_argument("--word-threshold", type=float, default=0.5,
                   help="Σ A threshold for word completion (default 0.5)")
    p.add_argument("--no-audio-pipeline", action="store_true",
                   help="skip MOSB/sampler/spectrum audio pipeline")
    p.add_argument("--synthetic", action="store_true",
                   help="use synthetic speech instead of mic")
    p.add_argument("--plot", action="store_true",
                   help="show recognition plots")
    args = p.parse_args(argv)

    player = run_microphone_demo(
        duration_s=args.duration,
        fs=args.fs,
        K_attn=args.K_attn,
        n_primes=args.n_primes,
        syllable_threshold=args.syllable_threshold,
        word_threshold=args.word_threshold,
        run_audio_pipeline=not args.no_audio_pipeline,
        use_synthetic=args.synthetic,
    )

    if args.plot:
        visualize_recognition(player)

    return 0


if __name__ == "__main__":
    sys.exit(main())