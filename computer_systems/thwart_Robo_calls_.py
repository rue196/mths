#!/usr/bin/env python3
"""
robocall_detector.py
====================

Detects robocalls and classifies audio as human/natural or synthetic.

Pipeline
--------
    audio (wav samples)
      → μ/τ spectral decomposition  (from AC_DC_elliptic_mobius_tau_muon
                                     _spectral_decomp.py)
      → features: μ/τ balance, richness, jitter, HF ratio
      → grid position:  (x, y) = (A(n_audio), A(n_audio + 1))
      → resolution:  ||(x, y) − g_4||  (from suisse_N_body.py)
      → classification:  HUMAN  or  SYNTHETIC
      → distance:  near / far  (HF rolloff proxy)

The μ/τ decomposition mirrors SpectralDensityMobius exactly:
    μ channel  = analytic-signal real part (in-phase / cosine basis)
    τ channel  = analytic-signal imag part (quadrature / sine basis)
    μ/τ peak   = phase of the complex projection onto each peak frequency
                 |cos φ| > |sin φ| → μ,  else → τ
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle

# ---- try import from suisse_N_body, fall back to local definitions ----
try:
    from suisse_N_body import A_of_n, grid_points, PI, E, a
except ImportError:
    PI = math.pi
    E = math.e
    a = 1.0 / (PI - E)

    def A_of_n(n):
        return 10.0 * a * math.sin(math.radians(n * n))

    def grid_points(n_max=8):
        return np.array([[A_of_n(n), A_of_n(n + 1)]
                         for n in range(1, n_max + 1)])

ALPHA   = 1.0 / (PI - E)
A_STEP  = ALPHA / 0.3628
DENSITY = 6.0 / (PI * PI)


# ============================================================
#  μ / τ spectral decomposition  (audio version)
# ============================================================
class AudioSpectralDecomposer:
    """
    Apply the AC/DC elliptic Möbius gate's μ/τ chirality split to
    an audio waveform.

    The parent module (SpectralDensityMobius) splits spectral peaks
    of ζ(t) by Re vs Im dominance.  We do the same here on the
    complex phasor projection of the Hilbert-analytic signal.
    """

    def __init__(self, sr: int = 16000):
        self.sr = int(sr)

    # ---------- Hilbert / analytic signal ----------
    def hilbert(self, audio: np.ndarray) -> np.ndarray:
        """Analytic signal via FFT Hilbert transform."""
        N = len(audio)
        W = np.fft.fft(audio)
        h = np.zeros(N, dtype=complex)
        h[0] = 1.0
        if N % 2 == 0:
            h[N // 2] = 1.0
        h[1:N // 2] = 2.0
        return np.fft.ifft(W * h)

    # ---------- μ / τ power split ----------
    def decompose(self, audio: np.ndarray) -> dict:
        analytic = self.hilbert(audio)
        mu_sig = analytic.real
        tau_sig = analytic.imag

        mu_pow = float(np.mean(mu_sig ** 2))
        tau_pow = float(np.mean(tau_sig ** 2))
        total = mu_pow + tau_pow + 1e-12

        return {
            'mu_signal': mu_sig,
            'tau_signal': tau_sig,
            'mu_power': mu_pow,
            'tau_power': tau_pow,
            'mu_ratio': mu_pow / total,
            'tau_ratio': tau_pow / total,
        }

    # ---------- spectral-peak chirality ----------
    def spectral_peaks(self, audio: np.ndarray,
                       n_peaks: int = 20) -> list:
        """
        Find spectral peaks and classify each as μ-dominant or
        τ-dominant by the phase of the complex phasor projection:

            phase ≈ 0    → cosine  (μ)
            phase ≈ ±π/2 → sine    (τ)
        """
        N = len(audio)
        audio_fft = np.fft.fft(audio)
        freqs = np.fft.fftfreq(N, 1 / self.sr)
        pos = freqs > 0
        P = np.abs(audio_fft[pos]) ** 2
        pos_freqs = freqs[pos]

        if len(P) < 5:
            return []

        # local maximum finder (mirrors the parent module's _find_peaks)
        P_thresh = float(np.max(P)) * 0.1
        peaks_idx = []
        for i in range(2, len(P) - 2):
            if (P[i] > P[i - 1] and P[i] > P[i + 1]
                    and P[i] > P[i - 2] and P[i] > P[i + 2]
                    and P[i] > P_thresh):
                peaks_idx.append(i)
        peaks_idx = peaks_idx[:n_peaks]

        analytic = self.hilbert(audio)
        t = np.arange(N) / self.sr

        peak_data = []
        for pk in peaks_idx:
            f_pk = float(pos_freqs[pk])
            if f_pk <= 0:
                continue
            phasor = np.exp(-2j * np.pi * f_pk * t)
            proj = np.sum(analytic * phasor)
            phase = float(np.angle(proj))

            cos_c = abs(math.cos(phase))
            sin_c = abs(math.sin(phase))
            chirality = 'mu' if cos_c >= sin_c else 'tau'

            peak_data.append({
                'frequency': f_pk,
                'power': float(P[pk]),
                'phase': phase,
                'cos_component': cos_c,
                'sin_component': sin_c,
                'chirality': chirality,
            })
        return peak_data


# ============================================================
#  Acoustic feature extraction
# ============================================================
class AcousticFeatures:
    def __init__(self, sr: int = 16000):
        self.sr = int(sr)
        self.decomp = AudioSpectralDecomposer(sr)

    def extract(self, audio: np.ndarray) -> dict:
        audio = np.asarray(audio, dtype=float)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # ---- 1. μ/τ power split ----
        dd = self.decomp.decompose(audio)
        peaks = self.decomp.spectral_peaks(audio, n_peaks=20)

        # ---- 2. peak-level chirality: μ vs τ fraction ----
        n_mu_peaks = sum(1 for p in peaks if p['chirality'] == 'mu')
        n_tau_peaks = sum(1 for p in peaks if p['chirality'] == 'tau')
        n_total_peaks = n_mu_peaks + n_tau_peaks

        if n_total_peaks > 0:
            mu_peak_ratio = n_mu_peaks / n_total_peaks
        else:
            mu_peak_ratio = 0.5

        # balance = 1 at perfectly balanced μ/τ = 0.5, 0 at extremes
        mu_tau_balance = 1.0 - 2.0 * abs(mu_peak_ratio - 0.5)

        # ---- 3. spectral flatness, HF ratio ----
        N = len(audio)
        P = np.abs(np.fft.fft(audio)) ** 2
        freqs = np.fft.fftfreq(N, 1 / self.sr)
        pos = freqs > 0
        P = P[pos]
        freqs = freqs[pos]
        P_norm = P / (np.sum(P) + 1e-12)

        hf_ratio = float(np.sum(P_norm[freqs > 3000]))
        spectral_flatness = float(np.exp(np.mean(np.log(P_norm + 1e-12))))

        # ---- 4. time-domain jitter (natural speech has micro-variation) ----
        frame_size = 512
        n_frames = N // frame_size
        zcr_per_frame = []
        pitches = []

        for i in range(n_frames):
            frame = audio[i * frame_size:(i + 1) * frame_size]
            zc = int(np.sum(np.abs(np.diff(np.sign(frame))) > 0))
            zcr_per_frame.append(zc)

            if len(frame) > 100:
                ac = np.correlate(frame, frame, mode='full')[len(frame) - 1:]
                ac = ac / (ac[0] + 1e-12)
                lo = int(self.sr / 500)
                hi = int(self.sr / 80)
                if hi < len(ac):
                    seg = ac[lo:hi]
                    if len(seg) > 0 and np.max(seg) > 0.3:
                        lag = lo + int(np.argmax(seg))
                        pitches.append(self.sr / lag)

        zcr_jitter = (float(np.std(zcr_per_frame) /
                            (np.mean(zcr_per_frame) + 1e-12))
                      if zcr_per_frame else 0.0)
        pitch_jitter = (float(np.std(pitches) /
                              (np.mean(pitches) + 1e-12))
                        if len(pitches) > 2 else 0.0)

        return {
            'mu_ratio': dd['mu_ratio'],
            'tau_ratio': dd['tau_ratio'],
            'mu_peak_ratio': mu_peak_ratio,
            'mu_tau_balance': mu_tau_balance,
            'hf_ratio': hf_ratio,
            'spectral_flatness': spectral_flatness,
            'zcr_jitter': zcr_jitter,
            'pitch_jitter': pitch_jitter,
            'n_peaks': n_total_peaks,
            'n_mu_peaks': n_mu_peaks,
            'n_tau_peaks': n_tau_peaks,
            'peaks': peaks,
            'decomp': dd,
        }


# ============================================================
#  Robocall detector
# ============================================================
class RobocallDetector:
    """
    Classifies audio as human/natural or synthetic/robocall.

    Grid mapping
    ------------
        naturalness_score = weighted combo of
            μ/τ balance, spectral richness, pitch jitter, HF presence
        n_audio  =  4  ±  deviation  (near g_4 if natural)
        (x, y)   =  (A(n_audio),  A(n_audio + 1))

    Resolution test
    ---------------
        d = ||(x, y) − g_4||
        resolved  ⇔  d < RES_WINDOW

    Classification
    --------------
        HUMAN      ⇔  μ/τ balanced  ∧  pitch jitter present
                     ∧  spectral richness present
        SYNTHETIC  ⇔  otherwise

    Distance (heuristic)
    --------------------
        near  ⇔  hf_ratio > HF_THRESHOLD
        far   ⇔  otherwise
    """

    RES_WINDOW   = 1.20
    HF_THRESHOLD = 0.08

    def __init__(self, sr: int = 16000):
        self.sr = int(sr)
        self.grid = grid_points(n_max=8)
        self.g4 = self.grid[3]          # (A(4), A(5))
        self.g4_x, self.g4_y = self.g4
        self.features = AcousticFeatures(sr)

    # ---------- main ----------
    def analyze(self, audio: np.ndarray) -> dict:
        feat = self.features.extract(audio)
        n_audio, x, y = self._map_to_grid(feat)
        resolution = self._resolve(x, y)
        classification = self._classify(feat, resolution)

        return {
            'n_audio': n_audio,
            'grid_xy': (x, y),
            'resolution': resolution,
            'features': feat,
            'classification': classification,
        }

    # ---------- feature → grid ----------
    def _map_to_grid(self, feat: dict):
        """
        naturalness_score → n_audio → (x, y).

        Natural human voice → n_audio ≈ 4 → (x, y) ≈ g_4
        Synthetic          → n_audio ≈ 5–8  (offset by μ-dominance)
        """
        balance = feat['mu_tau_balance']

        richness = (
            min(feat['n_peaks'] / 15.0, 1.0) * 0.4
            + min(feat['spectral_flatness'] * 3.0, 1.0) * 0.3
            + min(feat['zcr_jitter'] * 2.0, 1.0) * 0.3
        )
        jitter = min(feat['pitch_jitter'] * 5.0, 1.0)
        hf = min(feat['hf_ratio'] * 5.0, 1.0)

        naturalness = (
            0.35 * balance
            + 0.30 * richness
            + 0.25 * jitter
            + 0.10 * hf
        )

        # μ-dominant → positive offset (away from g_4 in the direction
        # of synthetic); τ-dominant → negative offset
        direction = +1.0 if feat['mu_peak_ratio'] >= 0.5 else -1.0
        deviation = (1.0 - naturalness) * 1.5 * direction

        n_audio = 4.0 + deviation
        n_audio = max(1.0, min(8.0, n_audio))

        x = A_of_n(n_audio)
        y = A_of_n(n_audio + 1)
        return float(n_audio), float(x), float(y)

    # ---------- resolution ----------
    def _resolve(self, x: float, y: float) -> dict:
        d = math.hypot(x - self.g4_x, y - self.g4_y)
        return {
            'distance_to_g4': float(d),
            'resolved': bool(d < self.RES_WINDOW),
            'grid_xy': (float(x), float(y)),
        }

    # ---------- classification ----------
    def _classify(self, feat: dict, resolution: dict) -> dict:
        # Human indicators:
        human_indicators = {
            'mu_tau_balanced': bool(feat['mu_tau_balance'] > 0.55),
            'pitch_jitter': bool(feat['pitch_jitter'] > 0.02),
            'rich_spectrum': bool(feat['n_peaks'] > 5),
            'zcr_jitter': bool(feat['zcr_jitter'] > 0.05),
        }
        human_score = sum(int(v) for v in human_indicators.values())
        is_human = human_score >= 2

        # Distance estimate (heuristic)
        is_near = bool(feat['hf_ratio'] > self.HF_THRESHOLD)
        distance = 'near' if is_near else 'far'

        # Confidence
        if is_human:
            conf = 0.5 + 0.3 * (human_score / 4.0) \
                   + 0.2 * int(resolution['resolved'])
        else:
            conf = 0.5 + 0.3 * ((4 - human_score) / 4.0) \
                   + 0.2 * int(not resolution['resolved'])

        return {
            'is_human': is_human,
            'is_synthetic': not is_human,
            'distance': distance,
            'confidence': min(conf, 1.0),
            'human_score': human_score,
            'human_indicators': human_indicators,
            'distance_indicators': {
                'hf_ratio': feat['hf_ratio'],
                'threshold': self.HF_THRESHOLD,
                'note': 'HF rolloff is a heuristic proxy; needs calibration',
            },
        }


# ============================================================
#  Test audio synthesis
# ============================================================
def synthesize_human_voice(duration=2.0, sr=16000, seed=42, far=False):
    rng = np.random.default_rng(seed)
    N = int(duration * sr)
    t = np.arange(N) / sr

    # Base pitch ~150 Hz with jitter
    f0 = 150 * (1 + 0.02 * np.sin(2 * np.pi * 3 * t)
                + 0.01 * np.cumsum(rng.standard_normal(N)) / np.sqrt(N))
    phase = np.cumsum(2 * np.pi * f0 / sr)

    signal = np.zeros(N)
    for k, amp in enumerate([1.0, 0.5, 0.3, 0.15, 0.08], 1):
        jitter = 1 + 0.15 * rng.standard_normal(N)
        signal += amp * jitter * np.sin(k * phase)

    # Breath noise
    signal += 0.08 * rng.standard_normal(N)

    # Formant-like amplitude modulation
    formant_env = 1 + 0.3 * np.sin(2 * np.pi * 2 * t)
    signal *= formant_env

    if far:
        # HF rolloff (lowpass)
        freqs = np.fft.fftfreq(N, 1 / sr)
        W = np.fft.fft(signal)
        W[np.abs(freqs) > 1500] = 0
        signal = np.fft.ifft(W).real
        # Add room reverb (delayed copy)
        signal += 0.15 * np.roll(signal, int(0.04 * sr))

    signal = signal / (np.max(np.abs(signal)) + 1e-12)
    return signal


def synthesize_robocall(duration=2.0, sr=16000, seed=42):
    rng = np.random.default_rng(seed)
    N = int(duration * sr)
    t = np.arange(N) / sr

    # Fixed pitch (TTS-like), no jitter
    f0 = 120.0 + 15.0 * np.sin(2 * np.pi * 2 * t)
    phase = np.cumsum(2 * np.pi * f0 / sr)

    signal = np.zeros(N)
    for k, amp in enumerate([1.0, 0.4, 0.15], 1):
        signal += amp * np.sin(k * phase)

    signal += 0.002 * rng.standard_normal(N)

    signal = signal / (np.max(np.abs(signal)) + 1e-12)
    return signal


def synthesize_pure_tone(duration=2.0, sr=16000, freq=440):
    N = int(duration * sr)
    t = np.arange(N) / sr
    return np.sin(2 * np.pi * freq * t)


# ============================================================
#  Main
# ============================================================
def main():
    sr = 16000
    detector = RobocallDetector(sr=sr)

    print("=" * 78)
    print("Robocall detector  ·  AC/DC spectral decomp + N-body resolution")
    print("=" * 78)
    print(f"  sr                  = {sr} Hz")
    print(f"  α = 1/(π−e)         = {ALPHA:.6f}")
    print(f"  g_4 = (A(4), A(5))  = ({detector.g4_x:.4f}, {detector.g4_y:.4f})")
    print(f"  resolution window   = {detector.RES_WINDOW}")
    print(f"  HF threshold        = {detector.HF_THRESHOLD}")
    print()

    tests = [
        ("human near-field",  synthesize_human_voice(far=False, seed=42)),
        ("human far-field",   synthesize_human_voice(far=True,  seed=43)),
        ("robocall (TTS)",    synthesize_robocall(seed=44)),
        ("pure tone 440Hz",   synthesize_pure_tone(freq=440)),
    ]

    print(f"  {'audio':>20s}  {'n_aud':>7s}  {'d(g4)':>7s}  "
          f"{'res':>5s}  {'bal':>6s}  {'jit':>7s}  "
          f"{'hf':>7s}  {'class':>10s}  {'dist':>5s}")
    print("  " + "-" * 88)

    results = {}
    for label, audio in tests:
        r = detector.analyze(audio)
        results[label] = r
        f = r['features']
        print(f"  {label:>20s}  {r['n_audio']:>7.3f}  "
              f"{r['resolution']['distance_to_g4']:>7.3f}  "
              f"{str(r['resolution']['resolved']):>5s}  "
              f"{f['mu_tau_balance']:>6.3f}  "
              f"{f['pitch_jitter']:>7.4f}  "
              f"{f['hf_ratio']:>7.4f}  "
              f"{'HUMAN' if r['classification']['is_human'] else 'SYNTHETIC':>10s}  "
              f"{r['classification']['distance']:>5s}")

    print()
    print("=" * 78)
    print("Detailed analysis  ·  human near-field")
    print("=" * 78)
    r = results["human near-field"]
    f = r['features']
    print(f"  μ power ratio        = {f['mu_ratio']:.4f}")
    print(f"  τ power ratio        = {f['tau_ratio']:.4f}")
    print(f"  μ peak fraction      = {f['mu_peak_ratio']:.4f}")
    print(f"  μ/τ balance          = {f['mu_tau_balance']:.4f}  (1=perfect)")
    print(f"  HF ratio             = {f['hf_ratio']:.4f}")
    print(f"  spectral flatness    = {f['spectral_flatness']:.6f}")
    print(f"  ZCR jitter           = {f['zcr_jitter']:.4f}")
    print(f"  pitch jitter         = {f['pitch_jitter']:.4f}")
    print(f"  spectral peaks       = {f['n_peaks']}")
    print(f"    μ peaks            = {f['n_mu_peaks']}")
    print(f"    τ peaks            = {f['n_tau_peaks']}")
    print(f"  n_audio              = {r['n_audio']:.4f}")
    print(f"  grid position        = ({r['grid_xy'][0]:.4f}, {r['grid_xy'][1]:.4f})")
    print(f"  distance to g_4      = {r['resolution']['distance_to_g4']:.4f}")
    print(f"  resolved             = {r['resolution']['resolved']}")
    print(f"  classification       = "
          f"{'HUMAN' if r['classification']['is_human'] else 'SYNTHETIC'}")
    print(f"  distance category    = {r['classification']['distance']}")
    print(f"  confidence           = {r['classification']['confidence']:.3f}")
    print(f"  human indicators     = {r['classification']['human_indicators']}")
    print()

    visualize(tests, results, detector)


# ============================================================
#  Visualization
# ============================================================
def visualize(tests, results, detector):
    fig = plt.figure(figsize=(18, 11))
    gs = GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.28)

    colors = {
        'human near-field': '#16a085',
        'human far-field':  '#3498db',
        'robocall (TTS)':   '#e67e22',
        'pure tone 440Hz':  '#9b59b6',
    }
    markers = {
        'human near-field': 'o',
        'human far-field':  's',
        'robocall (TTS)':   '^',
        'pure tone 440Hz':  'D',
    }

    # ---- (a) grid position vs g_4 ----
    ax = fig.add_subplot(gs[0, 0])
    n_vals = np.linspace(1, 8, 100)
    ax.plot([A_of_n(n) for n in n_vals],
            [A_of_n(n + 1) for n in n_vals],
            'k-', lw=0.8, alpha=0.5, label='finite-step grid')

    ax.scatter([detector.g4_x], [detector.g4_y],
               s=400, marker='*', color='#e74c3c',
               edgecolor='k', linewidth=1.5, zorder=10,
               label='g_4  (π-recovery)')
    ax.add_patch(Circle((detector.g4_x, detector.g4_y),
                        detector.RES_WINDOW,
                        fill=False, ls='--',
                        color='#e74c3c', alpha=0.5, lw=1.5))

    for label, r in results.items():
        x, y = r['grid_xy']
        ax.scatter([x], [y], s=200,
                   color=colors[label], marker=markers[label],
                   edgecolor='k', linewidth=1.2, zorder=8,
                   label=f"{label}\n(n={r['n_audio']:.2f})")
    ax.set_xlabel('x = A(n_audio)')
    ax.set_ylabel('y = A(n_audio + 1)')
    ax.set_title('(a) Grid position vs g_4  (π-recovery point)')
    ax.legend(fontsize=7, loc='best')
    ax.grid(alpha=0.3)

    # ---- (b) distance from g_4 ----
    ax = fig.add_subplot(gs[0, 1])
    labels = list(results.keys())
    distances = [results[l]['resolution']['distance_to_g4'] for l in labels]
    bar_colors = [colors[l] for l in labels]
    ax.bar(range(len(labels)), distances,
           color=bar_colors, edgecolor='k')
    ax.axhline(detector.RES_WINDOW, color='#e74c3c', ls='--', lw=1.5,
               label=f'resolution window = {detector.RES_WINDOW}')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, fontsize=9)
    ax.set_ylabel('distance to g_4')
    ax.set_title('(b) Distance from π-recovery point')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')

    # ---- (c) μ/τ balance + pitch jitter ----
    ax = fig.add_subplot(gs[1, 0])
    balances = [results[l]['features']['mu_tau_balance'] for l in labels]
    jitters = [results[l]['features']['pitch_jitter'] for l in labels]
    x_pos = np.arange(len(labels))
    w = 0.35
    ax.bar(x_pos - w / 2, balances, w, label='μ/τ balance',
           color='#2c3e50', edgecolor='k')
    ax2 = ax.twinx()
    ax2.bar(x_pos + w / 2, jitters, w, label='pitch jitter',
            color='#e67e22', edgecolor='k', alpha=0.75)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=20, fontsize=9)
    ax.set_ylabel('μ/τ balance  (1=perfect)', color='#2c3e50')
    ax2.set_ylabel('pitch jitter', color='#e67e22')
    ax.set_title('(c) μ/τ balance and pitch jitter')
    ax.grid(alpha=0.3, axis='y')
    ax.legend(loc='upper left', fontsize=8)
    ax2.legend(loc='upper right', fontsize=8)

    # ---- (d) waveforms ----
    ax = fig.add_subplot(gs[1, 1])
    t_show = np.arange(sr_show := 16000) / sr_show
    offset = 0
    for label, audio in tests:
        ax.plot(t_show, audio[:16000] * 0.8 + offset,
                color=colors[label], lw=1.0, alpha=0.85)
        ax.text(-0.05, offset, label, ha='right', va='center',
                fontsize=9, color=colors[label])
        offset += 1.5
    ax.set_yticks([])
    ax.set_xlabel('time [s]')
    ax.set_title('(d) Audio waveforms  (first 1 s)')
    ax.set_xlim(-0.05, 1.0)
    ax.grid(alpha=0.2, axis='x')

    plt.suptitle(
        "Robocall detector  ·  AC/DC spectral decomposition  +  "
        "N-body finite-step resolution",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('robocall_detector_demo.png',
                dpi=120, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    main()