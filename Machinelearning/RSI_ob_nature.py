#!/usr/bin/env python3
"""
rsi_direct_vs_indirect.py
=========================

Does direct observation of nature beat recursive self-improvement?

    Nature P       : multi-component natural pattern (ground truth)
    Direct D       : P + σ_meas            — analog / human observation
    Medium M(x)    : lossy extrapolation channel
        - writing  : quantize (b bits) + noise
        - LLM      : fit AR(2), regenerate, add noise
        - human    : mean + std, regenerate, add noise

    RSI loop:   I_0 = M(D),   I_{n+1} = M(I_n)
    Compare:    SNR(I_n, P)  vs  SNR(D, P)

Prediction:
    - Direct SNR is constant across n
    - Medium SNR degrades: writing ~ 1/sqrt(n), LLM faster,
      human collapses to a low plateau
    - Re-anchoring (periodic direct observation) restores SNR
    - Ensemble averaging cancels noise, NOT bias
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import periodogram


# ============================================================
#  Nature's pattern  — the ground truth
# ============================================================
def nature_pattern(N=2000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 10, N)

    damped = 1.0 * np.sin(2 * np.pi * 0.5 * t) * np.exp(-0.15 * t)
    chirp  = 0.3 * np.sin(2 * np.pi * (0.10 * t + 0.10 * t**2))

    freqs = np.fft.rfftfreq(N); freqs[0] = freqs[1]
    pink  = np.fft.irfft(rng.standard_normal(len(freqs)) / np.sqrt(freqs), n=N)
    pink  = pink / np.std(pink) * 0.4

    bumps = np.zeros(N)
    for c in (1.5, 4.0, 7.2):
        bumps += 0.6 * np.exp(-((t - c) / 0.15)**2)

    return damped + chirp + pink + bumps


# ============================================================
#  Direct observation  — analog / human
# ============================================================
def measure_direct(P, rng, sigma_meas=0.02):
    return P + sigma_meas * rng.standard_normal(len(P))


# ============================================================
#  Media  — indirect extrapolation
# ============================================================
def medium_writing(x, rng, bits=6, noise=0.02):
    lo, hi = x.min(), x.max()
    step = (hi - lo) / (2**bits - 1)
    xq = np.round((x - lo) / step) * step + lo
    return xq + noise * rng.standard_normal(len(x))


def medium_llm(x, rng, p=2, noise=0.05):
    N = len(x)
    y = x[p:]
    X = np.column_stack([x[p - i : N - i] for i in range(1, p + 1)])
    a, *_ = np.linalg.lstsq(X, y, rcond=None)

    out = np.zeros(N)
    out[:p] = x[:p]
    for t in range(p, N):
        out[t] = sum(a[i] * out[t - 1 - i] for i in range(p))
        out[t] += noise * rng.standard_normal()
    return out


def medium_human(x, rng, noise=0.05):
    mu, sd = x.mean(), x.std()
    return mu + sd * rng.standard_normal(len(x)) + noise * rng.standard_normal(len(x))


# ============================================================
#  SNR (signal power / error power, referenced to nature P)
# ============================================================
def snr_db(x, P):
    sig = np.mean(P ** 2)
    err = np.mean((x - P) ** 2)
    return 10 * np.log10(sig / (err + 1e-30))


# ============================================================
#  RSI loops
# ============================================================
def rsi_loop(medium, P, rng, n_iter=30):
    D = measure_direct(P, rng)
    hist = [D.copy()]
    x = D
    for _ in range(n_iter):
        x = medium(x, rng)
        hist.append(x.copy())
    return hist


def rsi_reanchor(medium, P, rng, n_iter=30, reanchor_every=5):
    D = measure_direct(P, rng)
    hist = [D.copy()]
    x = D
    for n in range(1, n_iter + 1):
        x = medium(x, rng)
        if n % reanchor_every == 0:
            x = measure_direct(P, rng)
        hist.append(x.copy())
    return hist


# ============================================================
#  Main
# ============================================================
def main():
    N = 2000
    P = nature_pattern(N)
    rng = np.random.default_rng(123)

    D = measure_direct(P, rng)
    s_direct = snr_db(D, P)

    print("=" * 78)
    print("RSI: direct observation of nature vs recursive extrapolation")
    print("=" * 78)
    print(f"  Nature pattern     : ||P||² = {np.mean(P**2):.3f}")
    print(f"  Direct observation : SNR = {s_direct:+.2f} dB  (constant in n)")
    print()

    media = {
        "writing (6-bit)":  lambda x, r: medium_writing(x, r, bits=6),
        "LLM (AR(2))":      lambda x, r: medium_llm(x, r, p=2),
        "human (μ,σ)":      lambda x, r: medium_human(x, r),
    }

    # ---- SNR without re-anchoring ----
    print("SNR (dB) at generation n   —   no re-anchoring")
    print(f"  {'medium':>18s}  {'n=0':>7s}  {'n=5':>7s}  "
          f"{'n=10':>7s}  {'n=20':>7s}  {'n=30':>7s}")
    print("  " + "-" * 64)
    print(f"  {'direct (only)':>18s}  " + "  ".join(f"{s_direct:>+7.2f}" for _ in range(5)))

    snr_hist = {}
    for name, medium in media.items():
        hist = rsi_loop(medium, P, np.random.default_rng(123))
        snrs = [snr_db(x, P) for x in hist]
        snr_hist[name] = snrs
        print(f"  {name:>18s}  " + "  ".join(f"{snrs[i]:>+7.2f}" for i in [0, 5, 10, 20, 30]))
    print()

    # ---- Re-anchoring ----
    print("Re-anchoring every 5 generations (direct observation resets)")
    print(f"  {'medium':>18s}  {'n=10':>7s}  {'n=20':>7s}  {'n=30':>7s}")
    print("  " + "-" * 44)
    reanch_hist = {}
    for name, medium in media.items():
        hist = rsi_reanchor(medium, P, np.random.default_rng(123), 30, 5)
        snrs = [snr_db(x, P) for x in hist]
        reanch_hist[name] = snrs
        print(f"  {name:>18s}  " +
              "  ".join(f"{snrs[i]:>+7.2f}" for i in [10, 20, 30]))
    print()

    # ---- Plots ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    gens = np.arange(31)
    colors = {"writing (6-bit)": "#16a085",
              "LLM (AR(2))":     "#3498db",
              "human (μ,σ)":     "#e74c3c"}

    # (a) SNR without re-anchor
    ax = axes[0, 0]
    for name, snrs in snr_hist.items():
        ax.plot(gens, snrs, lw=2, color=colors[name], label=name)
    ax.axhline(s_direct, color="k", ls="--", lw=1.5,
               label=f"direct ({s_direct:+.1f} dB)")
    ax.set_xlabel("generation"); ax.set_ylabel("SNR (dB)")
    ax.set_title("(a) SNR under RSI (no re-anchoring)\n"
                 "direct constant, all media degrade")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (b) SNR with re-anchoring
    ax = axes[0, 1]
    for name, snrs in reanch_hist.items():
        ax.plot(gens, snrs, lw=2, color=colors[name], label=name)
    ax.axhline(s_direct, color="k", ls="--", lw=1.5,
               label=f"direct ({s_direct:+.1f} dB)")
    for k in range(5, 31, 5):
        ax.axvline(k, color="orange", ls=":", lw=0.7, alpha=0.6)
    ax.set_xlabel("generation"); ax.set_ylabel("SNR (dB)")
    ax.set_title("(b) SNR with re-anchoring every 5 gens\n"
                 "each observation resets SNR to direct level")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (c) Signal comparison at n=30
    ax = axes[0, 2]
    t_show = np.arange(300, 500)
    ax.plot(t_show, P[300:500], "k-", lw=1.8, label="nature P", alpha=0.75)
    ax.plot(t_show, D[300:500], "--", color="#f1c40f", lw=1.2,
            label="direct (analog)")
    for name, medium in media.items():
        x30 = rsi_loop(medium, P, np.random.default_rng(123), 30)[-1]
        ax.plot(t_show, x30[300:500], "-", color=colors[name], lw=1.1,
                label=f"{name} (n=30)")
    ax.set_xlabel("time"); ax.set_ylabel("amplitude")
    ax.set_title("(c) Signal at n=30: direct tracks P,\n"
                 "medium extrapolations drift")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # (d) Ensemble averaging
    ax = axes[1, 0]
    Ms = [1, 2, 4, 8, 16, 32, 64]
    for name, medium in media.items():
        snrs = []
        for M in Ms:
            rng_e = np.random.default_rng(999)
            S = [rsi_loop(medium, P, rng_e, 30)[-1] for _ in range(M)]
            snrs.append(snr_db(np.mean(S, axis=0), P))
        ax.plot(Ms, snrs, "o-", lw=2, color=colors[name], label=name)
    ax.axhline(s_direct, color="k", ls="--", lw=1.5,
               label=f"direct ({s_direct:+.1f} dB)")
    ax.set_xscale("log")
    ax.set_xlabel("ensemble size M (independent RSI runs)")
    ax.set_ylabel("SNR (dB) after averaging")
    ax.set_title("(d) Ensemble averaging\n"
                 "cancels noise, NOT bias — capped below direct")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (e) Power spectral density
    ax = axes[1, 1]
    fP, pP = periodogram(P)
    pP = pP / pP.max()
    ax.loglog(fP[1:], pP[1:], "k-", lw=1.8, label="nature P", alpha=0.75)
    for name, medium in media.items():
        x30 = rsi_loop(medium, P, np.random.default_rng(123), 30)[-1]
        fx, px = periodogram(x30)
        px = px / px.max()
        ax.loglog(fx[1:], px[1:], "-", lw=1.2, color=colors[name],
                  label=f"{name} (n=30)")
    ax.set_xlabel("frequency"); ax.set_ylabel("PSD (normalised)")
    ax.set_title("(e) Power spectral density at n=30\n"
                 "medium removes high-frequency structure")
    ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")

    # (f) SNR distribution at n=30 over seeds
    ax = axes[1, 2]
    for name, medium in media.items():
        snrs = [snr_db(rsi_loop(medium, P, np.random.default_rng(s), 30)[-1], P)
                for s in range(50)]
        snrs = np.array(snrs)
        ax.hist(snrs, bins=15, alpha=0.45, color=colors[name],
                label=f"{name}\n  mean={snrs.mean():+.1f} dB")
    ax.axvline(s_direct, color="k", ls="--", lw=2.0,
               label=f"direct ({s_direct:+.1f} dB)")
    ax.set_xlabel("SNR at n=30 (dB)"); ax.set_ylabel("frequency")
    ax.set_title("(f) SNR distribution across 50 seeds\n"
                 "each medium occupies a distinct tier")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.suptitle(
        "RSI: direct observation of nature vs recursive extrapolation  ·  "
        "direct stays high; media drift toward their bias floor",
        fontsize=12,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("rsi_direct_vs_indirect.png", dpi=120, bbox_inches="tight")
    plt.show()

    # ---- Verdict ----
    print("=" * 78)
    print("Verdict")
    print("=" * 78)
    print()
    print(f"  Direct observation SNR   = {s_direct:+.2f} dB  (constant in n)")
    print("  Ordering at n = 30 (best -> worst):")
    ranked = sorted(snr_hist.items(), key=lambda kv: -kv[1][-1])
    for i, (name, snrs) in enumerate(ranked, 1):
        loss = s_direct - snrs[-1]
        print(f"    {i}. {name:20s}  {snrs[-1]:+7.2f} dB   "
              f"(direct − medium = {loss:+.2f} dB)")
    print()
    print("  Why 'pure noise' is the wrong description:")
    print("    - Writing  : bias fixed (quantize), noise grows  → slow decay")
    print("    - LLM      : bias GROWS (AR fit loses high freq)  → fast decay")
    print("    - Human    : bias MASSIVE (mean+std collapses)    → low plateau")
    print("    - Pure noise would require bias = 0 and only noise growth,")
    print("      which is the UNBIASED channel that no real medium has.")
    print()
    print("  Answer to the question:")
    print("    YES — direct observation of nature is fundamentally better")
    print("    than recursive extrapolation through any medium. The gap")
    print("    WIDENS with n, because each medium adds BIAS that never")
    print("    averages out. Ensemble averaging improves SNR by 1/sqrt(M)")
    print("    but cannot exceed the medium's bias floor.")
    print()
    print("    Direct observation is the only channel with bias = 0.")
    print("    Re-anchoring to direct observation (periodic re-measurement")
    print("    of nature) is the only mechanism that resets SNR.")


if __name__ == "__main__":
    main()