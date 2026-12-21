#!/usr/bin/env python3
"""
led_spectral_extension.py
=========================

LED extension of the AC/DC elliptic Möbius spectral decomposition.

Parent module  (AC_DC_elliptic_mobius_tau_muon_spectral_decomp.py):
    |ζ(t)|²     amplitude envelope
    L(t)        arc length of ζ
    peaks(L)    arc-length resonances  →  f_k, P_k, chirality (μ or τ)
    ρ_elec(t)   electron point-particle density (middle band)
    E(t)        alternating AC E-field, E = E_μ + E_τ

LED extension
-------------
    1.  Wavelength assignment per spectral peak:
            f_k   →   λ_k   in visible spectrum [380, 750] nm
            μ peaks  →  blue-green   [380, 550] nm  (short wavelength)
            τ peaks  →  yellow-red   [550, 750] nm  (long  wavelength)

    2.  Middle band = the LED output, carried by E(t):
            window(t)    = 1  on  t ∈ [T/4, 3T/4],  else  0
            LED_μ(t)     = max(0, E_μ(t))  ·  ρ_elec(t)  ·  window(t)
            LED_τ(t)     = max(0, E_τ(t))  ·  ρ_elec(t)  ·  window(t)
            LED_total(t) = LED_μ(t) + LED_τ(t)

        The AC E-field is rectified (LED is unidirectional): the LED
        pulses on during the positive half-cycles of E(t).

    3.  RGB output:
            color_μ      = power-weighted mean color of μ peaks
            color_τ      = power-weighted mean color of τ peaks
            RGB(t)       = I_μ(t)  ·  color_μ   +   I_τ(t)  ·  color_τ
        (with I_μ, I_τ normalised to the LED total peak)

    4.  LED spectrogram:
            at each time sample, each spectral peak contributes its own
            wavelength line, brightness = I(t) · P_k / max(P)
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ---- parent imports ----
from AC_DC_elliptic_mobius_tau_muon_spectral_decomp import (
    SpectralDensityMobius,
    PI, E, ALPHA, A_STEP, DENSITY,
)


# ============================================================
#  Visible-wavelength → RGB
# ============================================================
def wavelength_to_rgb(wavelength_nm: float) -> np.ndarray:
    """Standard visible-spectrum mapping, returns RGB in [0, 1]."""
    wl = float(wavelength_nm)
    if wl < 380 or wl > 750:
        return np.zeros(3, dtype=float)

    if wl < 440:
        R = -(wl - 440) / (440 - 380)
        G = 0.0
        B = 1.0
    elif wl < 490:
        R = 0.0
        G = (wl - 440) / (490 - 440)
        B = 1.0
    elif wl < 510:
        R = 0.0
        G = 1.0
        B = -(wl - 510) / (510 - 490)
    elif wl < 580:
        R = (wl - 510) / (580 - 510)
        G = 1.0
        B = 0.0
    elif wl < 645:
        R = 1.0
        G = -(wl - 645) / (645 - 580)
        B = 0.0
    else:
        R = 1.0
        G = 0.0
        B = 0.0

    # intensity fall-off at the spectrum edges
    if wl < 420:
        factor = 0.3 + 0.7 * (wl - 380) / (420 - 380)
    elif wl > 700:
        factor = 0.3 + 0.7 * (750 - wl) / (750 - 700)
    else:
        factor = 1.0

    return np.clip(np.array([R * factor, G * factor, B * factor], dtype=float),
                   0.0, 1.0)


# ============================================================
#  LED spectral extension
# ============================================================
class LEDSpectralExtension:
    """
    LED extension of SpectralDensityMobius.

    The spectral peaks of the parent module become LED wavelengths,
    split by μ/τ chirality.  The middle band of the elliptic gate
    becomes the LED emission window, and the AC E-field is the
    carrier that drives the LED on/off.
    """

    def __init__(self, est: SpectralDensityMobius):
        self.est = est
        self._build_wavelengths()
        self._build_led_output()
        self._build_spectrum_map()

    # --------------------------------------------------------
    def _build_wavelengths(self):
        """
        f_k  →  λ_k  (visible spectrum), chirality-split:

            μ peaks   →  λ ∈ [380, 550] nm   (blue → green)
            τ peaks   →  λ ∈ [550, 750] nm   (green → red)
        """
        f = self.est.spec_f
        if f.size == 0:
            self.peak_lambda = np.array([])
            self.peak_rgb = np.zeros((0, 3))
            return

        fmin = float(f.min())
        fmax = float(f.max())
        log_fmin = math.log(max(fmin, 1e-12))
        log_fmax = math.log(max(fmax, 1e-12))
        span = max(log_fmax - log_fmin, 1e-12)

        self.peak_lambda = np.zeros(f.size)
        self.peak_rgb = np.zeros((f.size, 3))

        for k, ch in enumerate(self.est.spec_channel):
            fk = max(float(f[k]), 1e-12)
            u = (math.log(fk) - log_fmin) / span         # 0 → 1 (log-f)
            if ch == "muon":
                # μ channel: blue-green band.  High f → shortest λ.
                lam = 550.0 - u * (550.0 - 380.0)
            else:
                # τ channel: yellow-red band.  High f → middle-yellow.
                lam = 750.0 - u * (750.0 - 550.0)
            lam = float(np.clip(lam, 380.0, 750.0))
            self.peak_lambda[k] = lam
            self.peak_rgb[k] = wavelength_to_rgb(lam)

    # --------------------------------------------------------
    def _build_led_output(self):
        """
        LED output (middle band), carried by E(t) · ρ_elec(t).
        """
        t = self.est.t
        T = self.est.T
        in_mid = (t > 0.25 * T) & (t < 0.75 * T)
        self.led_window = in_mid.astype(float)
        rho = self.est.electron_density           # already 0 outside mid

        # Rectified E-field  (LED is unidirectional)
        E_mu_rect  = np.maximum(0.0, self.est.E_mu)
        E_tau_rect = np.maximum(0.0, self.est.E_tau)

        # Chirality weights from the spectral peaks
        if self.est.spec_f.size > 0:
            P = self.est.spec_P
            mu_mask = self.est.spec_muon_mask
            tau_mask = self.est.spec_tau_mask
            P_mu = float(P[mu_mask].sum()) if mu_mask.any() else 0.0
            P_tau = float(P[tau_mask].sum()) if tau_mask.any() else 0.0
            P_tot = P_mu + P_tau + 1e-12
            self.mu_fraction = P_mu / P_tot
            self.tau_fraction = P_tau / P_tot

            self.mu_color = (
                (self.peak_rgb[mu_mask] * P[mu_mask, None]).sum(axis=0)
                / (P_mu + 1e-12)
                if mu_mask.any() else np.zeros(3))
            self.tau_color = (
                (self.peak_rgb[tau_mask] * P[tau_mask, None]).sum(axis=0)
                / (P_tau + 1e-12)
                if tau_mask.any() else np.zeros(3))
        else:
            self.mu_fraction = 0.5
            self.tau_fraction = 0.5
            self.mu_color = np.array([0.30, 0.50, 1.00])
            self.tau_color = np.array([1.00, 0.55, 0.30])

        # LED intensities
        self.I_mu = rho * E_mu_rect * in_mid * self.mu_fraction
        self.I_tau = rho * E_tau_rect * in_mid * self.tau_fraction
        self.I_total = self.I_mu + self.I_tau

        peak = max(float(self.I_total.max()), 1e-12)
        self.I_norm = self.I_total / peak
        self.I_mu_norm = self.I_mu / peak
        self.I_tau_norm = self.I_tau / peak

        # RGB(t)  =  I_μ·color_μ  +  I_τ·color_τ
        self.rgb_t = (np.outer(self.I_mu_norm, self.mu_color)
                      + np.outer(self.I_tau_norm, self.tau_color))
        self.rgb_t = np.clip(self.rgb_t, 0.0, 1.0)

    # --------------------------------------------------------
    def _build_spectrum_map(self):
        """
        LED spectrogram:  each peak contributes its wavelength line at
        each time sample, brightness  =  I_norm(t) · P_k / max(P).
        """
        n_t = self.est.N_samples
        f = self.est.spec_f
        if f.size == 0:
            self.led_map = np.zeros((n_t, 0, 3))
            return

        P = self.est.spec_P
        Pmax = max(float(P.max()), 1e-12)
        contrib = np.zeros((n_t, f.size, 3))
        for k in range(f.size):
            weight = float(P[k]) / Pmax
            contrib[:, k, :] = np.outer(self.I_norm,
                                        self.peak_rgb[k] * weight)
        self.led_map = np.clip(contrib, 0.0, 1.0)

    # --------------------------------------------------------
    def report(self) -> str:
        T = self.est.T
        L = ["=" * 78,
             "LED extension of spectral density  ·  elliptic Möbius gate",
             "=" * 78]
        L.append(f"  α  = 1/(π−e)                = {ALPHA:.6f}")
        L.append(f"  A_STEP                      = {A_STEP:.6f}")
        L.append(f"  6/π²                        = {DENSITY:.6f}")
        L.append("")
        L.append("  Wavelength assignment  (μ → blue-green, τ → yellow-red):")
        if self.peak_lambda.size > 0:
            mu_mask = self.est.spec_muon_mask
            tau_mask = self.est.spec_tau_mask
            if mu_mask.any():
                lam_mu = self.peak_lambda[mu_mask]
                L.append(f"    μ peaks                 = {int(mu_mask.sum()):>3d}"
                         f"   λ ∈ [{lam_mu.min():.1f}, {lam_mu.max():.1f}] nm")
            else:
                L.append(f"    μ peaks                 =   0")
            if tau_mask.any():
                lam_tau = self.peak_lambda[tau_mask]
                L.append(f"    τ peaks                 = {int(tau_mask.sum()):>3d}"
                         f"   λ ∈ [{lam_tau.min():.1f}, {lam_tau.max():.1f}] nm")
            else:
                L.append(f"    τ peaks                 =   0")
            L.append(f"    full span               = "
                     f"[{self.peak_lambda.min():.1f}, "
                     f"{self.peak_lambda.max():.1f}] nm")
        else:
            L.append("    no spectral peaks")
        L.append("")
        L.append("  LED output  (middle band, carried by E(t)):")
        L.append(f"    middle band             = "
                 f"[{0.25 * T:.4f}, {0.75 * T:.4f}]  "
                 f"(t ∈ [T/4, 3T/4])")
        L.append(f"    μ power fraction        = {self.mu_fraction:.4f}")
        L.append(f"    τ power fraction        = {self.tau_fraction:.4f}")
        L.append(f"    color_μ  (RGB)          = "
                 f"({self.mu_color[0]:.3f}, {self.mu_color[1]:.3f}, "
                 f"{self.mu_color[2]:.3f})")
        L.append(f"    color_τ  (RGB)          = "
                 f"({self.tau_color[0]:.3f}, {self.tau_color[1]:.3f}, "
                 f"{self.tau_color[2]:.3f})")
        L.append("")
        L.append("  LED intensity:")
        L.append(f"    max I_total             = {self.I_total.max():.4e}")
        if self.led_window.any():
            L.append(f"    mean I_total (mid band) = "
                     f"{self.I_total[self.led_window > 0].mean():.4e}")
        L.append(f"    peak I_norm             = {self.I_norm.max():.4f}")
        L.append("")
        L.append("  RGB(t) output:")
        L.append(f"    max R                   = "
                 f"{self.rgb_t[:, 0].max():.4f}")
        L.append(f"    max G                   = "
                 f"{self.rgb_t[:, 1].max():.4f}")
        L.append(f"    max B                   = "
                 f"{self.rgb_t[:, 2].max():.4f}")
        L.append("")
        L.append("  Interpretation:")
        L.append("    · LED is ON only inside the middle band  t ∈ [T/4, 3T/4]")
        L.append("    · LED brightness at each sample  =  ρ_elec(t)·max(0,E(t))")
        L.append("    · LED colour comes from the μ/τ chirality of each")
        L.append("      spectral peak: μ → blue-green, τ → yellow-red")
        L.append("    · RGB(t) is the visible carrier: AC E-field drives the LED")
        L.append("      on/off, electron density modulates its amplitude")
        return "\n".join(L)

    # --------------------------------------------------------
    def visualize(self):
        est = self.est
        T = est.T
        t = est.t

        fig = plt.figure(figsize=(18, 11))
        gs = GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.30)

        # ---- (a) wavelength vs frequency ----
        ax = fig.add_subplot(gs[0, 0])
        if self.peak_lambda.size > 0:
            mu_mask = est.spec_muon_mask
            tau_mask = est.spec_tau_mask
            if mu_mask.any():
                ax.scatter(est.spec_f[mu_mask],
                           self.peak_lambda[mu_mask],
                           color="#3498db", s=90, marker="o",
                           edgecolor="k", linewidth=0.7,
                           label=f"μ peaks ({int(mu_mask.sum())})",
                           zorder=5)
            if tau_mask.any():
                ax.scatter(est.spec_f[tau_mask],
                           self.peak_lambda[tau_mask],
                           color="#e74c3c", s=90, marker="s",
                           edgecolor="k", linewidth=0.7,
                           label=f"τ peaks ({int(tau_mask.sum())})",
                           zorder=5)
            ax.set_xscale("log")
        ax.axhline(550, color="gray", ls="--", lw=0.8,
                   label="μ | τ boundary  (550 nm)")
        ax.axhline(380, color="#1a5276", ls=":", lw=0.6, alpha=0.6)
        ax.axhline(750, color="#922b21", ls=":", lw=0.6, alpha=0.6)
        ax.set_xlabel("frequency  f  (arc-length resonance)")
        ax.set_ylabel("wavelength  λ  [nm]")
        ax.set_title("(a) Wavelength assignment\n"
                     "μ → blue-green,  τ → yellow-red")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3, which="both")

        # ---- (b) AC E-field rectified for LED + middle band ----
        ax = fig.add_subplot(gs[0, 1])
        ax.plot(t, est.E_mu, color="#3498db", lw=0.8, alpha=0.35,
                label="E_μ  (raw)")
        ax.plot(t, est.E_tau, color="#e74c3c", lw=0.8, alpha=0.35,
                label="E_τ  (raw)")
        ax.plot(t, np.maximum(0.0, est.E_mu), color="#1a5276",
                lw=1.4, label="max(0, E_μ)   ← LED driver")
        ax.plot(t, np.maximum(0.0, est.E_tau), color="#922b21",
                lw=1.4, label="max(0, E_τ)   ← LED driver")
        ax.axvspan(0.25 * T, 0.75 * T, color="yellow", alpha=0.15,
                   label="middle band  (LED window)")
        ax.set_xlabel("t")
        ax.set_ylabel("E(t)")
        ax.set_title("(b) Rectified AC E-field\n"
                     "middle band = LED emission window")
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)

        # ---- (c) LED intensity decomposition ----
        ax = fig.add_subplot(gs[0, 2])
        ax.fill_between(t, 0, self.I_mu_norm,
                        color="#3498db", alpha=0.55,
                        label=f"LED_μ  (weight {self.mu_fraction:.2f})")
        ax.fill_between(t, 0, self.I_tau_norm,
                        color="#e74c3c", alpha=0.55,
                        label=f"LED_τ  (weight {self.tau_fraction:.2f})")
        ax.plot(t, self.I_norm, color="k", lw=1.3,
                label="LED total")
        ax.axvspan(0.25 * T, 0.75 * T, color="yellow", alpha=0.08)
        ax.set_xlabel("t")
        ax.set_ylabel("LED intensity  (normalised)")
        ax.set_title("(c) LED output  ·  middle band only\n"
                     "I(t) = ρ_elec(t) · max(0, E(t))")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)

        # ---- (d) LED spectrogram: wavelength × time ----
        ax = fig.add_subplot(gs[1, 0])
        if self.peak_lambda.size > 0:
            step = max(1, est.N_samples // 160)
            t_sub = t[::step]
            I_sub = self.I_norm[::step]
            for k in range(self.peak_lambda.size):
                lam = self.peak_lambda[k]
                col = self.peak_rgb[k]
                for ts, Is in zip(t_sub, I_sub):
                    if Is > 0.02:
                        ax.plot(ts, lam, 'o', color=col,
                                alpha=float(Is), markersize=5.5,
                                markeredgecolor='none')
            ax.axhline(550, color="gray", ls="--", lw=0.6,
                       alpha=0.7)
        ax.axvspan(0.25 * T, 0.75 * T, color="yellow", alpha=0.08)
        ax.set_xlabel("t")
        ax.set_ylabel("wavelength  λ  [nm]")
        ax.set_title("(d) LED spectrogram\n"
                     "each peak = a wavelength line; brightness = I(t)")
        ax.grid(alpha=0.3)

        # ---- (e) RGB(t) ----
        ax = fig.add_subplot(gs[1, 1])
        ax.plot(t, self.rgb_t[:, 0], color="#e74c3c", lw=1.3, label="R")
        ax.plot(t, self.rgb_t[:, 1], color="#16a085", lw=1.3, label="G")
        ax.plot(t, self.rgb_t[:, 2], color="#3498db", lw=1.3, label="B")
        ax.axvspan(0.25 * T, 0.75 * T, color="yellow", alpha=0.08)
        ax.set_xlabel("t")
        ax.set_ylabel("RGB channel  (normalised)")
        ax.set_title("(e) RGB(t)  =  I_μ·color_μ  +  I_τ·color_τ\n"
                     "LED emission colour over time")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3)

        # ---- (f) wavelength histogram by chirality ----
        ax = fig.add_subplot(gs[1, 2])
        if self.peak_lambda.size > 0:
            bins = np.linspace(380, 750, 38)
            mu_mask = est.spec_muon_mask
            tau_mask = est.spec_tau_mask
            if mu_mask.any():
                ax.hist(self.peak_lambda[mu_mask], bins=bins,
                        color="#3498db", alpha=0.75,
                        edgecolor="k", linewidth=0.5,
                        label=f"μ ({int(mu_mask.sum())})")
            if tau_mask.any():
                ax.hist(self.peak_lambda[tau_mask], bins=bins,
                        color="#e74c3c", alpha=0.75,
                        edgecolor="k", linewidth=0.5,
                        label=f"τ ({int(tau_mask.sum())})")
            ax.axvline(550, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("wavelength  λ  [nm]")
        ax.set_ylabel("peak count")
        ax.set_title("(f) Wavelength distribution\n"
                     "μ → blue-green   ·   τ → yellow-red")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3, axis="y")

        plt.suptitle(
            f"LED extension of spectral density  ·  "
            f"wavelength → μ / τ chirality  ·  "
            f"middle band = LED output carried by E(t)  ·  "
            f"α = {ALPHA:.4f}",
            fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 78)
    print("LED extension of spectral density  ·  Möbius gate")
    print("=" * 78)
    print(f"  α  = 1/(π−e)                = {ALPHA:.6f}")
    print(f"  A_STEP                      = {A_STEP:.6f}")
    print(f"  6/π²                        = {DENSITY:.6f}")
    print()

    # ---- build parent spectral estimator ----
    est = SpectralDensityMobius(
        K=20, J_C=1.0, omega=1.0,
        N_samples=512, smooth=True)

    # ---- wrap with LED extension ----
    led = LEDSpectralExtension(est)
    print(led.report())
    print()

    # ---- show a few peak wavelength assignments ----
    if est.spec_f.size > 0:
        print("--- first 12 peaks with LED wavelength ---")
        print(f"  {'k':>3}  {'f_k':>10}  {'λ_k [nm]':>10}  "
              f"{'P_k':>11}  {'ch':>5}  {'colour':>22}")
        for k in range(min(12, est.spec_f.size)):
            r, g, b = led.peak_rgb[k]
            print(f"  {k:>3d}  {est.spec_f[k]:>10.4f}  "
                  f"{led.peak_lambda[k]:>10.1f}  "
                  f"{est.spec_P[k]:>11.4e}  "
                  f"{est.spec_channel[k]:>5s}  "
                  f"({r:.2f}, {g:.2f}, {b:.2f})")
        print()

    # ---- summary of what the LED shows ----
    print("--- summary ---")
    print("  wavelength per peak        f_k  →  λ_k ∈ [380, 750] nm")
    print("  μ peaks → blue-green       λ ∈ [380, 550] nm  (short)")
    print("  τ peaks → yellow-red       λ ∈ [550, 750] nm  (long)")
    print("  LED window                 middle band  t ∈ [T/4, 3T/4]")
    print("  LED driver                 ρ_elec(t) · max(0, E(t))")
    print("  LED_μ, LED_τ               chirality-weighted channels")
    print("  RGB(t)                     I_μ · color_μ + I_τ · color_τ")
    print()

    led.visualize()


if __name__ == "__main__":
    demo()