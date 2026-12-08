#!/usr/bin/env python3
"""
solar_mobius_gate.py
====================

Solar cell model on the elliptic Möbius gate.

Adjustments from the AC/DC spectral version
-------------------------------------------
  · DC field   = wire_analog electron cloud   (steady built-in potential)
  · AC field   = μ carrier (generation) + τ carrier (recombination)
  · middle band [T/4, 3T/4] = semiconductor absorption region
  · ρ_elec(t)  = photogenerated carrier density
  · Shockley-Queisser limit at E_g = 1.34 eV → 33.7%
  · single-diode I-V curve and fill factor

Mappings
--------
  |ζ(t)|²               photon flux proxy
  L(t), peaks(L)        photon energy axis / absorption resonances
  μ carrier (cos)       photogeneration  (positive, σ_μ = +1)
  τ carrier (cos)       recombination    (negative, σ_τ = −1)
  E_DC                  built-in potential  (wire_analog cloud)
  E_AC_mu, E_AC_tau     AC carriers
  ρ_elec(t) middle      photogenerated density
  QY = (mid band density) / (total density)
  η_SQ = 33.7% at E_g = 1.34 eV
  η_actual = η_SQ × QY × FF
"""

from __future__ import annotations
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from DC_chirp import DCMobiusGate
from wire_analog import alternating_E_field, pi_e, spin_grade


# ============================================================
#  Constants
# ============================================================
PI      = math.pi
E       = math.e
ALPHA   = 1.0 / (PI - E)
A_STEP  = ALPHA / 0.3628
DENSITY = 6.0 / (PI * PI)

# --- Solar (Shockley-Queisser) constants ---
E_G_OPTIMAL    = 1.34        # eV
E_G_SILICON    = 1.12        # eV
SQ_LIMIT       = 0.337       # 33.7% single-junction
AM15_POWER     = 1000.0      # W/m²
T_SUN          = 5778.0      # K
T_CELL_DEFAULT = 300.0       # K
K_B_EV         = 8.617e-5    # eV/K
FILL_FACTOR    = 0.85
Q_EV           = 1.602e-19   # J/eV


def sq_efficiency(E_g_eV: float) -> dict:
    """
    Shockley-Queisser detailed-balance limit (analytical fit).

        η(E_g) = η_max · exp(-((E_g - E_g_opt)/σ)²)

    peak 33.7% at 1.34 eV, σ ≈ 0.55.
    """
    eta = SQ_LIMIT * math.exp(-((E_g_eV - E_G_OPTIMAL) / 0.55) ** 2)
    eta = min(eta, SQ_LIMIT)
    loss_thermal   = max(0.0, 1 - E_G_OPTIMAL / E_g_eV) if E_g_eV > 0 else 0.0
    loss_below_gap = (max(0.0, (E_G_OPTIMAL - E_g_eV) / E_G_OPTIMAL)
                      if E_g_eV > 0 else 0.0)
    return {
        'E_g_eV': E_g_eV,
        'eta_SQ': eta,
        'eta_max_theoretical': eta,
        'loss_thermalization': loss_thermal,
        'loss_below_gap': loss_below_gap,
        'P_in_W_per_m2': AM15_POWER,
        'P_out_max_W_per_m2': eta * AM15_POWER,
    }


# ============================================================
#  Main class
# ============================================================
class SolarCellMobiusGate:
    """Solar cell on the elliptic Möbius gate."""

    def __init__(self,
                 K:         int   = 20,
                 J_C:       float = 1.0,
                 omega:     float = 1.0,
                 N_samples: int   = 512,
                 smooth:    bool  = True,
                 E_g_eV:    float = E_G_OPTIMAL,
                 T_cell:    float = T_CELL_DEFAULT):
        self.K         = int(K)
        self.J_C       = float(J_C)
        self.omega     = float(omega)
        self.N_samples = int(N_samples)
        self.E_g_eV    = float(E_g_eV)
        self.T_cell    = float(T_cell)

        # ---- 1. gate ----
        self.gate = DCMobiusGate(K=K, smooth=smooth)
        self.T    = self.gate.period

        # ---- 2. sample ζ ----
        self.t     = np.linspace(0.0, self.T, self.N_samples)
        self.zeta  = np.array([self.gate.zeta(ti) for ti in self.t])
        self.power = np.abs(self.zeta) ** 2

        # ---- 3. arc length ----
        dRe = np.diff(self.zeta.real, prepend=self.zeta.real[0])
        dIm = np.diff(self.zeta.imag, prepend=self.zeta.imag[0])
        self.arc = np.cumsum(np.sqrt(dRe**2 + dIm**2))
        self.arc /= (self.arc[-1] + 1e-12)

        # ---- 4. peaks + μ/τ split ----
        self.peak_idx = self._find_peaks(self.arc)
        self.muon_idx, self.tau_idx = self._split_peaks()

        # ---- 5. middle-band electron density ----
        self._build_electron_cloud()

        # ---- 6. DC (electron cloud) / AC (μ, τ carriers) ----
        self._build_dc_ac_split()

        # ---- 7. spectral peaks ----
        self._build_spectrum()

        # ---- 8. SQ + QY + I-V ----
        self._build_solar_cell()

    # --------------------------------------------------------
    def _find_peaks(self, arr):
        ker = np.ones(5) / 5.0
        sm  = np.convolve(arr, ker, mode="same")
        peaks = []
        for i in range(2, len(sm) - 2):
            if (sm[i] > sm[i-1] and sm[i] > sm[i+1]
                    and sm[i] > sm[i-2] and sm[i] > sm[i+2]):
                peaks.append(i)
        return np.array(peaks, dtype=int)

    def _split_peaks(self):
        mu, ta = [], []
        for pk in self.peak_idx:
            z = self.zeta[pk]
            if abs(z) < 1e-12:
                continue
            (mu if z.real >= z.imag else ta).append(int(pk))
        return np.array(mu, dtype=int), np.array(ta, dtype=int)

    # --------------------------------------------------------
    def _build_electron_cloud(self):
        """Middle band = semiconductor absorption region."""
        T = self.T
        in_mid = (self.t > 0.25 * T) & (self.t < 0.75 * T)
        rho = np.zeros_like(self.power)
        for i in range(self.N_samples):
            if not in_mid[i]:
                continue
            r_eff = self.t[i] / T * PI
            pe    = pi_e(self.t[i], r_eff)
            rho[i] = self.power[i] * pe
        self.electron_density = rho
        self.middle_mask      = in_mid

        prob = rho / (rho.sum() + 1e-12)
        rng  = np.random.default_rng(2024)
        self.electron_t = rng.choice(self.t, size=200, p=prob)
        self.electron_weight = np.interp(self.electron_t, self.t, rho)

    # --------------------------------------------------------
    def _build_dc_ac_split(self):
        """
        DC  = wire_analog electron cloud  (steady built-in potential)
        AC  = μ carrier (generation) + τ carrier (recombination)

        Note: at J_C = 1, S_μ + S_τ ≡ 0, so the naive E_DC from
        S_μ + S_τ is zero.  We therefore use the electron cloud
        density (from wire_analog.AnalogWire) as the DC baseline.
        """
        # base values from wire_analog (constants)
        half   = self.N_samples // 2
        r_samp = np.arange(1, half + 1, dtype=float)
        S_mu, S_tau = alternating_E_field(
            self.t[:half], r_samp, J_C=self.J_C)
        self.S_mu_const  = float(S_mu)
        self.S_tau_const = float(S_tau)

        # ---- DC: built-in potential from electron cloud ----
        self.E_DC = np.where(self.middle_mask,
                             self.electron_density, 0.0)

        # ---- AC: μ (generation) and τ (recombination) carriers ----
        # magnitudes are equal at J_C = 1; we keep them as separate
        # channels so the I-V model can use "generation" and
        # "recombination" as independent quantities.
        self.E_AC_mu  = np.abs(S_mu)  * np.cos(self.omega * self.t)
        self.E_AC_tau = np.abs(S_tau) * np.cos(self.omega * self.t)

        self.E_AC    = self.E_AC_mu
        self.E_total = self.E_DC + self.E_AC

        # Π_e bounds (cloud intensity)
        self.Pi_e = np.array([
            pi_e(ti, ti / self.T * PI) for ti in self.t
        ])

    # --------------------------------------------------------
    def _build_spectrum(self):
        if self.peak_idx.size == 0:
            self.spec_f   = np.array([])
            self.spec_P   = np.array([])
            self.spec_channel  = np.array([], dtype=object)
            self.spec_muon_mask = np.array([], dtype=bool)
            self.spec_tau_mask  = np.array([], dtype=bool)
            self.psd_f = self.psd_P = np.array([])
            return

        s_mu  = spin_grade(self.J_C, 0.0)
        s_tau = spin_grade(self.J_C, 1.0)
        f_list, P_list, ch_list = [], [], []
        prev_arc = 0.0
        for pk in self.peak_idx:
            lam      = float(self.arc[pk] - prev_arc)
            prev_arc = float(self.arc[pk])
            f_k      = 1.0 / (lam + 1e-6)

            z   = self.zeta[pk]
            mag = abs(z) + 1e-12
            w_mu  = max(0.0, z.real / mag) * abs(s_mu)
            w_tau = max(0.0, z.imag / mag) * abs(s_tau)
            P_k   = float(self.power[pk]) * (w_mu + w_tau)

            f_list.append(f_k)
            P_list.append(P_k)
            ch_list.append("muon" if w_mu >= w_tau else "tau")

        self.spec_f   = np.array(f_list)
        self.spec_P   = np.array(P_list)
        self.spec_channel    = np.array(ch_list, dtype=object)
        self.spec_muon_mask  = (self.spec_channel == "muon")
        self.spec_tau_mask   = (self.spec_channel == "tau")

        if self.spec_f.size > 0:
            fmin = max(self.spec_f.min(), 1e-3)
            fmax = max(self.spec_f.max(), fmin * 2)
            self.psd_f = np.logspace(
                math.log10(fmin), math.log10(fmax), 256)
            self.psd_P = np.zeros_like(self.psd_f)
            sigma = 0.15
            for f0, P0 in zip(self.spec_f, self.spec_P):
                self.psd_P += P0 * np.exp(
                    -0.5 * ((np.log10(self.psd_f)
                             - math.log10(max(f0, 1e-9))) / sigma) ** 2)

    # --------------------------------------------------------
    def _build_solar_cell(self):
        rho_mid   = self.electron_density[self.middle_mask].sum()
        rho_total = self.electron_density.sum() + 1e-12
        self.quantum_yield = float(rho_mid / rho_total)

        self.sq = sq_efficiency(self.E_g_eV)
        self.eta_SQ = self.sq['eta_SQ']

        self.fill_factor = FILL_FACTOR
        self.eta_actual  = self.eta_SQ * self.quantum_yield * self.fill_factor
        self.P_out_max   = self.eta_actual * AM15_POWER

        self._build_iv_curve()

    def _build_iv_curve(self):
        V_t     = K_B_EV * self.T_cell
        n_ideal = 1.5

        V_oc_est = self.E_g_eV * 0.8
        I_ph     = self.eta_SQ * AM15_POWER / V_oc_est
        I_0      = 1e-10

        V = np.linspace(0, self.E_g_eV, 200)
        I = I_ph - I_0 * (np.exp(V / (n_ideal * V_t)) - 1)
        I = np.maximum(I, 0.0)

        I_sc = float(I[0]) if I.size else 0.0
        with np.errstate(invalid='ignore'):
            V_oc_mask = I > 0
        V_oc = float(V[V_oc_mask][-1]) if V_oc_mask.any() else 0.0

        P = I * V
        P_max_curve = float(P.max()) if P.size else 0.0
        V_mp        = float(V[P.argmax()]) if P.size else 0.0
        FF_curve    = P_max_curve / (I_sc * V_oc + 1e-12)

        self.iv = dict(V=V, I=I, P=P,
                       I_sc=I_sc, V_oc=V_oc,
                       P_max=P_max_curve, V_mp=V_mp,
                       FF=FF_curve)

    # --------------------------------------------------------
    def solar_report(self) -> str:
        L = ["=" * 76,
             "Solar cell  ·  elliptic Möbius gate",
             "=" * 76,
             f"  K                : {self.K}",
             f"  J_C              : {self.J_C}",
             f"  ω (AC carrier)   : {self.omega:.4f}",
             f"  period           : {self.T:.6f}",
             "",
             f"  E_g (bandgap)    : {self.E_g_eV:.4f} eV",
             f"  T_cell           : {self.T_cell:.1f} K",
             f"  P_in (AM1.5)     : {AM15_POWER:.0f} W/m²",
             "",
             "  Shockley-Queisser:",
             f"    η_SQ (max)     : {self.eta_SQ*100:.2f}%",
             f"    QY             : {self.quantum_yield:.4f}",
             f"    FF             : {self.fill_factor:.4f}",
             f"    η_actual       : {self.eta_actual*100:.2f}%",
             f"    P_out          : {self.P_out_max:.2f} W/m²",
             "",
             "  I-V metrics:",
             f"    I_sc           : {self.iv['I_sc']:.4f} A/m²",
             f"    V_oc           : {self.iv['V_oc']:.4f} V",
             f"    P_max          : {self.iv['P_max']:.2f} W/m²",
             f"    V_mp           : {self.iv['V_mp']:.4f} V",
             f"    FF (curve)     : {self.iv['FF']:.4f}",
             "",
             "  DC / AC split:",
             f"    E_DC mean      : {self.E_DC.mean():.4e}",
             f"    E_DC max       : {self.E_DC.max():.4e}",
             f"    E_AC_mu max    : {np.abs(self.E_AC_mu).max():.4e}",
             f"    E_AC_tau max   : {np.abs(self.E_AC_tau).max():.4e}",
             f"    S_mu (const)   : {self.S_mu_const:+.4e}",
             f"    S_tau (const)  : {self.S_tau_const:+.4e}",
             "",
             f"  electron density : {self.electron_t.size} particles",
             f"  middle band      : [{0.25*self.T:.3f}, {0.75*self.T:.3f}]",
             f"  ⟨ρ_elec⟩ (mid)   : "
             f"{self.electron_density[self.middle_mask].mean():.4e}"]
        if self.spec_f.size > 0:
            L += ["",
                  f"  spectral peaks   : {self.spec_f.size}",
                  f"    μ peaks        : {int(self.spec_muon_mask.sum())}",
                  f"    τ peaks        : {int(self.spec_tau_mask.sum())}"]
        return "\n".join(L)

    # --------------------------------------------------------
    def visualize(self):
        fig = plt.figure(figsize=(16, 12))
        gs  = GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.32)

        # (a) amplitude + arc
        ax = fig.add_subplot(gs[0, 0])
        ax.plot(self.t, self.power, color="#3498db", lw=1.2,
                label=r"$|\zeta|^2$")
        ax2 = ax.twinx()
        ax2.plot(self.t, self.arc, color="#e67e22", lw=1.0,
                 ls="--", alpha=0.8)
        ax2.set_ylabel("L(t)", color="#e67e22")
        ax.set_xlabel("t"); ax.set_ylabel(r"$|\zeta|^2$", color="#3498db")
        ax.set_title("Amplitude + arc length")
        ax.grid(alpha=0.3)

        # (b) μ/τ peaks
        ax = fig.add_subplot(gs[0, 1])
        ax.plot(self.t, self.arc, color="#2c3e50", lw=1.1, alpha=0.7)
        if self.muon_idx.size:
            ax.scatter(self.t[self.muon_idx], self.arc[self.muon_idx],
                       color="#e74c3c", s=55, zorder=5,
                       label=f"μ ({self.muon_idx.size})",
                       edgecolors="k")
        if self.tau_idx.size:
            ax.scatter(self.t[self.tau_idx], self.arc[self.tau_idx],
                       color="#3498db", s=55, zorder=5, marker="s",
                       label=f"τ ({self.tau_idx.size})", edgecolors="k")
        ax.set_xlabel("t"); ax.set_ylabel("arc length")
        ax.set_title("Arc peaks  ·  μ generation / τ recombination")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # (c) middle band electron density
        ax = fig.add_subplot(gs[0, 2])
        ax.fill_between(self.t, 0, self.electron_density,
                        color="#8e44ad", alpha=0.25,
                        label="ρ_elec")
        ax.scatter(self.electron_t, self.electron_weight,
                   color="#8e44ad", s=12, alpha=0.65,
                   edgecolors="k")
        ax.axvspan(0.25 * self.T, 0.75 * self.T,
                   color="gray", alpha=0.08, zorder=0)
        ax.set_xlabel("t"); ax.set_ylabel("electron density")
        ax.set_title("Middle band  ·  photogeneration")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # (d) DC field
        ax = fig.add_subplot(gs[1, 0])
        ax.plot(self.t, self.E_DC, color="#e67e22", lw=1.4,
                label="E_DC (built-in)")
        ax.axvspan(0.25 * self.T, 0.75 * self.T,
                   color="gray", alpha=0.08, zorder=0)
        ax.set_xlabel("t"); ax.set_ylabel("E_DC")
        ax.set_title("DC field  ·  wire_analog electron cloud")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # (e) AC μ + τ carriers
        ax = fig.add_subplot(gs[1, 1])
        ax.plot(self.t, self.E_AC_mu, "r-", lw=1.0, alpha=0.8,
                label="μ carrier (generation)")
        ax.plot(self.t, self.E_AC_tau, "b--", lw=1.0, alpha=0.8,
                label="τ carrier (recombination)")
        ax.axhline(0, color="gray", lw=0.4)
        ax.set_xlabel("t"); ax.set_ylabel("E_AC")
        ax.set_title("AC carriers  ·  μ + τ")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # (f) I-V curve
        ax = fig.add_subplot(gs[1, 2])
        V, I, P = self.iv['V'], self.iv['I'], self.iv['P']
        ax.plot(V, I, color="#16a085", lw=1.4, label="I(V)")
        ax.axhline(self.iv['I_sc'], color="#3498db", ls=":",
                   alpha=0.5, label=f"I_sc={self.iv['I_sc']:.2f}")
        ax.axvline(self.iv['V_oc'], color="#e74c3c", ls=":",
                   alpha=0.5, label=f"V_oc={self.iv['V_oc']:.2f}")
        ax.axvline(self.iv['V_mp'], color="#f1c40f", ls="--",
                   alpha=0.5, label=f"V_mp={self.iv['V_mp']:.2f}")
        ax.set_xlabel("V (V)"); ax.set_ylabel("I (A/m²)")
        ax.set_title(f"I-V  ·  FF = {self.iv['FF']:.3f}")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # (g) power curve
        ax = fig.add_subplot(gs[2, 0])
        ax.plot(V, P, color="#8e44ad", lw=1.6)
        ax.scatter([self.iv['V_mp']], [self.iv['P_max']],
                   color="#f1c40f", s=100, edgecolors="k", zorder=5,
                   label=f"Mpp: {self.iv['P_max']:.1f} W/m²")
        ax.set_xlabel("V (V)"); ax.set_ylabel("P (W/m²)")
        ax.set_title(f"Power  ·  P_max = {self.iv['P_max']:.1f} W/m²")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # (h) spectral peaks
        ax = fig.add_subplot(gs[2, 1])
        if self.spec_f.size > 0:
            if self.spec_muon_mask.any():
                ax.scatter(self.spec_f[self.spec_muon_mask],
                           self.spec_P[self.spec_muon_mask],
                           color="#e74c3c", s=55, marker="o",
                           edgecolors="k",
                           label=f"μ ({int(self.spec_muon_mask.sum())})")
            if self.spec_tau_mask.any():
                ax.scatter(self.spec_f[self.spec_tau_mask],
                           self.spec_P[self.spec_tau_mask],
                           color="#3498db", s=55, marker="s",
                           edgecolors="k",
                           label=f"τ ({int(self.spec_tau_mask.sum())})")
            ax.set_xscale("log")
        ax.set_xlabel("frequency"); ax.set_ylabel("P(f)")
        ax.set_title("Spectral peaks  ·  absorption resonances")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

        # (i) summary
        ax = fig.add_subplot(gs[2, 2])
        ax.axis("off")
        ax.text(0.0, 1.0,
                f"Shockley-Queisser\n\n"
                f"  E_g       = {self.E_g_eV:.3f} eV\n"
                f"  η_SQ      = {self.eta_SQ*100:.2f}%\n"
                f"  QY        = {self.quantum_yield:.4f}\n"
                f"  FF        = {self.fill_factor:.3f}\n"
                f"  η_actual  = {self.eta_actual*100:.2f}%\n"
                f"  P_in      = {AM15_POWER:.0f} W/m²\n"
                f"  P_out     = {self.P_out_max:.1f} W/m²\n"
                f"\n"
                f"  I_sc      = {self.iv['I_sc']:.3f} A/m²\n"
                f"  V_oc      = {self.iv['V_oc']:.3f} V\n"
                f"  P_max     = {self.iv['P_max']:.2f} W/m²\n"
                f"  V_mp      = {self.iv['V_mp']:.3f} V\n"
                f"  FF(I-V)   = {self.iv['FF']:.3f}\n"
                f"\n"
                f"  DC   = E_DC (electron cloud)\n"
                f"  AC   = μ gen + τ rec\n"
                f"  band = middle [T/4, 3T/4]",
                va="top", family="monospace", fontsize=9)

        plt.suptitle(
            f"Solar cell  ·  elliptic Möbius gate  ·  "
            f"E_g = {self.E_g_eV:.2f} eV  ·  "
            f"η_SQ = {self.eta_SQ*100:.1f}%  ·  "
            f"η_actual = {self.eta_actual*100:.1f}%",
            fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()


# ============================================================
#  Demo
# ============================================================
def demo():
    print("=" * 76)
    print("Solar cell  ·  elliptic Möbius gate")
    print("=" * 76)
    print(f"  α              = 1/(π − e)  = {ALPHA:.6f}")
    print(f"  A_STEP                      = {A_STEP:.6f}")
    print(f"  E_g_optimal                 = {E_G_OPTIMAL:.2f} eV")
    print(f"  η_SQ (single-junction)      = {SQ_LIMIT*100:.1f}%")
    print(f"  AM1.5                       = {AM15_POWER:.0f} W/m²")
    print()

    cell = SolarCellMobiusGate(
        K=20, J_C=1.0, omega=1.0,
        N_samples=512, smooth=True,
        E_g_eV=E_G_OPTIMAL, T_cell=T_CELL_DEFAULT)
    print(cell.solar_report())
    print()

    # ---- E_g sweep ----
    print("=" * 76)
    print("E_g sweep  ·  Shockley-Queisser")
    print("=" * 76)
    print(f"  {'E_g (eV)':>10}  {'η_SQ':>8}  {'QY':>8}  "
          f"{'η_actual':>10}  {'P_out':>12}")
    print("  " + "-" * 54)
    for Eg in (0.8, 1.0, 1.12, 1.34, 1.6, 2.0):
        c = SolarCellMobiusGate(K=20, E_g_eV=Eg)
        print(f"  {Eg:>10.2f}  "
              f"{c.eta_SQ*100:>7.2f}%  "
              f"{c.quantum_yield:>8.4f}  "
              f"{c.eta_actual*100:>9.2f}%  "
              f"{c.P_out_max:>10.1f} W/m²")
    print()

    print("=" * 76)
    print("Summary")
    print("=" * 76)
    print("  DC   = wire_analog electron cloud → built-in potential")
    print("  AC   = μ carrier (generation) + τ carrier (recombination)")
    print("  band = middle [T/4, 3T/4]  →  absorption region")
    print("  ρ_elec(t)  = photogenerated carrier density")
    print("  η_SQ       = 33.7% at E_g = 1.34 eV")
    print("  QY         = middle-band / total density")
    print("  η_actual   = η_SQ × QY × FF")
    print("  I-V        = single-diode model")
    print()
    cell.visualize()


if __name__ == "__main__":
    demo()