"""Generate diagnostic plots for the UA 1176 FET compressor model.

Produces five figures saved to plots/:
    1. transfer_curve.png          — static I/O curve for all ratios + ABI
    2. gain_reduction_transient.png — GR vs time for a burst, fast/slow settings
    3. envelope_step_response.png  — envelope follower step response across τ range
    4. harmonic_spectrum.png       — FFT showing HD2/HD3 vs compression depth
    5. sidechain_hpf_response.png  — detection path HPF frequency response
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sig

# Ensure src/ is importable when run from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compressor import Compressor1176
from src.detector import VF_DIGITAL, ac_couple, detect, envelope_follower
from src.gain import gain_linear, gain_reduction_db
from src.output import output_saturation

PLOTS_DIR = Path(__file__).resolve().parent
SRATE = 44100

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)

RATIO_COLOURS = {4: "#2196F3", 8: "#4CAF50", 12: "#FF9800", 20: "#F44336"}
ABI_COLOUR = "#9C27B0"


# ---------------------------------------------------------------------------
# 1. Static transfer curve
# ---------------------------------------------------------------------------


def plot_transfer_curve() -> None:
    """Input level (dBFS) vs output level (dBFS) for all ratios + ABI."""
    threshold = -20.0
    input_db = np.linspace(-60.0, 0.0, 2000)
    input_lin = 10.0 ** (input_db / 20.0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("1176 Static Transfer Curve  (threshold = −20 dBFS)", fontsize=10)

    # --- Left: output level ---
    ax = axes[0]
    ax.set_xlabel("Input level (dBFS)")
    ax.set_ylabel("Output level (dBFS)")
    ax.set_title("Input vs Output")

    for ratio, colour in RATIO_COLOURS.items():
        gr = gain_reduction_db(input_lin, threshold, float(ratio))
        output_db = input_db - gr
        ax.plot(input_db, output_db, color=colour, label=f"{ratio}:1", linewidth=1.6)

    # All-buttons-in
    gr_abi = gain_reduction_db(input_lin, threshold, ratio=4.0, all_buttons_in=True)
    output_abi = input_db - gr_abi
    ax.plot(input_db, output_abi, color=ABI_COLOUR, label="All-in", linewidth=1.6, linestyle="--")

    # Unity line
    ax.plot(input_db, input_db, color="0.6", linewidth=0.8, linestyle=":", label="Unity")
    ax.axvline(threshold, color="0.5", linewidth=0.8, linestyle="--")
    ax.set_xlim(-60, 0)
    ax.legend(fontsize=8)

    # --- Right: gain reduction ---
    ax2 = axes[1]
    ax2.set_xlabel("Input level (dBFS)")
    ax2.set_ylabel("Gain reduction (dB)")
    ax2.set_title("Gain Reduction")

    for ratio, colour in RATIO_COLOURS.items():
        gr = gain_reduction_db(input_lin, threshold, float(ratio))
        ax2.plot(input_db, gr, color=colour, label=f"{ratio}:1", linewidth=1.6)

    ax2.plot(input_db, gr_abi, color=ABI_COLOUR, label="All-in", linewidth=1.6, linestyle="--")
    ax2.axvline(threshold, color="0.5", linewidth=0.8, linestyle="--")
    ax2.axhline(0, color="0.5", linewidth=0.5)
    ax2.set_xlim(-60, 0)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "transfer_curve.png")
    plt.close(fig)
    print("  Saved: transfer_curve.png")


# ---------------------------------------------------------------------------
# 2. Gain reduction transient
# ---------------------------------------------------------------------------


def plot_gain_reduction_transient() -> None:
    """GR meter trace for a 100 ms burst, fast vs slow attack/release."""
    duration = 0.6  # seconds
    burst_start = 0.05
    burst_end = 0.25
    n = int(duration * SRATE)
    t = np.arange(n) / SRATE

    # Burst: 1 kHz sine at −6 dBFS
    x = np.zeros(n)
    mask = (t >= burst_start) & (t < burst_end)
    x[mask] = 0.5 * np.sin(2 * np.pi * 1000 * t[mask])

    settings = [
        # label          tau_a    tau_r   colour
        ("Fast A / Fast R", 0.00002, 0.05, "#2196F3"),
        ("Fast A / Slow R", 0.00002, 1.1, "#4CAF50"),
        ("Slow A / Fast R", 0.0008, 0.05, "#FF9800"),
        ("Slow A / Slow R", 0.0008, 1.1, "#F44336"),
    ]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_title("Gain Reduction vs Time  (100 ms burst, −6 dBFS, 4:1, thr = −20 dBFS)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gain reduction (dB)")

    for label, tau_a, tau_r, colour in settings:
        comp = Compressor1176(
            threshold_db=-20.0,
            ratio=4,
            tau_attack=tau_a,
            tau_release=tau_r,
            srate=SRATE,
        )
        gr = comp.gain_reduction(x)
        ax.plot(t, gr, label=label, color=colour, linewidth=1.4)

    ax.axvspan(burst_start, burst_end, alpha=0.08, color="blue", label="Burst on")
    ax.set_xlim(0, duration)
    ax.set_ylim(bottom=0)
    ax.invert_yaxis()
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gain_reduction_transient.png")
    plt.close(fig)
    print("  Saved: gain_reduction_transient.png")


# ---------------------------------------------------------------------------
# 3. Envelope follower step response
# ---------------------------------------------------------------------------


def plot_envelope_step_response() -> None:
    """Envelope follower step response across the hardware τ range."""
    # Use a 200 ms rectangular pulse then 600 ms release window
    attack_window = 0.003  # 3 ms to see the attack clearly
    hold_window = 0.05
    release_window = 1.2
    total = attack_window + hold_window + release_window
    n = int(total * SRATE)
    t = np.arange(n) / SRATE * 1000  # ms

    n_att = int(attack_window * SRATE)
    n_hold = int(hold_window * SRATE)

    x = np.zeros(n)
    x[: n_att + n_hold] = 1.0  # step on then off

    # Hardware extremes
    attack_times = [20e-6, 800e-6]   # 20 µs, 800 µs
    release_times = [50e-3, 1100e-3]  # 50 ms, 1100 ms

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Envelope Follower Step Response", fontsize=10)

    # --- Attack zoom ---
    ax = axes[0]
    ax.set_title("Attack  (first 3 ms)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Envelope amplitude")
    zoom_samples = n_att

    colours = ["#2196F3", "#F44336"]
    for tau_a, colour in zip(attack_times, colours):
        env = envelope_follower(x, tau_attack=tau_a, tau_release=0.05, srate=SRATE)
        label = f"τ_a = {tau_a * 1e6:.0f} µs"
        ax.plot(t[:zoom_samples], env[:zoom_samples], label=label, color=colour, linewidth=1.6)

    # Theoretical RC curves
    t_s = np.arange(zoom_samples) / SRATE
    for tau_a, colour in zip(attack_times, colours):
        theoretical = 1.0 - np.exp(-t_s / tau_a)
        ax.plot(t_s * 1000, theoretical, color=colour, linewidth=0.7, linestyle="--", alpha=0.6)

    ax.legend(fontsize=8)
    ax.set_xlim(0, attack_window * 1000)

    # --- Release zoom ---
    ax2 = axes[1]
    ax2.set_title("Release  (after burst ends)")
    ax2.set_xlabel("Time (ms, relative to burst end)")
    ax2.set_ylabel("Envelope amplitude")

    release_start = n_att + n_hold
    release_end = release_start + int(1.1 * SRATE)  # 1.1 s window
    t_rel_ms = np.arange(release_end - release_start) / SRATE * 1000

    colours_r = ["#4CAF50", "#FF9800"]
    for tau_r, colour in zip(release_times, colours_r):
        env = envelope_follower(x, tau_attack=20e-6, tau_release=tau_r, srate=SRATE)
        label = f"τ_r = {tau_r * 1000:.0f} ms"
        ax2.plot(
            t_rel_ms,
            env[release_start:release_end],
            label=label,
            color=colour,
            linewidth=1.6,
        )

    # Theoretical decay
    t_r_s = np.arange(release_end - release_start) / SRATE
    for tau_r, colour in zip(release_times, colours_r):
        theoretical = np.exp(-t_r_s / tau_r)
        ax2.plot(t_r_s * 1000, theoretical, color=colour, linewidth=0.7, linestyle="--", alpha=0.6)

    ax2.legend(fontsize=8)
    ax2.set_xlim(0, t_rel_ms[-1])

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "envelope_step_response.png")
    plt.close(fig)
    print("  Saved: envelope_step_response.png")


# ---------------------------------------------------------------------------
# 4. Harmonic spectrum (FET distortion)
# ---------------------------------------------------------------------------


def plot_harmonic_spectrum() -> None:
    """FFT of compressor output at 1 kHz, showing HD2/HD3 vs GR depth."""
    duration = 0.5
    n = int(duration * SRATE)
    t = np.arange(n) / SRATE
    f0 = 1000.0

    # Thresholds chosen to give ~0, 6, 12, 20 dB of gain reduction
    # Input level: −6 dBFS (amplitude 0.5)
    input_amp = 0.5
    x = input_amp * np.sin(2 * np.pi * f0 * t)

    threshold_settings = [
        ("~0 dB GR",  0.0,   "#BDBDBD"),
        ("~6 dB GR",  -6.0,  "#2196F3"),
        ("~12 dB GR", -12.0, "#FF9800"),
        ("~18 dB GR", -18.0, "#F44336"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.suptitle(
        "FET Harmonic Distortion  (1 kHz, −6 dBFS input, 4:1, fast A/R)",
        fontsize=10,
    )

    freq_axis = np.fft.rfftfreq(n, 1.0 / SRATE)
    freq_mask = freq_axis <= 8000

    for ax, (label, thr, colour) in zip(axes.flat, threshold_settings):
        comp = Compressor1176(
            threshold_db=thr,
            ratio=4,
            tau_attack=20e-6,
            tau_release=0.05,
            makeup_db=0.0,
            srate=SRATE,
        )
        y = comp.process(x)

        # Skip initial transient
        skip = int(0.05 * SRATE)
        y_steady = y[skip:]
        n_steady = len(y_steady)

        # Apply Hann window
        window = np.hanning(n_steady)
        Y = np.fft.rfft(y_steady * window)
        freq = np.fft.rfftfreq(n_steady, 1.0 / SRATE)
        mag_db = 20.0 * np.log10(np.abs(Y) / (n_steady / 2) + 1e-12)

        mask = freq <= 8000
        ax.plot(freq[mask], mag_db[mask], color=colour, linewidth=1.0)

        # Mark harmonics
        for h in range(1, 6):
            hf = h * f0
            if hf <= 8000:
                idx = np.argmin(np.abs(freq - hf))
                ax.axvline(hf, color="0.5", linewidth=0.5, linestyle="--", alpha=0.5)
                ax.text(hf + 30, mag_db[idx] + 1, f"f{h}", fontsize=7, color="0.4")

        # Estimate GR for annotation
        gr = comp.gain_reduction(x)
        mean_gr = np.mean(gr[skip:])
        ax.set_title(f"{label}  (mean GR ≈ {mean_gr:.1f} dB)")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Level (dBFS)")
        ax.set_xlim(0, 8000)
        ax.set_ylim(-120, 0)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "harmonic_spectrum.png")
    plt.close(fig)
    print("  Saved: harmonic_spectrum.png")


# ---------------------------------------------------------------------------
# 5. Sidechain HPF frequency response
# ---------------------------------------------------------------------------


def plot_sidechain_hpf_response() -> None:
    """Magnitude response of the sidechain AC-coupling HPF."""
    from src.detector import ac_coupling_coeffs

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_title("Sidechain AC-Coupling HPF — Frequency Response")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")

    fc = 15.0
    b, a = ac_coupling_coeffs(fc, SRATE)
    f, h = sig.freqz(b, a, worN=8192, fs=SRATE)

    mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
    ax.semilogx(f[1:], mag_db[1:], color="#2196F3", linewidth=1.8, label=f"HPF  fc = {fc} Hz")

    # Annotate −3 dB point
    idx_3db = np.argmin(np.abs(mag_db + 3.0))
    ax.axhline(-3.0, color="0.5", linewidth=0.8, linestyle="--")
    ax.axvline(f[idx_3db], color="0.5", linewidth=0.8, linestyle="--")
    ax.text(f[idx_3db] * 1.15, -8, f"−3 dB @ {f[idx_3db]:.1f} Hz", fontsize=8, color="0.4")

    ax.set_xlim(1, SRATE / 2)
    ax.set_ylim(-30, 2)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "sidechain_hpf_response.png")
    plt.close(fig)
    print("  Saved: sidechain_hpf_response.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Generating plots...")
    plot_transfer_curve()
    plot_gain_reduction_transient()
    plot_envelope_step_response()
    plot_harmonic_spectrum()
    plot_sidechain_hpf_response()
    print("Done.")
