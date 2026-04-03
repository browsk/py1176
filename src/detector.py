"""Detection path for the UA 1176 FET compressor.

Signal path:
    AC-coupled input (1st-order HPF) → half-wave rectifier → RC envelope follower

Voltage scaling reference:
    0 dBFS = +24 dBu = 17.38 V_peak
    Diode forward voltage Vf = 0.6 V  →  0.0345 in normalised units
"""

import numpy as np
from scipy import signal


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

V_PER_FS: float = 17.38  # normalised full-scale → volts (peak)
VF_DIODE: float = 0.6  # diode forward voltage, volts
VF_DIGITAL: float = VF_DIODE / V_PER_FS  # ≈ 0.0345, normalised units


# ---------------------------------------------------------------------------
# AC coupling
# ---------------------------------------------------------------------------


def ac_coupling_coeffs(fc: float, srate: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute biquad coefficients for the sidechain AC-coupling HPF.

    The 1176 sidechain is AC-coupled, attenuating sub-bass before detection.
    Modelled as a 1st-order Butterworth HPF.

    Args:
        fc: High-pass corner frequency in Hz. Typical value: 10–20 Hz.
        srate: Sample rate in Hz.

    Returns:
        Tuple (b, a) of filter coefficient arrays suitable for
        ``scipy.signal.lfilter`` or ``scipy.signal.sosfilt``.
    
    Raises:
        ValueError: If fc is not positive or srate is not positive.
    """
    if fc <= 0:
        raise ValueError(f"Corner frequency must be positive, got {fc}")
    if srate <= 0:
        raise ValueError(f"Sample rate must be positive, got {srate}")
    
    b, a = signal.butter(1, fc / (srate / 2.0), btype="high")
    return b, a


def ac_couple(x: np.ndarray, fc: float, srate: float) -> np.ndarray:
    """Apply AC-coupling HPF to a signal array.

    Args:
        x: Input signal, normalised (±1.0 = 0 dBFS).
        fc: Corner frequency in Hz.
        srate: Sample rate in Hz.

    Returns:
        High-pass filtered signal, same shape as *x*.
    """
    b, a = ac_coupling_coeffs(fc, srate)
    return signal.lfilter(b, a, x)


# ---------------------------------------------------------------------------
# Half-wave rectifier
# ---------------------------------------------------------------------------


def half_wave_rectify(x: np.ndarray) -> np.ndarray:
    """Half-wave rectification with diode forward-voltage drop.

    Only positive half-cycles drive the detector, matching the 1176 hardware.
    The diode threshold is modelled as Vf = 0.6 V in normalised units.

    Args:
        x: Input signal, normalised (±1.0 = 0 dBFS).

    Returns:
        Rectified signal; values below VF_DIGITAL are clamped to zero.
    """
    return np.where(x > VF_DIGITAL, x - VF_DIGITAL, 0.0)


# ---------------------------------------------------------------------------
# Envelope follower
# ---------------------------------------------------------------------------


def envelope_follower(
    x: np.ndarray,
    tau_attack: float,
    tau_release: float,
    srate: float,
) -> np.ndarray:
    """Exponential RC peak detector / envelope follower.

    Implements the 1176 sidechain RC detector with separate attack and release
    time constants. Both coefficients are computed as:

        coeff = exp(-1 / (tau * srate))

    which corresponds to a discrete-time first-order IIR with the pole at
    ``coeff``.  This is the standard bilinear-transform-free exponential RC
    approximation used in compressor literature.

    Args:
        x: Input signal (should be rectified — negative values track release).
        tau_attack: Attack time constant in seconds.
            Hardware range: ~20 µs to ~800 µs.
        tau_release: Release time constant in seconds.
            Hardware range: ~50 ms to ~1100 ms.
        srate: Sample rate in Hz.

    Returns:
        Envelope signal, same shape as *x*.
    
    Raises:
        ValueError: If any time constant is not positive or srate is not positive.
        TypeError: If x is not a numpy array.
    """
    # Input validation
    if not isinstance(x, np.ndarray):
        raise TypeError(f"x must be a numpy array, got {type(x)}")
    if tau_attack <= 0:
        raise ValueError(f"Attack time constant must be positive, got {tau_attack}")
    if tau_release <= 0:
        raise ValueError(f"Release time constant must be positive, got {tau_release}")
    if srate <= 0:
        raise ValueError(f"Sample rate must be positive, got {srate}")
    
    coeff_a = np.exp(-1.0 / (tau_attack * srate))
    coeff_r = np.exp(-1.0 / (tau_release * srate))

    env = np.zeros(len(x), dtype=np.float64)
    state: float = 0.0

    for i, xi in enumerate(x):
        if xi > state:
            state = xi + (state - xi) * coeff_a
        else:
            state = xi + (state - xi) * coeff_r
        env[i] = state

    return env


# ---------------------------------------------------------------------------
# Combined detector
# ---------------------------------------------------------------------------


def detect(
    x: np.ndarray,
    tau_attack: float,
    tau_release: float,
    srate: float,
    hpf_fc: float = 15.0,
) -> np.ndarray:
    """Full 1176 detection path: HPF → half-wave rectify → envelope follow.

    Args:
        x: Input signal, normalised (±1.0 = 0 dBFS).
        tau_attack: Attack time constant in seconds.
        tau_release: Release time constant in seconds.
        srate: Sample rate in Hz.
        hpf_fc: AC-coupling corner frequency in Hz. Defaults to 15 Hz.

    Returns:
        Envelope signal in normalised linear units, same shape as *x*.
    """
    coupled = ac_couple(x, hpf_fc, srate)
    rectified = half_wave_rectify(coupled)
    return envelope_follower(rectified, tau_attack, tau_release, srate)
