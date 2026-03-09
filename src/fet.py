"""FET gain reduction and nonlinearity model for the UA 1176.

Models the 2N3819 N-channel JFET operating in its triode (linear) region.

In the triode region the JFET acts as a voltage-controlled resistor.  The
drain current contains 2nd and 3rd harmonic components whose amplitudes are
proportional to the ratio of the signal swing to the device's pinch-off
voltage.  As gain reduction depth increases, the signal swing across the FET
increases, raising THD.

Harmonic model:
    y = x + depth * (k2 * x² + k3 * x³)

where depth = 1 - gr_linear (0 at unity gain, 1 at full gain reduction).

Default coefficients k2=0.02, k3=0.005 are empirically representative of
the 2N3819 at typical 1176 operating points.  Even-order (k2) distortion
dominates, producing mainly 2nd harmonics — consistent with single-ended FET
behaviour.
"""

import numpy as np


def fet_nonlinearity(
    x: np.ndarray,
    gr_linear: np.ndarray | float,
    k2: float = 0.02,
    k3: float = 0.005,
) -> np.ndarray:
    """Apply FET triode-region nonlinearity to a signal.

    Args:
        x: Input signal, normalised (±1.0 = 0 dBFS).
        gr_linear: Current gain reduction as a linear factor (0.0–1.0).
            0.0 means full gain reduction; 1.0 means unity (no compression).
            Can be a scalar or an array matching the length of *x*.
        k2: Second-order harmonic coefficient. Defaults to 0.02.
        k3: Third-order harmonic coefficient. Defaults to 0.005.

    Returns:
        Signal with harmonic distortion added, same shape as *x*.
    """
    depth = 1.0 - np.asarray(gr_linear, dtype=np.float64)
    return x + depth * (k2 * x**2 + k3 * x**3)


def apply_gain_and_nonlinearity(
    x: np.ndarray,
    gr_linear: np.ndarray,
    k2: float = 0.02,
    k3: float = 0.005,
) -> np.ndarray:
    """Apply gain reduction then FET nonlinearity.

    The signal is first attenuated by the gain multiplier, then the harmonic
    distortion is added.  Distortion is modelled *after* gain reduction because
    the signal swing at the FET drain node is the attenuated signal.

    Args:
        x: Input signal, normalised (±1.0 = 0 dBFS).
        gr_linear: Linear gain multiplier array, same length as *x*.
            Values < 1.0 represent gain reduction; 1.0 = unity.
        k2: Second-order harmonic coefficient.
        k3: Third-order harmonic coefficient.

    Returns:
        Gain-reduced and distorted signal, same shape as *x*.
    """
    attenuated = x * gr_linear
    return fet_nonlinearity(attenuated, gr_linear, k2=k2, k3=k3)
