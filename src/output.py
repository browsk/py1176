"""Output amplifier saturation model for the UA 1176.

The 1176 output stage is a Class A discrete transistor amplifier with
approximately 40 dB of fixed gain.  At high signal levels it exhibits
soft-clipping behaviour.

The tanh model provides the correct odd-order harmonic signature expected
from a differential Class A stage:

    y = tanh(x / clip) * clip

This preserves the slope at the origin (unity gain for small signals) and
soft-limits the output to ±clip asymptotically.

The ``clip`` parameter maps to the headroom point in normalised units.
The hardware clips at approximately +24 dBu (= 1.0 normalised), so the
default clip value of 0.95 models a slight soft-limiting below full scale.
"""

import numpy as np


def output_saturation(x: np.ndarray, clip: float = 0.95) -> np.ndarray:
    """Apply output amplifier soft-clipping saturation.

    Args:
        x: Input signal, normalised (±1.0 = 0 dBFS).
        clip: Saturation knee level in normalised units.  The signal is
            mapped through ``tanh(x / clip) * clip``, so the small-signal
            gain is unity and the output asymptotes to ±clip.
            Defaults to 0.95.

    Returns:
        Saturated output signal, same shape as *x*.

    Raises:
        ValueError: If *clip* is not strictly positive.
    """
    if clip <= 0.0:
        raise ValueError(f"clip must be > 0, got {clip}")
    return np.tanh(x / clip) * clip


def output_gain_db(gain_db: float = 40.0) -> float:
    """Return the linear gain multiplier for the fixed output amp gain.

    The 1176 output amplifier provides ~40 dB of fixed gain.  This function
    is provided for completeness; in the signal chain model the output level
    is managed by the make-up gain control rather than modelling the full
    40 dB internal gain (which would require representing the internal
    operating levels explicitly).

    Args:
        gain_db: Fixed output amp gain in dB. Defaults to 40.0.

    Returns:
        Linear gain multiplier.
    """
    return 10.0 ** (gain_db / 20.0)
