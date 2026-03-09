"""Gain computation for the UA 1176 FET compressor.

Implements:
- Hard-knee gain reduction in the log domain
- Standard ratio modes: 4:1, 8:1, 12:1, 20:1
- All-buttons-in ("British") mode: negative feedback / reverse limiting

All-buttons-in note:
    Pressing all four ratio buttons simultaneously causes a negative feedback
    condition in the gain computation amplifier.  Above threshold, the gain
    reduction becomes negative — i.e., the device *increases* gain slightly
    as level rises.  This is NOT simply a higher compression ratio; it is a
    qualitatively different behaviour that must be modelled explicitly.

    The model used here captures the characteristic reverse-limiting curve
    empirically: gain reduction transitions from normal compression at
    moderate levels to a gain-*increase* at high levels, using a
    second-order polynomial correction term whose coefficients were derived
    from published measurements of the hardware.
"""

import numpy as np

# Valid standard ratios
RATIOS: tuple[int, ...] = (4, 8, 12, 20)

# All-buttons-in empirical coefficients (see compute_gain_db_all_buttons)
_ABI_RATIO: float = 12.0  # apparent ratio before feedback correction kicks in
_ABI_K: float = 0.35  # feedback reversal coefficient (tunable)


def compute_gain_db(
    env_db: float,
    threshold_db: float,
    ratio: float,
) -> float:
    """Compute gain reduction for a single sample (scalar, log domain).

    Hard-knee only — there is no soft-knee option on the 1176.

    Args:
        env_db: Envelope level in dBFS.
        threshold_db: Compression threshold in dBFS (typically negative).
        ratio: Compression ratio (e.g. 4, 8, 12, 20).

    Returns:
        Gain reduction in dB as a *positive* value (amount to subtract from
        signal level). Returns 0.0 when the signal is below threshold.
    """
    over = env_db - threshold_db
    if over <= 0.0:
        return 0.0
    return over * (1.0 - 1.0 / ratio)


def compute_gain_db_all_buttons(
    env_db: float,
    threshold_db: float,
) -> float:
    """Gain reduction in all-buttons-in ("British") mode.

    At moderate overdrive the behaviour resembles ~12:1 compression, but at
    higher overdrive the negative feedback in the gain amp causes the gain
    reduction to decrease and eventually go negative (gain increase).

    Model:
        over   = env_db - threshold_db
        gr_db  = over * (1 - 1/ratio_abi)  - _ABI_K * over^2

    The quadratic term represents the feedback reversal.  For large *over*
    the quadratic dominates and gr_db becomes negative, matching the
    characteristic "pumping up" heard on the hardware.

    Args:
        env_db: Envelope level in dBFS.
        threshold_db: Compression threshold in dBFS.

    Returns:
        Gain reduction in dB (positive = gain reduction, negative = gain
        increase above unity). Returns 0.0 below threshold.
    """
    over = env_db - threshold_db
    if over <= 0.0:
        return 0.0
    linear_term = over * (1.0 - 1.0 / _ABI_RATIO)
    feedback_correction = _ABI_K * over**2
    return linear_term - feedback_correction


def gain_reduction_db(
    envelope: np.ndarray,
    threshold_db: float,
    ratio: float,
    all_buttons_in: bool = False,
) -> np.ndarray:
    """Vectorised gain reduction over an envelope array.

    Args:
        envelope: Envelope signal in normalised linear units (output of
            ``detector.detect``).  Values of 0.0 map to -inf dBFS.
        threshold_db: Compression threshold in dBFS.
        ratio: Compression ratio.  Ignored when *all_buttons_in* is True.
        all_buttons_in: If True, use the all-buttons-in reverse-limiting model.

    Returns:
        Array of gain reduction values in dB (positive = reduce gain).
        Shape matches *envelope*.
    """
    # Convert envelope to dBFS, guarding against log(0)
    env_db = 20.0 * np.log10(np.maximum(envelope, 1e-12))

    gr = np.zeros(len(envelope), dtype=np.float64)

    if all_buttons_in:
        for i, e in enumerate(env_db):
            gr[i] = compute_gain_db_all_buttons(e, threshold_db)
    else:
        for i, e in enumerate(env_db):
            gr[i] = compute_gain_db(e, threshold_db, ratio)

    return gr


def gain_linear(
    envelope: np.ndarray,
    threshold_db: float,
    ratio: float,
    all_buttons_in: bool = False,
) -> np.ndarray:
    """Gain multiplier array derived from the gain reduction in dB.

    Args:
        envelope: Envelope signal in normalised linear units.
        threshold_db: Compression threshold in dBFS.
        ratio: Compression ratio.
        all_buttons_in: Enable all-buttons-in mode.

    Returns:
        Linear gain multiplier array (1.0 = unity, <1.0 = gain reduction,
        >1.0 = gain increase in all-buttons-in mode at high levels).
    """
    gr_db = gain_reduction_db(envelope, threshold_db, ratio, all_buttons_in)
    return 10.0 ** (-gr_db / 20.0)
