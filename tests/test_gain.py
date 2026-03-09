"""Tests for src/gain.py — gain computation of the 1176 model."""

import numpy as np
import numpy.testing as npt
import pytest

from src.gain import (
    compute_gain_db,
    compute_gain_db_all_buttons,
    gain_linear,
    gain_reduction_db,
)

SRATE = 44100


# ---------------------------------------------------------------------------
# compute_gain_db — scalar hard-knee
# ---------------------------------------------------------------------------


def test_no_gain_reduction_below_threshold() -> None:
    """Signal below threshold should produce zero gain reduction."""
    assert compute_gain_db(-30.0, threshold_db=-20.0, ratio=4) == 0.0
    assert compute_gain_db(-20.0, threshold_db=-20.0, ratio=4) == 0.0


def test_gain_reduction_4to1() -> None:
    """4:1 ratio: 8 dB over threshold → 6 dB gain reduction."""
    # GR = over * (1 - 1/ratio) = 8 * (1 - 0.25) = 6.0 dB
    gr = compute_gain_db(-12.0, threshold_db=-20.0, ratio=4)
    assert gr == pytest.approx(6.0, rel=1e-6)


def test_gain_reduction_8to1() -> None:
    """8:1 ratio: 8 dB over threshold → 7 dB gain reduction."""
    gr = compute_gain_db(-12.0, threshold_db=-20.0, ratio=8)
    assert gr == pytest.approx(7.0, rel=1e-6)


def test_gain_reduction_20to1() -> None:
    """20:1 ratio: 10 dB over threshold → 9.5 dB gain reduction."""
    gr = compute_gain_db(-10.0, threshold_db=-20.0, ratio=20)
    assert gr == pytest.approx(9.5, rel=1e-6)


def test_gain_reduction_scales_linearly_with_overdrive() -> None:
    """Gain reduction should scale linearly with overdrive for a given ratio."""
    ratio = 4
    threshold = -20.0
    gr_4 = compute_gain_db(threshold + 4, threshold, ratio)
    gr_8 = compute_gain_db(threshold + 8, threshold, ratio)
    assert gr_8 == pytest.approx(2 * gr_4, rel=1e-6)


# ---------------------------------------------------------------------------
# compute_gain_db_all_buttons
# ---------------------------------------------------------------------------


def test_all_buttons_in_zero_below_threshold() -> None:
    """All-buttons-in mode: no gain reduction below threshold."""
    assert compute_gain_db_all_buttons(-30.0, threshold_db=-20.0) == 0.0


def test_all_buttons_in_reversal_at_high_overdrive() -> None:
    """At high overdrive the quadratic term should dominate, giving gain increase."""
    # With _ABI_K=0.35 and _ABI_RATIO=12, reversal occurs around:
    # linear_term = over*(1 - 1/12)  =>  _ABI_K * over^2 > linear_term
    # 0.35 * over > (1 - 1/12) = 0.917  =>  over > 2.62 dB
    # At 20 dB over: linear = 18.33, quad = 140 → strongly negative
    gr = compute_gain_db_all_buttons(0.0, threshold_db=-20.0)  # 20 dB over
    assert gr < 0.0


def test_all_buttons_in_small_overdrive_positive_gr() -> None:
    """At small overdrive, all-buttons-in should still reduce gain."""
    # 1 dB over threshold: linear ≈ 0.917, quad = 0.35 → gr ≈ 0.567 > 0
    gr = compute_gain_db_all_buttons(-19.0, threshold_db=-20.0)
    assert gr > 0.0


# ---------------------------------------------------------------------------
# gain_reduction_db — vectorised
# ---------------------------------------------------------------------------


def test_gain_reduction_db_shape() -> None:
    """Output shape should match input envelope shape."""
    env = np.ones(1024) * 0.3
    gr = gain_reduction_db(env, threshold_db=-20.0, ratio=4)
    assert gr.shape == (1024,)


def test_gain_reduction_db_zero_for_silence() -> None:
    """Zero envelope should produce zero gain reduction."""
    env = np.zeros(512)
    gr = gain_reduction_db(env, threshold_db=-20.0, ratio=4)
    npt.assert_allclose(gr, 0.0, atol=1e-6)


def test_gain_reduction_db_matches_scalar() -> None:
    """Vectorised result should match scalar computation sample-by-sample."""
    rng = np.random.default_rng(42)
    env_lin = rng.uniform(0.01, 1.0, size=100)
    threshold_db = -20.0
    ratio = 8

    gr_vec = gain_reduction_db(env_lin, threshold_db, ratio)

    for i, e in enumerate(env_lin):
        e_db = 20.0 * np.log10(e)
        expected = compute_gain_db(e_db, threshold_db, ratio)
        assert gr_vec[i] == pytest.approx(expected, abs=1e-9)


# ---------------------------------------------------------------------------
# gain_linear
# ---------------------------------------------------------------------------


def test_gain_linear_unity_below_threshold() -> None:
    """Below threshold, linear gain should be 1.0 (unity)."""
    env = np.full(64, 0.01)  # very low level, well below any threshold
    gl = gain_linear(env, threshold_db=-20.0, ratio=4)
    npt.assert_allclose(gl, 1.0, atol=1e-6)


def test_gain_linear_reduces_above_threshold() -> None:
    """Above threshold, linear gain should be less than 1.0."""
    # 0 dBFS = -0 dBFS; threshold at -20 dBFS → 20 dB over
    env = np.ones(64)  # 0 dBFS
    gl = gain_linear(env, threshold_db=-20.0, ratio=4)
    assert np.all(gl < 1.0)


def test_gain_linear_all_buttons_in_can_exceed_unity() -> None:
    """All-buttons-in mode at high levels should allow gain > 1.0."""
    env = np.ones(64)  # 0 dBFS — 20 dB over a -20 dBFS threshold
    gl = gain_linear(env, threshold_db=-20.0, ratio=0, all_buttons_in=True)
    assert np.any(gl > 1.0)
