"""Tests for src/output.py — output amplifier saturation."""

import numpy as np
import numpy.testing as npt
import pytest

from src.output import output_gain_db, output_saturation


# ---------------------------------------------------------------------------
# output_saturation
# ---------------------------------------------------------------------------

def test_output_saturation_unity_gain_for_small_signals() -> None:
    """Small signals should pass through with approximately unity gain."""
    x = np.array([0.01, -0.01, 0.05])
    result = output_saturation(x, clip=0.95)
    # tanh(x/clip) * clip is not exactly x for small values due to floating point
    # but should be very close (within 0.1%)
    npt.assert_allclose(result, x, rtol=1e-3)


def test_output_saturation_soft_clipping() -> None:
    """Signals near clip level should be soft-limited."""
    x = np.array([0.9, 1.0, 1.5])  # Values around and above clip level
    result = output_saturation(x, clip=0.95)
    
    # Check that output doesn't exceed clip level
    assert np.all(result <= 0.95)
    
    # Check that values above clip are compressed
    assert result[2] < x[2]  # 1.5 should be compressed


def test_output_saturation_preserves_shape() -> None:
    """Output shape should match input shape."""
    x = np.random.random(1024) * 2.0 - 1.0  # Random signals in [-1, 1]
    result = output_saturation(x, clip=0.95)
    assert result.shape == x.shape


def test_output_saturation_symmetrical_for_positive_negative() -> None:
    """Saturation should be symmetrical for positive and negative signals."""
    x_pos = np.array([0.9, 1.0, 1.2])
    x_neg = np.array([-0.9, -1.0, -1.2])
    
    result_pos = output_saturation(x_pos, clip=0.95)
    result_neg = output_saturation(x_neg, clip=0.95)
    
    # Results should be negatives of each other
    npt.assert_allclose(result_neg, -result_pos, rtol=1e-10)


def test_output_saturation_different_clip_levels() -> None:
    """Should work with different clip level values."""
    x = np.array([1.0])
    
    result_09 = output_saturation(x, clip=0.9)
    result_095 = output_saturation(x, clip=0.95)
    result_099 = output_saturation(x, clip=0.99)
    
    # Higher clip levels should allow higher output
    assert result_09 < result_095 < result_099
    
    # All should be less than or equal to their respective clip levels
    assert result_09 <= 0.9
    assert result_095 <= 0.95
    assert result_099 <= 0.99


def test_output_saturation_zero_input() -> None:
    """Zero input should produce zero output."""
    x = np.array([0.0])
    result = output_saturation(x, clip=0.95)
    assert result[0] == 0.0


def test_output_saturation_very_large_input() -> None:
    """Very large inputs should saturate to clip level."""
    x = np.array([10.0, -10.0])
    result = output_saturation(x, clip=0.95)
    
    # Should be very close to ±clip level (within floating point precision)
    assert abs(result[0] - 0.95) < 1e-8
    assert abs(result[1] + 0.95) < 1e-8


# ---------------------------------------------------------------------------
# output_gain_db
# ---------------------------------------------------------------------------

def test_output_gain_db_default_value() -> None:
    """Default 40 dB should return correct linear gain."""
    result = output_gain_db()
    expected = 10.0 ** (40.0 / 20.0)  # 100.0
    assert result == expected


def test_output_gain_db_custom_value() -> None:
    """Should compute correct linear gain for custom dB value."""
    result = output_gain_db(gain_db=3.0)
    expected = 10.0 ** (3.0 / 20.0)
    assert result == pytest.approx(expected, rel=1e-10)


def test_output_gain_db_zero_db() -> None:
    """0 dB should return unity gain (1.0)."""
    result = output_gain_db(gain_db=0.0)
    assert result == 1.0


def test_output_gain_db_negative_db() -> None:
    """Negative dB values should return gain < 1.0."""
    result = output_gain_db(gain_db=-6.0)
    expected = 10.0 ** (-6.0 / 20.0)  # 0.5
    assert result == expected


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_output_saturation_invalid_clip_value() -> None:
    """Should raise ValueError for non-positive clip values."""
    x = np.array([0.5])
    
    with pytest.raises(ValueError, match="clip must be > 0"):
        output_saturation(x, clip=0.0)
    
    with pytest.raises(ValueError, match="clip must be > 0"):
        output_saturation(x, clip=-1.0)


def test_output_saturation_handles_nan_input() -> None:
    """Should handle NaN input gracefully."""
    x = np.array([0.5, np.nan, 0.8])
    result = output_saturation(x, clip=0.95)
    
    # NaN should propagate through
    assert np.isnan(result[1])
    # Other values should be processed normally
    assert not np.isnan(result[0])
    assert not np.isnan(result[2])


def test_output_saturation_handles_inf_input() -> None:
    """Should handle infinite input gracefully."""
    x = np.array([0.5, np.inf, -np.inf])
    result = output_saturation(x, clip=0.95)
    
    # Infinity should saturate to clip level
    assert result[1] == pytest.approx(0.95)
    assert result[2] == pytest.approx(-0.95)