"""Tests for src/fet.py — FET nonlinearity and gain reduction."""

import numpy as np
import numpy.testing as npt
import pytest

from src.fet import apply_gain_and_nonlinearity, fet_nonlinearity


# ---------------------------------------------------------------------------
# fet_nonlinearity
# ---------------------------------------------------------------------------

def test_fet_nonlinearity_no_distortion_at_unity() -> None:
    """At unity gain (gr_linear=1.0), should add no distortion."""
    x = np.array([0.1, 0.5, -0.3, 0.8])
    result = fet_nonlinearity(x, gr_linear=1.0)
    npt.assert_array_equal(result, x)


def test_fet_nonlinearity_full_distortion_at_zero_gain() -> None:
    """At full gain reduction (gr_linear=0.0), should add maximum distortion."""
    x = np.array([0.5, -0.5])
    result = fet_nonlinearity(x, gr_linear=0.0)
    # Should be x + (k2*x² + k3*x³) with default coefficients
    expected = x + (0.02 * x**2 + 0.005 * x**3)
    npt.assert_allclose(result, expected, rtol=1e-10)


def test_fet_nonlinearity_scalar_gain_reduction() -> None:
    """Should work with scalar gain reduction value."""
    x = np.array([0.1, 0.3, 0.7])
    result = fet_nonlinearity(x, gr_linear=0.5)
    expected = x + 0.5 * (0.02 * x**2 + 0.005 * x**3)
    npt.assert_allclose(result, expected, rtol=1e-10)


def test_fet_nonlinearity_array_gain_reduction() -> None:
    """Should work with array of gain reduction values."""
    x = np.array([0.2, 0.4, 0.6])
    gr_linear = np.array([1.0, 0.5, 0.0])  # Different gain reduction per sample
    result = fet_nonlinearity(x, gr_linear=gr_linear)
    
    # Manual calculation for verification
    expected = np.zeros_like(x)
    for i in range(len(x)):
        depth = 1.0 - gr_linear[i]
        expected[i] = x[i] + depth * (0.02 * x[i]**2 + 0.005 * x[i]**3)
    
    npt.assert_allclose(result, expected, rtol=1e-10)


def test_fet_nonlinearity_custom_coefficients() -> None:
    """Should use custom harmonic coefficients when provided."""
    x = np.array([0.5])
    result = fet_nonlinearity(x, gr_linear=0.0, k2=0.1, k3=0.01)
    expected = x + (0.1 * x**2 + 0.01 * x**3)
    npt.assert_allclose(result, expected, rtol=1e-10)


def test_fet_nonlinearity_preserves_shape() -> None:
    """Output shape should match input shape."""
    x = np.random.random(1024)
    result = fet_nonlinearity(x, gr_linear=0.7)
    assert result.shape == x.shape


# ---------------------------------------------------------------------------
# apply_gain_and_nonlinearity
# ---------------------------------------------------------------------------

def test_apply_gain_and_nonlinearity_unity_gain_no_distortion() -> None:
    """With unity gain and no distortion, should return input unchanged."""
    x = np.array([0.1, 0.5, -0.3])
    gr_linear = np.ones_like(x)
    result = apply_gain_and_nonlinearity(x, gr_linear)
    npt.assert_array_equal(result, x)


def test_apply_gain_and_nonlinearity_gain_reduction_only() -> None:
    """Test gain reduction without additional distortion."""
    x = np.array([0.5, 1.0])
    gr_linear = np.array([0.5, 0.5])  # 6 dB gain reduction
    # With k2=0, k3=0, should just be x * gr_linear
    result = apply_gain_and_nonlinearity(x, gr_linear, k2=0.0, k3=0.0)
    expected = x * gr_linear
    npt.assert_allclose(result, expected, rtol=1e-10)


def test_apply_gain_and_nonlinearity_full_processing() -> None:
    """Test complete processing: gain reduction + distortion."""
    x = np.array([0.8])
    gr_linear = np.array([0.25])  # Significant gain reduction
    
    # Step 1: Apply gain reduction
    attenuated = x * gr_linear
    
    # Step 2: Apply distortion to attenuated signal
    depth = 1.0 - gr_linear
    expected = attenuated + depth * (0.02 * attenuated**2 + 0.005 * attenuated**3)
    
    result = apply_gain_and_nonlinearity(x, gr_linear)
    npt.assert_allclose(result, expected, rtol=1e-10)


def test_apply_gain_and_nonlinearity_preserves_shape() -> None:
    """Output shape should match input shape."""
    x = np.random.random(512)
    gr_linear = np.ones_like(x) * 0.7
    result = apply_gain_and_nonlinearity(x, gr_linear)
    assert result.shape == x.shape


def test_apply_gain_and_nonlinearity_with_custom_coefficients() -> None:
    """Should use custom harmonic coefficients."""
    x = np.array([0.6])
    gr_linear = np.array([0.3])
    result = apply_gain_and_nonlinearity(x, gr_linear, k2=0.05, k3=0.01)
    
    attenuated = x * gr_linear
    depth = 1.0 - gr_linear
    expected = attenuated + depth * (0.05 * attenuated**2 + 0.01 * attenuated**3)
    
    npt.assert_allclose(result, expected, rtol=1e-10)


# ---------------------------------------------------------------------------
# Edge cases and error handling
# ---------------------------------------------------------------------------

def test_fet_nonlinearity_handles_zero_input() -> None:
    """Should handle zero input without issues."""
    x = np.array([0.0])
    result = fet_nonlinearity(x, gr_linear=0.0)
    assert result[0] == 0.0


def test_fet_nonlinearity_handles_negative_values() -> None:
    """Should handle negative input values correctly."""
    x = np.array([-0.5, -0.8])
    result = fet_nonlinearity(x, gr_linear=0.5)
    # Negative values should produce negative results with added distortion
    assert np.all(result < 0)


def test_apply_gain_and_nonlinearity_handles_extreme_gain_reduction() -> None:
    """Should handle extreme gain reduction (near zero)."""
    x = np.array([1.0])
    gr_linear = np.array([0.001])  # Almost complete gain reduction
    result = apply_gain_and_nonlinearity(x, gr_linear)
    # Result should be very small
    assert abs(result[0]) < 0.01