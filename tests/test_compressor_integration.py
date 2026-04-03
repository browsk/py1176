"""Integration tests for the full 1176 compressor signal chain."""

import numpy as np
import numpy.testing as npt
import pytest

from src.compressor import Compressor1176


SRATE = 44100


def test_compressor_process_basic_functionality() -> None:
    """Basic test that compressor processes signal without errors."""
    comp = Compressor1176(srate=SRATE)
    
    # Create a simple sine wave
    t = np.arange(0, 0.1, 1.0 / SRATE)  # 100 ms
    x = 0.5 * np.sin(2 * np.pi * 1000 * t)
    
    # Process through compressor
    y = comp.process(x)
    
    # Output should have same shape as input
    assert y.shape == x.shape
    
    # Output should be within valid range (after saturation)
    assert np.all(y <= comp.output_clip)
    assert np.all(y >= -comp.output_clip)


def test_compressor_gain_reduction_below_threshold() -> None:
    """Signal below threshold should have minimal gain reduction."""
    comp = Compressor1176(threshold_db=-30.0, ratio=4, srate=SRATE)
    
    # Create signal well below threshold (-40 dBFS)
    t = np.arange(0, 0.1, 1.0 / SRATE)
    x = 0.01 * np.sin(2 * np.pi * 1000 * t)  # -40 dBFS
    
    gr_db = comp.gain_reduction(x)
    
    # Should have minimal gain reduction
    assert np.all(gr_db < 0.1)  # Less than 0.1 dB gain reduction


def test_compressor_gain_reduction_above_threshold() -> None:
    """Signal above threshold should show significant gain reduction."""
    comp = Compressor1176(threshold_db=-20.0, ratio=4, srate=SRATE)
    
    # Create signal above threshold (-10 dBFS)
    t = np.arange(0, 0.1, 1.0 / SRATE)
    x = 0.3 * np.sin(2 * np.pi * 1000 * t)  # ~-10 dBFS
    
    gr_db = comp.gain_reduction(x)
    
    # Should show significant gain reduction
    assert np.any(gr_db > 5.0)  # More than 5 dB gain reduction at peaks


def test_compressor_makeup_gain_boosts_output() -> None:
    """Make-up gain should boost output level."""
    comp_no_makeup = Compressor1176(threshold_db=-20.0, makeup_db=0.0, srate=SRATE)
    comp_with_makeup = Compressor1176(threshold_db=-20.0, makeup_db=10.0, srate=SRATE)
    
    # Create a signal that will be compressed
    t = np.arange(0, 0.1, 1.0 / SRATE)
    x = 0.5 * np.sin(2 * np.pi * 1000 * t)
    
    y_no_makeup = comp_no_makeup.process(x)
    y_with_makeup = comp_with_makeup.process(x)
    
    # Make-up gain should increase RMS level
    rms_no_makeup = np.sqrt(np.mean(y_no_makeup**2))
    rms_with_makeup = np.sqrt(np.mean(y_with_makeup**2))
    
    assert rms_with_makeup > rms_no_makeup


def test_compressor_all_buttons_in_mode() -> None:
    """All-buttons-in mode should produce different behavior."""
    comp_normal = Compressor1176(ratio=12, srate=SRATE)
    comp_abi = Compressor1176(ratio=0, srate=SRATE)  # ratio=0 activates ABI mode
    
    # Create a strong signal to trigger reverse limiting
    t = np.arange(0, 0.1, 1.0 / SRATE)
    x = 0.8 * np.sin(2 * np.pi * 1000 * t)  # Close to 0 dBFS
    
    gr_normal = comp_normal.gain_reduction(x)
    gr_abi = comp_abi.gain_reduction(x)
    
    # ABI mode should show different gain reduction pattern
    assert not np.allclose(gr_normal, gr_abi)


def test_compressor_different_ratios() -> None:
    """Different ratios should produce different compression characteristics."""
    ratios = [4, 8, 12, 20]
    results = []
    
    # Create a signal that will be compressed
    t = np.arange(0, 0.1, 1.0 / SRATE)
    x = 0.6 * np.sin(2 * np.pi * 1000 * t)
    
    for ratio in ratios:
        comp = Compressor1176(ratio=ratio, threshold_db=-20.0, srate=SRATE)
        gr = comp.gain_reduction(x)
        results.append(gr)
    
    # Different ratios should produce different gain reduction
    for i in range(len(ratios) - 1):
        assert not np.allclose(results[i], results[i + 1])


def test_compressor_attack_release_times() -> None:
    """Different attack/release times should affect envelope tracking."""
    # Fast attack, slow release
    comp_fast = Compressor1176(
        tau_attack=0.0001, tau_release=0.5, threshold_db=-20.0, srate=SRATE
    )
    
    # Slow attack, fast release  
    comp_slow = Compressor1176(
        tau_attack=0.001, tau_release=0.05, threshold_db=-20.0, srate=SRATE
    )
    
    # Create a transient signal (short burst)
    t = np.arange(0, 0.2, 1.0 / SRATE)
    x = np.zeros_like(t)
    burst_start = int(0.05 * SRATE)
    burst_end = int(0.06 * SRATE)
    x[burst_start:burst_end] = 0.7  # Short burst at -3 dBFS
    
    gr_fast = comp_fast.gain_reduction(x)
    gr_slow = comp_slow.gain_reduction(x)
    
    # Different timing should produce different gain reduction envelopes
    assert not np.allclose(gr_fast, gr_slow)


def test_compressor_preserves_signal_shape() -> None:
    """Compressor should preserve basic signal characteristics."""
    comp = Compressor1176(threshold_db=-30.0, srate=SRATE)  # Minimal compression
    
    t = np.arange(0, 0.1, 1.0 / SRATE)
    x = np.sin(2 * np.pi * 1000 * t)
    
    y = comp.process(x)
    
    # Should still be periodic with same fundamental frequency
    # Check that zero crossings are preserved (basic waveform shape)
    x_zero_crossings = np.where(np.diff(np.sign(x)))[0]
    y_zero_crossings = np.where(np.diff(np.sign(y)))[0]
    
    assert len(x_zero_crossings) > 0
    assert len(y_zero_crossings) > 0
    
    # Should have similar number of zero crossings (same frequency)
    assert abs(len(x_zero_crossings) - len(y_zero_crossings)) <= 2


def test_compressor_handles_silence() -> None:
    """Compressor should handle silence without issues."""
    comp = Compressor1176(srate=SRATE)
    
    x = np.zeros(1024)
    y = comp.process(x)
    
    # Output should also be silence
    assert np.all(y == 0.0)


def test_compressor_input_validation() -> None:
    """Compressor should validate input properly."""
    comp = Compressor1176(srate=SRATE)
    
    # Test non-array input
    with pytest.raises(TypeError, match="Input must be a numpy array"):
        comp.process([0.1, 0.2, 0.3])  # Python list
    
    # Test NaN input
    x_nan = np.array([0.1, np.nan, 0.3])
    with pytest.raises(ValueError, match="Input contains NaN values"):
        comp.process(x_nan)
    
    # Test infinite input
    x_inf = np.array([0.1, np.inf, 0.3])
    with pytest.raises(ValueError, match="Input contains infinite values"):
        comp.process(x_inf)
    
    # Test multi-dimensional input
    x_2d = np.array([[0.1, 0.2], [0.3, 0.4]])
    with pytest.raises(ValueError, match="Input must be 1D array"):
        comp.process(x_2d)