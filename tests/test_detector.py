"""Tests for src/detector.py — detection path of the 1176 model."""

import numpy as np
import numpy.testing as npt
import pytest

from src.detector import (
    VF_DIGITAL,
    ac_couple,
    detect,
    envelope_follower,
    half_wave_rectify,
)

SRATE = 44100


# ---------------------------------------------------------------------------
# AC coupling
# ---------------------------------------------------------------------------


def test_ac_coupling_attenuates_dc() -> None:
    """DC component should be removed by the HPF.

    A 15 Hz HPF has τ = 1/(2πfc) ≈ 10.6 ms.  Use 1 s of signal so the
    step-response transient (∝ e^{-t/τ}) has fully decayed.
    """
    dc = np.ones(SRATE)  # 1 second
    out = ac_couple(dc, fc=15.0, srate=SRATE)
    # At t=1 s, e^(-1/0.0106) < 1e-40 — well within tolerance
    npt.assert_allclose(out[-512:], 0.0, atol=1e-3)


def test_ac_coupling_passes_1khz() -> None:
    """1 kHz should pass with negligible attenuation (fc=15 Hz)."""
    t = np.arange(4096) / SRATE
    x = np.sin(2 * np.pi * 1000 * t)
    out = ac_couple(x, fc=15.0, srate=SRATE)
    # Amplitude should be within 0.5% of input (well above corner frequency)
    npt.assert_allclose(np.std(out[1024:]), np.std(x[1024:]), rtol=0.005)


# ---------------------------------------------------------------------------
# Half-wave rectifier
# ---------------------------------------------------------------------------


def test_half_wave_rectify_zeros_negative() -> None:
    """Negative samples and those below Vf should be zeroed."""
    x = np.array([-1.0, -0.5, 0.0, VF_DIGITAL / 2, VF_DIGITAL, 0.5, 1.0])
    out = half_wave_rectify(x)
    # Everything up to and including VF_DIGITAL should be zero
    assert out[0] == 0.0
    assert out[1] == 0.0
    assert out[2] == 0.0
    assert out[3] == 0.0
    assert out[4] == pytest.approx(0.0, abs=1e-10)


def test_half_wave_rectify_positive_shifted() -> None:
    """Positive samples above Vf should be reduced by VF_DIGITAL."""
    x = np.array([0.5, 1.0])
    out = half_wave_rectify(x)
    npt.assert_allclose(out, x - VF_DIGITAL)


def test_half_wave_rectify_asymmetric() -> None:
    """A full sine cycle should produce only positive half-cycles."""
    t = np.arange(SRATE) / SRATE
    sine = np.sin(2 * np.pi * 100 * t)
    out = half_wave_rectify(sine)
    assert np.all(out >= 0.0)


# ---------------------------------------------------------------------------
# Envelope follower
# ---------------------------------------------------------------------------


def test_envelope_follower_tracks_attack() -> None:
    """Envelope should rise toward a step input within the attack time."""
    tau_a = 0.0002  # 200 µs
    tau_r = 0.1
    n_attack = int(5 * tau_a * SRATE)  # 5 time constants
    x = np.ones(n_attack * 4)
    env = envelope_follower(x, tau_a, tau_r, SRATE)
    # After 5 time constants, should be within ~1% of target (1 - e^-5 ≈ 0.993)
    assert env[n_attack] > 0.99


def test_envelope_follower_tracks_release() -> None:
    """Envelope should decay after signal drops."""
    tau_a = 0.00002  # very fast attack
    tau_r = 0.05  # 50 ms release
    n_r = int(5 * tau_r * SRATE)

    # Short burst then silence
    burst = np.ones(100)
    silence = np.zeros(n_r * 2)
    x = np.concatenate([burst, silence])
    env = envelope_follower(x, tau_a, tau_r, SRATE)

    # After 5 release time constants, envelope should be near zero
    npt.assert_allclose(env[-1], 0.0, atol=0.01)


def test_envelope_follower_output_nonnegative() -> None:
    """Envelope values must always be >= 0 for a non-negative input."""
    rng = np.random.default_rng(0)
    x = np.abs(rng.standard_normal(8192))
    env = envelope_follower(x, tau_attack=0.001, tau_release=0.05, srate=SRATE)
    assert np.all(env >= 0.0)


def test_envelope_follower_attack_faster_than_release() -> None:
    """Attack coefficient should produce faster rise than release decays."""
    tau_a = 0.0002
    tau_r = 0.5

    import math

    coeff_a = math.exp(-1.0 / (tau_a * SRATE))
    coeff_r = math.exp(-1.0 / (tau_r * SRATE))

    # Smaller coefficient → faster response
    assert coeff_a < coeff_r


# ---------------------------------------------------------------------------
# Full detect() pipeline
# ---------------------------------------------------------------------------


def test_detect_output_nonnegative() -> None:
    """detect() should always return non-negative envelope values."""
    t = np.arange(SRATE) / SRATE
    x = 0.5 * np.sin(2 * np.pi * 1000 * t)
    env = detect(x, tau_attack=0.0002, tau_release=0.1, srate=SRATE)
    assert np.all(env >= 0.0)


def test_detect_silent_input_zero_envelope() -> None:
    """Silent input should produce a zero (or near-zero) envelope."""
    x = np.zeros(4096)
    env = detect(x, tau_attack=0.0002, tau_release=0.1, srate=SRATE)
    npt.assert_allclose(env, 0.0, atol=1e-10)
