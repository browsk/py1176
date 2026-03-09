# CLAUDE.md — UA1176 Python Prototype

## Project Goal

Python prototype of the Universal Audio 1176 FET compressor. The purpose is to
validate DSP algorithms and visualise their behaviour before porting to JSFX (EEL2)
for use as a Reaper plugin.

The user (Brett) has an electronics engineering degree. Use correct technical
terminology, do not simplify the math, and model hardware behaviour accurately
rather than using convenient approximations unless explicitly agreed.

---

## Environment

- OS: Windows
- Language: Python 3
- Key libraries: numpy, scipy, matplotlib
- Install packages with: pip install <package>
- Run scripts from the project root

---

## Project Structure

```
1176/
  CLAUDE.md           <- this file
  src/
    detector.py       <- level detection, envelope follower
    gain.py           <- gain computation (threshold, ratio, knee)
    fet.py            <- FET gain reduction + nonlinearity model
    output.py         <- output amp saturation model
    compressor.py     <- top-level signal chain
  tests/
    test_detector.py
    test_gain.py
  plots/
    (generated figures saved here)
  audio/
    (test audio files)
```


---

## Hardware Reference: The 1176

### Signal Path
Input transformer → FET (2N3819 N-channel JFET) → Class A output amp → Output transformer

### Voltage Scaling
Reference alignment: 0 dBFS = +24 dBu (matches 1176 clip point)

```
0 dBu   = 0.775 V_rms
+4 dBu  = 1.228 V_rms = 1.736 V_peak   (nominal operating level)
+24 dBu = 12.29 V_rms = 17.38 V_peak   (clip point = digital full scale)

V_PER_FS    = 17.38   # multiply normalised sample by this to get volts
VF_DIODE    = 0.6     # diode forward voltage in volts
VF_DIGITAL  = 0.6 / 17.38  # = 0.0345 in normalised units
NOMINAL_DIG = 0.1     # +4 dBu = -20 dBFS
```

### Detection Path
- AC-coupled input to sidechain (high-pass, attenuates sub-bass)
- Half-wave diode rectifier (Vf ≈ 0.6V) — only positive half-cycles drive the detector
- RC peak detector with separate attack and release time constants
- Attack:  ~20 µs  to ~800 µs  (pot is backwards: CW = fastest)
- Release: ~50 ms  to ~1100 ms (pot is backwards: CW = fastest)

### Envelope Follower (exponential RC — not linear ramps)
```python
import numpy as np

def envelope_follower(x, tau_attack, tau_release, srate):
    env = np.zeros_like(x)
    state = 0.0
    coeff_a = np.exp(-1.0 / (tau_attack  * srate))
    coeff_r = np.exp(-1.0 / (tau_release * srate))
    for i, xi in enumerate(x):
        if xi > state:
            state = xi + (state - xi) * coeff_a
        else:
            state = xi + (state - xi) * coeff_r
        env[i] = state
    return env
```

### Gain Computation
- Hard-knee only (no soft-knee option)
- Ratio set by feedback resistor divider (4:1, 8:1, 12:1, 20:1)
- Log-domain: compute gain reduction in dB, apply as linear multiplier

```python
def compute_gain_db(env_db, threshold_db, ratio):
    over = env_db - threshold_db
    if over <= 0:
        return 0.0
    return over * (1.0 - 1.0 / ratio)  # gain reduction in dB (positive = reduce)
```


### FET Nonlinearity
The 2N3819 JFET in its linear (triode) region produces mainly 2nd and 3rd order
harmonics. Distortion level is proportional to gain reduction depth.
Model as a weak nonlinearity applied to the signal after gain reduction:

```python
def fet_nonlinearity(x, gr_linear, k2=0.02, k3=0.005):
    # gr_linear: current gain reduction as a linear factor (0 to 1)
    # distortion increases with depth of compression
    depth = 1.0 - gr_linear
    return x + depth * (k2 * x**2 + k3 * x**3)
```

### All-Buttons-In (British) Mode
Pressing all four ratio buttons simultaneously creates a negative feedback
condition in the gain computation amp. At high input levels the gain actually
increases slightly above threshold (reverse limiting). This is an artifact, not
a designed feature. Must be explicitly modelled — it is NOT just a higher ratio.

### Output Amp Saturation
Class A discrete stage with ~40 dB fixed gain. Soft clip model:

```python
def output_saturation(x, clip=0.95):
    return np.tanh(x / clip) * clip
```

---

## Implementation Order

Build and test each stage independently before integrating:

1. `detector.py`  — AC coupling HPF + half-wave rectifier + envelope follower
2. `gain.py`      — threshold + ratio → gain reduction dB (log domain)
3. `fet.py`       — apply gain reduction + 2nd/3rd harmonic distortion
4. `output.py`    — output amp soft saturation
5. `compressor.py`— full signal chain combining all stages
6. All-buttons-in mode as a special case in `gain.py`

---

## Plotting Convention

All plots go in `plots/`. Use matplotlib. Standard test signals:
- 1 kHz sine wave at -10 dBFS (nominal operating level)
- Drum transient (or impulse) to visualise attack/release behaviour
- Swept sine to check frequency-dependent behaviour of the detector

Save figures with descriptive names, e.g. `plots/envelope_follower_drums.png`.

---

## Testing

Each module should have a corresponding test in `tests/`.
Use `assert` or `numpy.testing.assert_allclose` for numeric checks.
Run all tests with: `python -m pytest tests/`

---

## Porting Notes (JSFX)

When a Python module is validated, the equivalent JSFX goes in a `jsfx/` folder.
Key differences to remember when porting:
- EEL2 has no numpy — all loops are explicit
- All variables are global floats by default
- Use `exp()`, `log()`, `abs()` — no numpy equivalents needed
- Sample rate available as `srate` built-in
- See `C:\Users\brett\AppData\Roaming\REAPER\Effects\` for plugin install location
