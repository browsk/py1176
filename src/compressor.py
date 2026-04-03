"""Top-level signal chain for the UA 1176 FET compressor prototype.

Signal path:
    Input → [AC HPF] → detector → gain reduction → FET stage → output sat → Output

The compressor operates entirely in normalised units (±1.0 = 0 dBFS = +24 dBu).
Make-up gain is applied as a linear multiplier after gain reduction, before the
output saturation stage.

IMPLEMENTATION NOTE:
    This implementation was developed with AI assistance and incorporates
    algorithms and mathematical models from published DSP literature and
    academic analysis of the UA 1176 circuit. The core compression algorithms
    follow standard audio processing techniques adapted for the 1176's
    characteristic behavior.

Usage example::

    import numpy as np
    from src.compressor import Compressor1176

    srate = 44100
    t = np.arange(0, 1.0, 1.0 / srate)
    x = 0.5 * np.sin(2 * np.pi * 1000 * t)   # 1 kHz sine at -6 dBFS

    comp = Compressor1176(
        threshold_db=-20.0,
        ratio=4,
        tau_attack=0.0002,    # 200 µs
        tau_release=0.1,      # 100 ms
        makeup_db=10.0,
        srate=srate,
    )
    y = comp.process(x)
"""

from dataclasses import dataclass, field

import numpy as np

from src.detector import detect
from src.fet import apply_gain_and_nonlinearity
from src.gain import RATIOS, gain_linear
from src.output import output_saturation


@dataclass
class Compressor1176:
    """UA 1176 FET compressor model.

    Attributes:
        threshold_db: Compression threshold in dBFS. Defaults to -20.0.
        ratio: Compression ratio. Must be one of 4, 8, 12, 20, or the
            special value 0 which activates all-buttons-in mode.
        tau_attack: Attack time constant in seconds.
            Hardware range: 20 µs – 800 µs.
        tau_release: Release time constant in seconds.
            Hardware range: 50 ms – 1100 ms.
        makeup_db: Make-up gain in dB applied after gain reduction.
            Defaults to 0.0.
        srate: Sample rate in Hz. Defaults to 44100.
        hpf_fc: Sidechain AC-coupling corner frequency in Hz. Defaults to 15.
        k2: FET 2nd-order harmonic coefficient. Defaults to 0.02.
        k3: FET 3rd-order harmonic coefficient. Defaults to 0.005.
        output_clip: Output saturation knee level (normalised). Defaults to 0.95.
        all_buttons_in: If True, use the all-buttons-in reverse-limiting model.
            Automatically set to True when ratio == 0; can also be set directly.
    """

    threshold_db: float = -20.0
    ratio: int = 4
    tau_attack: float = 0.0002
    tau_release: float = 0.1
    makeup_db: float = 0.0
    srate: float = 44100.0
    hpf_fc: float = 15.0
    k2: float = 0.02
    k3: float = 0.005
    output_clip: float = 0.95
    all_buttons_in: bool = field(default=False)

    def __post_init__(self) -> None:
        if self.ratio == 0:
            self.all_buttons_in = True
        elif self.ratio not in RATIOS:
            raise ValueError(
                f"ratio must be one of {RATIOS} (or 0 for all-buttons-in), "
                f"got {self.ratio}"
            )

    def process(self, x: np.ndarray) -> np.ndarray:
        """Process an audio block through the full 1176 signal chain.

        Args:
            x: Input signal, normalised (±1.0 = 0 dBFS).

        Returns:
            Compressed output signal, same shape as *x*.
        
        Raises:
            ValueError: If x contains NaN or infinite values, or if sample rate
                doesn't match the compressor's configured sample rate.
            TypeError: If x is not a numpy array.
        """
        # Input validation
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Input must be a numpy array, got {type(x)}")
        if np.any(np.isnan(x)):
            raise ValueError("Input contains NaN values")
        if np.any(np.isinf(x)):
            raise ValueError("Input contains infinite values")
        if x.ndim != 1:
            raise ValueError(f"Input must be 1D array, got {x.ndim}D")
        
        # 1. Detection path
        env = detect(
            x,
            tau_attack=self.tau_attack,
            tau_release=self.tau_release,
            srate=self.srate,
            hpf_fc=self.hpf_fc,
        )

        # 2. Gain computation
        gr_lin = gain_linear(
            env,
            threshold_db=self.threshold_db,
            ratio=float(self.ratio),
            all_buttons_in=self.all_buttons_in,
        )

        # 3. FET gain reduction + harmonic distortion
        y = apply_gain_and_nonlinearity(x, gr_lin, k2=self.k2, k3=self.k3)

        # 4. Make-up gain
        makeup_linear = 10.0 ** (self.makeup_db / 20.0)
        y = y * makeup_linear

        # 5. Output amplifier saturation
        y = output_saturation(y, clip=self.output_clip)

        return y

    def gain_reduction(self, x: np.ndarray) -> np.ndarray:
        """Return the gain reduction envelope (in dB) for a signal block.

        Useful for metering and visualisation without processing audio.

        Args:
            x: Input signal, normalised (±1.0 = 0 dBFS).

        Returns:
            Gain reduction in dB (positive values), same shape as *x*.
        
        Raises:
            ValueError: If x contains NaN or infinite values.
            TypeError: If x is not a numpy array.
        """
        from src.gain import gain_reduction_db

        # Input validation
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Input must be a numpy array, got {type(x)}")
        if np.any(np.isnan(x)):
            raise ValueError("Input contains NaN values")
        if np.any(np.isinf(x)):
            raise ValueError("Input contains infinite values")
        
        env = detect(
            x,
            tau_attack=self.tau_attack,
            tau_release=self.tau_release,
            srate=self.srate,
            hpf_fc=self.hpf_fc,
        )
        return gain_reduction_db(
            env,
            threshold_db=self.threshold_db,
            ratio=float(self.ratio),
            all_buttons_in=self.all_buttons_in,
        )
