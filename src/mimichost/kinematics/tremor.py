"""Physiological tremor and drift superimposed on planned movements.

Two independent components are modelled:

* **Tremor** — a narrow-band 8-12 Hz oscillation.  Physiological tremor in
  healthy adults is 8-12 Hz with an amplitude of roughly 0.2-1.0 px at the
  cursor, rising with fatigue, caffeine and anxiety.
* **Drift** — slow, 1/f ("pink") noise from postural sway and hand/arm
  micro-adjustments.  Implemented with the Voss-McCartney octave sum, which
  is O(n) and needs no FFT.

Both are applied *after* the ballistic plan, so the underlying minimum-jerk
shape stays intact while the surface trajectory becomes imperfect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["PinkNoise", "TremorModel", "TremorState"]


class PinkNoise:
    """Voss-McCartney 1/f noise generator, mean 0, roughly unit variance."""

    def __init__(self, rng: object, octaves: int = 5) -> None:
        self._rng = rng
        self._octaves = octaves
        self._rows = [rng.gauss(0.0, 1.0) for _ in range(octaves)]  # type: ignore[attr-defined]
        self._counter = 0
        self._running = sum(self._rows)
        self._norm = math.sqrt(octaves)

    def next(self) -> float:
        self._counter += 1
        # Flip the row whose index is the number of trailing zero bits.
        c = self._counter
        idx = 0
        while idx < self._octaves and (c & (1 << idx)):
            idx += 1
        if idx < self._octaves:
            self._running -= self._rows[idx]
            self._rows[idx] = self._rng.gauss(0.0, 1.0)  # type: ignore[attr-defined]
            self._running += self._rows[idx]
        return float(self._running / self._norm)


@dataclass
class TremorState:
    """Mutable phase state so tremor is continuous across movements."""

    phase: float = 0.0
    drift_x: float = 0.0
    drift_y: float = 0.0


class TremorModel:
    """Generate tremor offsets sampled at a given interval."""

    def __init__(
        self,
        amplitude_px: float,
        frequency_hz: float,
        rng: object,
        *,
        drift_amplitude_px: float = 0.35,
    ) -> None:
        self.amplitude = max(0.0, amplitude_px)
        self.frequency = frequency_hz
        self._rng = rng
        self._noise_x = PinkNoise(rng)
        self._noise_y = PinkNoise(rng)
        self._drift_amplitude = drift_amplitude_px
        self.state = TremorState(phase=rng.uniform(0, 2 * math.pi))  # type: ignore[attr-defined]
        #: Second, slower harmonic makes the oscillation non-sinusoidal.
        self._phase2 = rng.uniform(0, 2 * math.pi)  # type: ignore[attr-defined]

    def offset(self, elapsed_ms: float, fatigue: float = 0.0) -> tuple[float, float]:
        """Return ``(dx, dy)`` in pixels at ``elapsed_ms`` into the movement."""
        t = elapsed_ms / 1000.0
        gain = 1.0 + 1.6 * max(0.0, min(1.0, fatigue))
        w = 2.0 * math.pi * self.frequency
        primary = math.sin(w * t + self.state.phase)
        harmonic = 0.35 * math.sin(1.73 * w * t + self._phase2)
        # Tremor is mostly vertical for a mouse held in the hand.
        tremor_y = self.amplitude * gain * (primary + harmonic)
        tremor_x = self.amplitude * gain * 0.45 * math.cos(w * t + self.state.phase)

        drift_x = self._noise_x.next() * self._drift_amplitude * gain
        drift_y = self._noise_y.next() * self._drift_amplitude * gain
        return (tremor_x + drift_x, tremor_y + drift_y)

    def advance(self, elapsed_ms: float) -> None:
        """Advance the phase so consecutive movements stay coherent."""
        self.state.phase = (self.state.phase + 2.0 * math.pi * self.frequency * elapsed_ms / 1000.0) % (
            2.0 * math.pi
        )
