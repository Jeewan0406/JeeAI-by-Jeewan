"""Generate loud deterrent sounds (WAV) so the system works out of the box.

    python -m tools.make_sounds            # writes sounds/siren.wav, alarm_pulse.wav, warble.wav

Synthetic sirens are a starting point. Animals get used to any single sound, so
mix in real recordings (dog barking, firecrackers, human shouting, bee swarm for
elephants, predator calls for monkeys) and keep `files` varied.
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np

RATE = 22050


def _write(path: Path, x: np.ndarray) -> None:
    x = np.clip(x, -1, 1)
    # gentle fade in/out avoids speaker-damaging clicks
    n = int(0.02 * RATE)
    x[:n] *= np.linspace(0, 1, n)
    x[-n:] *= np.linspace(1, 0, n)
    pcm = (x * 32767 * 0.95).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def _square_ish(phase: np.ndarray) -> np.ndarray:
    """Harsh, loud tone: sine with strong odd harmonics (carries further than a pure sine)."""
    return np.tanh(3.0 * np.sin(phase))


def siren(seconds: float = 6.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    f = 900 + 700 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t))  # 900-1600 Hz wail
    return _square_ish(2 * np.pi * np.cumsum(f) / RATE)


def alarm_pulse(seconds: float = 5.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    tone = _square_ish(2 * np.pi * 2500 * t)
    gate = (np.mod(t, 0.25) < 0.15).astype(np.float32)  # 4 beeps per second
    return tone * gate


def warble(seconds: float = 5.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    f = np.where(np.mod(t, 0.3) < 0.15, 700.0, 1100.0)  # two-tone yelp
    return _square_ish(2 * np.pi * np.cumsum(f) / RATE)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "sounds")
    a = ap.parse_args(argv)
    for name, fn in (("siren", siren), ("alarm_pulse", alarm_pulse), ("warble", warble)):
        _write(a.out / f"{name}.wav", fn())
        print("wrote", a.out / f"{name}.wav")


if __name__ == "__main__":
    main()
