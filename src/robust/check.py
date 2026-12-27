"""Say whether a recording sounds like a person or a machine.

    python -m src.robust.check clip.wav another.mp3
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from src.robust.features import Listener, windows
from src.robust.score import rate
from src.robust.sound import decode, level


def score(listener: Listener, sound: np.ndarray) -> float:
    """Above 0 means fake."""
    return float(rate(np.concatenate([listener([w]) for w in windows(level(sound))])).mean())


if __name__ == "__main__":
    ear = Listener()
    for file in sys.argv[1:]:
        s = score(ear, decode(Path(file).read_bytes()))
        print(f"{'machine' if s > 0 else 'person '}  {s:+.2f}  {file}")
