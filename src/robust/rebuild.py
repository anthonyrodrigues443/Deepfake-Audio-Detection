"""Rebuild the numbers on new recordings.

    python -m src.robust.downloads garystafford hemg in-the-wild deep-voice librispeech xls-r-300m \\
        speecht5_hifigan univnet-dev vocos-mel-24khz encodec_24khz

    python -m src.robust.rebuild            score the test datasets with the saved detector
    python -m src.robust.rebuild --train    first make the twins, the features and the detector again

Needs numpy, scipy, pandas, pyarrow, scikit-learn, torch, transformers, safetensors and av.
"""
from __future__ import annotations

import subprocess
import sys

from src.robust.choose import VERSIONS, VOICES
from src.robust.clips import WORK, first_dataset, librispeech


def step(*command: str) -> None:
    print("\n$ python -m " + " ".join(command), flush=True)
    subprocess.run([sys.executable, "-W", "ignore", "-m", *command], check=True)


def train() -> None:
    for name, prepare in (("first", first_dataset), ("librispeech", librispeech)):
        if not (WORK / f"{name}.parquet").exists():
            prepare()
    for voice in VOICES:
        if not (WORK / f"twins_{voice}.parquet").exists():
            step("src.robust.twins", voice)
    step("src.robust.features", "first", "librispeech", *(f"twins_{v}" for v in VOICES), "--versions", *map(str, VERSIONS))
    step("src.robust.choose")


if __name__ == "__main__":
    if "--train" in sys.argv:
        train()
    step("src.robust.score", "second", "unseen", "third")
