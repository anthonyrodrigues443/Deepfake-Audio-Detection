"""Was it the voice or the file? Put the AI clips through the step that only the real clips went through.

In the first dataset every real clip is a 44.1 kHz file and every AI clip is a 16 kHz file. The project turns
everything into 16 kHz, so only the real clips get converted. librosa does that with soxr, which keeps the sound
up to 7.3 kHz, fades it out from there and leaves almost nothing just below 8 kHz.

This script turns every AI clip into 44.1 kHz first. Then both kinds go through the same step. It writes

    results/sample_rate_check.csv            the signal in the README's chart, for every clip
    results/sample_rate_check_signals.npy    all 303 signals of every clip after the same step

In the csv, ``as_is`` is the signal as the project measures it, ``same_step`` is after the same step for both kinds,
and ``with_ffmpeg`` is what it would be if ffmpeg did the converting instead of librosa. ffmpeg fades the sound out
more slowly and still leaves about a third of it just below 8 kHz. ``copy`` says yes when an earlier clip has exactly
the same sound.

It needs ffmpeg, the raw audio (574 MB) and several minutes:

    python -m src.robust.downloads garystafford
    python -m src.sample_rate_check

It does not use librosa. The filter is built with scipy from the numbers in soxr's source, and the signals come from
numpy_signals.py. So the values are close to the project's own, but not the same. Next to the ones librosa gave in
May 2026 (results/phase1_X.npy), the signal in the chart is

    AI clips      the same to 3 decimals, because they need no converting
    real clips    0.03 off for the middle clip and 0.76 off for the worst one

The middle AI clip is at 16.4 and the middle real clip at 38.8, so this does not change what the test shows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.signal import firwin, kaiserord, oaconvolve, resample_poly

from src.numpy_signals import RATE, signals, top_band

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CD_RATE = 44100


def low_pass(keep: float, stop: float, rate: int) -> np.ndarray:
    """Keeps everything up to ``keep`` Hz and nothing from ``stop`` Hz up."""
    size, beta = kaiserord(132, (stop - keep) / (rate / 2))
    return firwin(size | 1, (keep + stop) / 2, window=("kaiser", beta), fs=rate)


# soxr's own low pass for 44.1 to 16 kHz. It keeps 7.3 kHz, is half way down at 7655 Hz and leaves nothing at 8 kHz.
SOXR = firwin(561, 7655, window=("kaiser", 13.71), fs=CD_RATE)
# These two only work out the sound between two samples.
BETWEEN_SAMPLES = low_pass(8000, CD_RATE - 8000, 160 * CD_RATE)
UP = low_pass(7900, 8100, 441 * RATE)


def to_16k(x: np.ndarray) -> np.ndarray:
    """44.1 to 16 kHz, the way librosa does it."""
    return resample_poly(oaconvolve(x, SOXR, mode="same"), 160, 441, window=BETWEEN_SAMPLES)


def to_44k(x: np.ndarray) -> np.ndarray:
    """16 to 44.1 kHz. It leaves everything up to 7.9 kHz alone, so an empty slice can only come from ``to_16k``."""
    return resample_poly(x, 441, 160, window=UP)


def ffmpeg(file: bytes, *options: str) -> np.ndarray:
    done = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", *options, "-f", "f32le", "pipe:1"],
                          input=file, capture_output=True, check=True)
    return np.frombuffer(done.stdout, np.float32).astype(np.float64)


def rate_and_channels(file: bytes) -> tuple[int, int]:
    """Read from the header, which is where FLAC and WAV files keep them."""
    if file[:4] == b"fLaC":
        return int.from_bytes(file[18:21], "big") >> 4, (file[20] >> 1 & 7) + 1
    return int.from_bytes(file[24:28], "little"), int.from_bytes(file[22:24], "little")


def measure(file: bytes) -> tuple[dict, np.ndarray]:
    """One row of the csv, and all 303 signals after the same step."""
    rate, channels = rate_and_channels(file)
    sound = ffmpeg(file)
    row = {"sample_rate": rate, "copy": hashlib.md5(sound.tobytes()).hexdigest()}
    sound = sound.reshape(-1, channels).mean(axis=1)
    if rate == RATE:
        at_16k = {"as_is": sound, "same_step": to_16k(to_44k(sound)), "with_ffmpeg": sound}
    else:
        assert rate == CD_RATE, f"no filter for {rate} Hz"
        by_soxr = to_16k(sound)
        at_16k = {"as_is": by_soxr, "same_step": by_soxr, "with_ffmpeg": ffmpeg(file, "-ac", "1", "-ar", str(RATE))}
    return row | {name: top_band(x) for name, x in at_16k.items()}, signals(at_16k["same_step"])


def read(folder: Path):
    """The clips in the order of the dataset, a few at a time."""
    for part in sorted(folder.rglob("train-*.parquet")):
        for batch in pq.ParquetFile(part).iter_batches(batch_size=48):
            yield batch.to_pylist()


def compare_with_saved(table: pd.DataFrame) -> None:
    """The same signal as librosa measured it in May 2026, next to the one measured here."""
    band = json.loads((RESULTS / "phase1_feature_names.json").read_text()).index("spec_contrast6_mean")
    gap = np.abs(table["as_is"] - np.load(RESULTS / "phase1_X.npy")[:, band])
    for label in ("AI", "real"):
        g = gap[table["label"] == label]
        print(f"{label} clips, distance to the saved value: middle {g.median():.3f}, worst {g.max():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--audio", type=Path, default=ROOT / "data" / "raw" / "garystafford", help="folder with the dataset")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    rows, kept = [], []
    with ProcessPoolExecutor(3) as pool:
        for batch in read(args.audio):
            for clip, (row, all_signals) in zip(batch, pool.map(measure, [c["audio"]["bytes"] for c in batch])):
                rows.append({"row": len(rows), "file": clip["audio"]["path"], "label": ("real", "AI")[clip["label"]], **row})
                kept.append(all_signals)
    print(f"{len(rows)} clips", flush=True)

    table = pd.DataFrame(rows)
    table["copy"] = table["copy"].duplicated().map({True: "yes", False: "no"})
    table.round(3).to_csv(args.out / "sample_rate_check.csv", index=False)
    np.save(args.out / "sample_rate_check_signals.npy", np.array(kept, dtype=np.float32))
    compare_with_saved(table)


if __name__ == "__main__":
    main()
