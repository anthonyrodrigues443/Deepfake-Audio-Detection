"""Why the first models scored 100%: the old code left a mark on every real clip and on no fake.

Real clips are stored at 44.1 kHz and fakes at 16 kHz. The old code shrank the real ones with soxr, whose filter
empties a sliver just under 8 kHz. Spectral contrast in the top band, the signal behind the perfect score, measures
that sliver. The test: put a fake through the same shrink and see whether the rule now calls it real.

    python -m src.robust.why_perfect
"""
from __future__ import annotations

import json

import numpy as np
from scipy.signal import firwin, kaiserord, oaconvolve

from src.robust.clips import RAW, RESULTS, parquet_clips
from src.robust.giveaways import best_cut
from src.robust.sound import RATE, decode, resample

STORED = 44100
EACH = 100


def shrink_like_soxr(x: np.ndarray) -> np.ndarray:
    """soxr's high-quality setting keeps everything up to 0.913 of the new top (7.3 kHz) and nothing at 8 kHz."""
    top, keep = RATE / 2, 0.913 * RATE / 2
    size, beta = kaiserord(120, (top - keep) / (STORED / 2))
    taps = firwin(size | 1, (top + keep) / 2, window=("kaiser", beta), fs=STORED)
    return resample(oaconvolve(x, taps, mode="same").astype(np.float32), STORED, RATE)


def top_band_contrast(x: np.ndarray) -> float:
    """Brightest against dimmest bin between 6.4 and 8 kHz, as librosa's spectral_contrast has it for band 7."""
    frames = np.lib.stride_tricks.sliding_window_view(x[: 4 * RATE], 512)[::160]
    window = np.zeros(512)
    window[56:456] = np.hanning(401)[:400]
    band = np.maximum(np.abs(np.fft.rfft(frames * window, axis=1))[:, 205:], 1e-10)
    return float((10 * np.log10(band.max(1) / band.min(1))).mean())


def main() -> None:
    blobs, _, labels = parquet_clips(RAW / "garystafford")
    rng, labels = np.random.default_rng(0), np.array(labels)
    real, fake = ([blobs[i] for i in rng.permutation(np.flatnonzero(labels == k))[:EACH]] for k in (0, 1))
    fake = [decode(b) for b in fake]
    values = {
        "real, shrunk the old way": [top_band_contrast(shrink_like_soxr(decode(b, STORED))) for b in real],
        "real, read with ffmpeg": [top_band_contrast(decode(b)) for b in real],
        "fake, as stored": [top_band_contrast(x) for x in fake],
        "fake, blown up to 44.1 kHz and shrunk the old way": [
            top_band_contrast(shrink_like_soxr(resample(x, RATE, STORED))) for x in fake]}
    out = {k: {"middle": round(float(np.median(v)), 1), "95% range": [round(float(p), 1) for p in np.percentile(v, [2.5, 97.5])]}
           for k, v in values.items()}
    side = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    old, new, stored, passed = values.values()
    out["one cut, right % in the old code"] = round(100 * best_cut(np.r_[old, stored], side), 1)
    out["one cut, right % when both are read with ffmpeg"] = round(100 * best_cut(np.r_[new, stored], side), 1)
    middle = (np.median(old) + np.median(stored)) / 2
    out["fakes the old rule calls real after the shrink"] = f"{int((np.array(passed) > middle).sum())} of {len(fake)}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "why_perfect.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
