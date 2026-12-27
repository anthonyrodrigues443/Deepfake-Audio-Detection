"""The rule behind the old perfect score, tried on new recordings, with every file read the way the old code read it.

    python -m src.robust.old_rule

Files stored at 44.1 kHz go through the old shrinking step and get its mark. Files stored at 16 kHz do not. The rule
calls a marked clip real and an unmarked clip fake, whatever is on the recording.
"""
from __future__ import annotations

import io
import json

import av
import numpy as np

from src.robust.clips import RAW, RESULTS, parquet_clips
from src.robust.exams import right
from src.robust.score import READERS
from src.robust.sound import RATE, decode
from src.robust.why_perfect import shrink_like_soxr, top_band_contrast


def stored_rate(blob: bytes) -> int:
    with av.open(io.BytesIO(blob)) as box:
        return box.streams.audio[0].rate


def old_signal(blob: bytes) -> float:
    rate = stored_rate(blob)
    x = shrink_like_soxr(decode(blob, rate)) if rate == 44100 else decode(blob)
    return top_band_contrast(np.pad(x, (0, max(0, 4 * RATE - len(x)))))


def both(fake: np.ndarray, called_fake: np.ndarray) -> dict[str, float]:
    caught, flagged = 100 * called_fake[fake == 1].mean(), 100 * called_fake[fake == 0].mean()
    return {"right %": round(100 * float((called_fake == (fake == 1)).mean()), 1), "balanced accuracy %": round((caught + 100 - flagged) / 2, 1),
            "fakes caught %": round(caught, 1), "real clips called fake %": round(flagged, 1)}


def main() -> None:
    blobs, _, labels = parquet_clips(RAW / "garystafford")
    signal, fake = np.array([old_signal(b) for b in blobs[::2]]), np.array(labels[::2])
    cut = float(max(np.unique(signal), key=lambda c: right(fake, -signal, -c)))
    out = {"best cut on the first dataset": round(cut, 2), "first dataset, every second clip": both(fake, signal < cut)}
    for name in ("second", "unseen", "third"):
        blobs, table = READERS[name]()
        signal, fake = np.array([old_signal(b) for b in blobs]), table["fake"].to_numpy()
        out[name] = {"clips": len(fake), "stored at, Hz": sorted({stored_rate(b) for b in blobs}),
                     **both(fake, signal < cut)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "old_rule.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
