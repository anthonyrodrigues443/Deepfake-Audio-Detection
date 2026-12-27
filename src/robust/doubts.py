"""Three ways the score on In-the-Wild could be false, each one tested.

    python -m src.robust.doubts

1. One simple signal (loudness, length, silence, tone) gives the answer away in that dataset as well.
2. The score comes from a few people and does not hold for the rest.
3. Clips from that dataset, or near copies of them, are in the training data, or its fakes are copies of its real clips.
"""
from __future__ import annotations

import json
from multiprocessing import get_context

import numpy as np
import pandas as pd

from src.robust.choose import LEARN, VERSIONS, names
from src.robust.clips import RESULTS, WORK, WORKERS
from src.robust.exams import read, right
from src.robust.giveaways import best_cut, signals
from src.robust.score import heard
from src.robust.sound import level
from src.robust.twins import sound_of

LAYER = 7


def _measure(job: tuple[int, bool]) -> dict[str, float]:
    x = sound_of(("unseen", job[0]))
    return signals(level(x) if job[1] else x)


def simple_signals(fake: np.ndarray) -> dict:
    out = {}
    with get_context("spawn").Pool(WORKERS) as pool:
        for treatment, levelled in (("as stored", False), ("as the detector hears it", True)):
            rows = pd.DataFrame(pool.map(_measure, [(i, levelled) for i in range(len(fake))], chunksize=32))
            score = pd.Series({c: 100 * best_cut(rows[c].to_numpy(), fake) for c in rows}).sort_values(ascending=False)
            out[treatment] = {k: round(float(v), 1) for k, v in score.head(3).items()}
    return out


def people(t: pd.DataFrame) -> dict:
    both = [g for _, g in t.groupby("recording") if g["fake"].nunique() == 2 and g["fake"].value_counts().min() >= 10]
    each = pd.Series({g["recording"].iloc[0]: right(g["fake"].to_numpy(), g["score"].to_numpy()) for g in both}).sort_values()
    return {"people with at least 10 real and 10 fake clips": len(each), "average over these people %": round(float(each.mean()), 1),
            "worst five %": {k: round(float(v), 1) for k, v in each.head(5).items()},
            "people above 90%": int((each > 90).sum())}


def wave_match(a: np.ndarray, b: np.ndarray) -> float:
    """Best match of two clips at any shift, 1 for the same recording."""
    size = 2 ** int(np.ceil(np.log2(len(a) + len(b))))
    c = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    return float(np.abs(c).max() / (np.sqrt((a ** 2).sum() * (b ** 2).sum()) + 1e-9))


def copies(t: pd.DataFrame, nearest: int = 3) -> dict:
    """Look for the closest clips by what the speech model hears, then compare their sound waves."""
    def unit(x: np.ndarray) -> np.ndarray:
        x = x - x.mean(1, keepdims=True)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    found, clip = heard("unseen")
    new = pd.DataFrame(found[:, 0, LAYER - 1].astype(np.float32)).groupby(clip).mean().to_numpy()
    known, _ = read(names(LEARN), VERSIONS[:1])
    known = known[:, 0, LAYER - 1].astype(np.float32)
    centre = new.mean(0)
    like = unit(new - centre) @ unit(known - centre).T
    pairs = sorted(((float(like[i, j]), i, j) for i in range(len(new)) for j in np.argsort(-like[i])[:1]), reverse=True)[:300]
    where = []
    for name in names(LEARN):
        rows = np.load(WORK / f"heard_{name}_0.npz")["rows"]
        where += [(name, int(r)) for r in rows]
    train = max(wave_match(sound_of(("unseen", i)), sound_of(where[j])) for _, i, j in pairs)

    fake, real = np.flatnonzero(t["fake"] == 1), np.flatnonzero(t["fake"] == 0)
    inside = unit(new[fake] - centre) @ unit(new[real] - centre).T
    best = [max(wave_match(sound_of(("unseen", int(f))), sound_of(("unseen", int(real[j])))) for j in np.argsort(-inside[k])[:nearest])
            for k, f in enumerate(fake)]
    return {"best wave match between the 300 most alike clips here and in training": round(train, 2),
            "fakes here that share more than half their wave with a real clip here": int((np.array(best) > 0.5).sum()),
            "best wave match between a fake and a real clip here": round(max(best), 2)}


def main() -> None:
    t = pd.read_csv(RESULTS / "unseen_clips.csv")
    out = {"one simple signal, best cut, right %": simple_signals(t["fake"].to_numpy()), "by person": people(t), "copies": copies(t)}
    (RESULTS / "doubts.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
