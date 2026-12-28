"""DEEP-VOICE again: how many of its fakes are plain copies of its real clips, and what does that do to the score?

    python -m src.robust.third_dataset_copies

Every fake is compared at any time shift with every real clip of the speaker it was made from. A quick pass on the low
half of the band finds candidates, then the full speech band decides. A plain copy scores 0.9 or more, a machine-made
version of the same words 0.1 to 0.45.
"""
from __future__ import annotations

import json
from multiprocessing import get_context

import numpy as np
import pandas as pd

from src.robust.clips import RESULTS, WORKERS, load
from src.robust.doubts import wave_match
from src.robust.exams import right
from src.robust.score import spread
from src.robust.sound import band_limit

STEP, SIZE = 4, 2 ** 17


def _clip(row: int) -> np.ndarray:
    sound, t = load("third")
    return band_limit(np.asarray(sound[t["start"][row]: t["end"][row]]))


def _closest(job: tuple[str, list[int], list[int]]) -> list[tuple[int, int, float]]:
    _, fakes, reals = job

    def seen(row: int) -> np.ndarray:
        x = band_limit(_clip(row), 80, 1800)[::STEP]
        return np.fft.rfft(x / (np.sqrt((x ** 2).sum()) + 1e-9), SIZE).astype(np.complex64)

    known, out = np.conj(np.stack([seen(r) for r in reals])), []
    for f in fakes:
        match = np.abs(np.fft.irfft(seen(f)[None] * known, SIZE, axis=1)).max(1)
        best = np.argsort(-match)[:2]
        out.append(max(((f, reals[b], wave_match(_clip(f), _clip(reals[b]))) for b in best), key=lambda r: r[2]))
    return out


def main() -> None:
    t = pd.read_csv(RESULTS / "third_clips.csv")
    jobs = []
    for who, part in t.groupby("recording"):
        reals, fakes = part.index[part["fake"] == 0].tolist(), part.index[part["fake"] == 1].tolist()
        jobs += [(who, fakes[k: k + 60], reals) for k in range(0, len(fakes), 60)]
    with get_context("spawn").Pool(WORKERS) as pool:
        found = pd.DataFrame([row for rows in pool.imap_unordered(_closest, jobs) for row in rows], columns=["row", "real", "wave match"])
    found = found.assign(fake=t["clip"][found["row"]].to_numpy(), real=t["clip"][found["real"]].to_numpy(),
                         score=t["score"][found["row"]].to_numpy()).sort_values("wave match", ascending=False)
    copies = found[found["wave match"] > 0.9]
    left = t.drop(index=copies["row"])
    y, s = left["fake"].to_numpy(), left["score"].to_numpy()
    out = {"fakes checked": len(found), "plain copies of a real clip (0.9 or more)": len(copies),
           "partly the same (0.6 to 0.9)": int(found["wave match"].between(0.6, 0.9).sum()),
           "where the copies are": copies["fake"].str.extract(r"/(.+)_frag")[0].value_counts().head(8).to_dict(),
           "copies the detector called fake": int((copies["score"] > 0).sum()),
           "without the copies": {"right %": round(100 * float(((s > 0) == (y == 1)).mean()), 1),
                                  "balanced accuracy %": round(right(y, s), 1), "95% range of balanced accuracy": spread(left),
                                  "fakes caught": f"{int((s[y == 1] > 0).sum())} of {int(y.sum())}",
                                  "real clips called fake": f"{int((s[y == 0] > 0).sum())} of {int((y == 0).sum())}"}}
    found[found["wave match"] > 0.5].drop(columns="row").round(3).to_csv(RESULTS / "third_dataset_copies.csv", index=False)
    (RESULTS / "third_dataset_copies.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
