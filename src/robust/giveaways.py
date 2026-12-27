"""Can one simple signal tell real from fake? It could in the raw clips, and it should not in the training mix.

    python -m src.robust.giveaways
"""
from __future__ import annotations

import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.robust.choose import VOICES
from src.robust.clips import RESULTS, WORKERS, load
from src.robust.sound import RATE, frame_level_db, level, mel_bank, roughen
from src.robust.twins import sound_of

BANDS = [0, 200, 400, 800, 1600, 3200, 6400, 8000]


def signals(x: np.ndarray) -> dict[str, float]:
    db = frame_level_db(x)
    top = np.percentile(db, 95)
    out = {"loudness": float(np.sqrt((x ** 2).mean())), "length": len(x) / RATE, "quiet share": float((db < top - 35).mean()),
           "background level": float(np.percentile(db, 5) - top), "peak over average": float(np.abs(x).max() / (x.std() + 1e-9))}
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, max(0, 512 - len(x)))), 512)[::160]
    amount = np.abs(np.fft.rfft(frames * np.hanning(512), axis=1)) + 1e-10
    f, power = np.fft.rfftfreq(512, 1 / RATE), amount ** 2
    share = power / power.sum(1, keepdims=True)
    centre = (share * f).sum(1)
    tracks = {"centroid": centre, "bandwidth": np.sqrt((share * (f - centre[:, None]) ** 2).sum(1)),
              "rolloff": f[(share.cumsum(1) >= 0.85).argmax(1)],
              "flatness": np.exp(np.log(power).mean(1)) / power.mean(1),
              "zero crossings": (np.diff(np.signbit(frames), axis=1)).mean(1)}
    for i, (low, high) in enumerate(zip(BANDS, BANDS[1:])):
        band = np.sort(amount[:, (f >= low) & (f <= high)], axis=1)
        n = max(1, int(0.02 * band.shape[1]))
        tracks[f"contrast {low}-{high} Hz"] = 20 * np.log10(band[:, -n:].mean(1) / band[:, :n].mean(1))
    mel = 10 * np.log10(power @ mel_bank(24, 512, RATE, 60, 8000).T + 1e-10)
    tracks |= {f"mel band {i + 1}": mel[:, i] - mel.mean(1) for i in range(24)}
    for name, track in tracks.items():
        out[f"{name}, average"], out[f"{name}, spread"] = float(track.mean()), float(track.std())
    return out


def _measure(job) -> dict[str, float]:
    where, like, treatment, seed = job
    x = sound_of(where)
    if treatment != "raw":
        x = level(x, None if like is None else sound_of(like))
    if treatment == "roughened":
        x = roughen(x, seed)
    return signals(x)


def best_cut(value: np.ndarray, fake: np.ndarray) -> float:
    """Best average of the two hit rates that one cut on one signal can reach."""
    order = np.argsort(value)
    caught = np.r_[0, np.cumsum(fake[order]) / fake.sum()]
    wrong = np.r_[0, np.cumsum(1 - fake[order]) / (1 - fake).sum()]
    return float(0.5 + np.abs(caught - wrong).max() / 2)


def table(jobs: list, fake: np.ndarray, note: str) -> pd.DataFrame:
    with get_context("spawn").Pool(WORKERS) as pool:
        rows = pd.DataFrame(pool.map(_measure, jobs, chunksize=16))
    out = pd.DataFrame({"right with one cut": [100 * best_cut(rows[c].to_numpy(), fake) for c in rows],
                        "auroc": [max(a, 1 - a) for a in (roc_auc_score(fake, rows[c]) for c in rows)]}, index=rows.columns)
    out = out.sort_values("right with one cut", ascending=False).round(3)
    print(f"\n{note}: {len(jobs)} clips\n{out.head(5).to_string()}", flush=True)
    return out.assign(clips=note)


def main(voices: list[str], most: int = 700) -> None:
    rng = np.random.default_rng(0)
    first = load("first")[1]
    first = first[~first["copy"]]
    pick = np.sort(rng.permutation(first.index)[: 2 * most])
    fake = first.loc[pick, "fake"].to_numpy()
    results = [table([(("first", int(i)), None, how, int(i)) for i in pick], fake, f"first dataset, {how}")
               for how in ("raw", "levelled", "roughened")]
    jobs, labels = [], []
    for voice in voices:
        twins = load(f"twins_{voice}")[1]
        for i in rng.permutation(len(twins))[: most // len(voices)]:
            like = (twins["table"][i], int(twins["row"][i]))
            jobs += [(like, None, "roughened", int(i)), ((f"twins_{voice}", int(i)), like, "roughened", int(i))]
            labels += [0, 1]
    results.append(table(jobs, np.array(labels), "real clips and their twins, roughened"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(results).to_csv(RESULTS / "giveaways.csv", index_label="signal")


if __name__ == "__main__":
    main(sys.argv[1:] or VOICES)
