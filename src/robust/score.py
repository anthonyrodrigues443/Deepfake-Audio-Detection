"""Score the frozen detector on recordings it has never heard.

    python -m src.robust.score second     Hemg/Deepfake-Audio-Dataset, 100 clips
    python -m src.robust.score unseen     In-the-Wild, part 1 of 8
    python -m src.robust.score third      DEEP-VOICE, all clips: one person's recording turned into another person's voice

Every new detector that is run on a dataset gets a line in results/robust/scored.csv, so it stays clear how often each
dataset was looked at. Repeating a run with the same detector adds nothing.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.robust.clips import RAW, RESULTS, WORK, decode_all, load, parquet_clips, save
from src.robust.exams import equal_error, right, view
from src.robust.features import Listener, listen_all, windows
from src.robust.sound import level

DETECTOR = RESULTS / "detector.npz"


def read_second() -> tuple[list[bytes], pd.DataFrame]:
    """This dataset stores 0 for fake and 1 for real, the opposite of the first one."""
    blobs, names, labels = parquet_clips(RAW / "hemg")
    return blobs, pd.DataFrame({"clip": names, "fake": 1 - np.array(labels), "recording": [re.sub(r"_\d+\.wav$", "", n) for n in names]})


def read_unseen() -> tuple[list[bytes], pd.DataFrame]:
    import pyarrow.parquet as pq

    table = pq.read_table(RAW / "in-the-wild" / "test-00000-of-00008.parquet")
    notes = [json.loads(n) for n in table.column("notes").to_pylist()]
    return ([a["bytes"] for a in table.column("audio").to_pylist()],
            pd.DataFrame({"clip": table.column("path").to_pylist(), "fake": table.column("label").to_pylist(),
                          "recording": [n["speaker"] for n in notes]}))


def read_third() -> tuple[list[bytes], pd.DataFrame]:
    """Obama-to-Biden is Obama's recording in Biden's voice, so its ``recording`` is Obama's, like the original clips."""
    import pyarrow.parquet as pq

    blobs, clips, labels = [], [], []
    for file in sorted((RAW / "deep-voice").glob("test-*.parquet")):
        table = pq.read_table(file)
        blobs += [a["bytes"] for a in table.column("audio").to_pylist()]
        clips += table.column("path").to_pylist()
        labels += table.column("label").to_pylist()
    stem = pd.Series(clips).str.extract(r"/(?P<source>[^/]+?)-(?:to-(?P<voice>[^_]+)|original)_frag")
    return blobs, pd.DataFrame({"clip": clips, "fake": labels, "recording": stem["source"].str.lower(),
                                "turned into": stem["voice"].fillna("").str.lower()})


READERS = {"second": read_second, "unseen": read_unseen, "third": read_third}


def _window(job: tuple[str, int, int]) -> np.ndarray:
    name, row, k = job
    sound, table = load(name)
    return windows(level(np.asarray(sound[table["start"][row]: table["end"][row]])))[k]


def heard(name: str) -> tuple[np.ndarray, np.ndarray]:
    """What the speech model heard in every window, and the clip each window belongs to."""
    file = WORK / f"heard_{name}.npz"
    if not file.exists():
        sound, table = load(name)
        jobs = [(name, i, k) for i in range(len(table))
                for k in range(len(windows(level(np.asarray(sound[table["start"][i]: table["end"][i]])))))]
        np.savez(file, heard=listen_all(jobs, _window, Listener(), name), clip=np.array([j[1] for j in jobs]))
    with np.load(file) as saved:
        return saved["heard"], saved["clip"]


def rate(found: np.ndarray) -> np.ndarray:
    """One number per window. Above 0 means fake."""
    with np.load(DETECTOR) as d:
        parts = [view(found, layer, how) @ w + b for how, layer, w, b in zip(d["views"], d["layers"], d["weights"], d["offsets"])]
        return np.mean(parts, 0) - float(d["cut"])


def judge(name: str) -> pd.DataFrame:
    """One number per clip, the average over its windows. Above 0 means fake."""
    if not (WORK / f"{name}.parquet").exists():
        blobs, table = READERS[name]()
        save(name, decode_all(blobs), table)
    found, clip = heard(name)
    table = load(name)[1].drop(columns=["start", "end"])
    return table.assign(score=pd.Series(rate(found)).groupby(clip).mean().to_numpy())


def spread(t: pd.DataFrame, rounds: int = 4000) -> list[float]:
    """95% range of the share right, drawing whole recordings, because clips of one recording stand or fall together."""
    rng = np.random.default_rng(0)
    groups = {label: [g["score"].to_numpy() for _, g in part.groupby("recording")] for label, part in t.groupby("fake")}
    out = []
    for _ in range(rounds):
        hit = []
        for label, scores in groups.items():
            s = np.concatenate([scores[i] for i in rng.integers(0, len(scores), len(scores))])
            hit.append((s > 0).mean() if label == 1 else (s <= 0).mean())
        out.append(50 * sum(hit))
    return [round(float(v), 1) for v in np.percentile(out, [2.5, 97.5])]


def by_recording(t: pd.DataFrame) -> pd.DataFrame:
    """Clips of one recording are not independent, so each recording or speaker also gets its own line."""
    t = t.assign(right=(t["score"] > 0) == (t["fake"] == 1))
    out = t.groupby(["fake", "recording"]).agg(clips=("clip", "size"), right=("right", "sum"), middle_score=("score", "median"))
    return out.assign(right_percent=(100 * out["right"] / out["clips"]).round(1)).round(3).reset_index()


def report(name: str, t: pd.DataFrame) -> dict:
    y, s = t["fake"].to_numpy(), t["score"].to_numpy()
    return {"dataset": name, "clips": len(t), "recordings or speakers": int(t["recording"].nunique()),
            "right": int(((s > 0) == (y == 1)).sum()), "right %": round(100 * float(((s > 0) == (y == 1)).mean()), 1),
            "balanced accuracy %": round(right(y, s), 1), "95% range of balanced accuracy": spread(t),
            "fakes caught": f"{int((s[y == 1] > 0).sum())} of {int(y.sum())}",
            "real clips called fake": f"{int((s[y == 0] > 0).sum())} of {int((y == 0).sum())}",
            "equal error rate %": round(equal_error(y, s)[0], 1), "auroc": round(float(roc_auc_score(y, s)), 3)}


def main(name: str) -> None:
    t = judge(name)
    out = report(name, t)
    recipe = hashlib.sha256(DETECTOR.read_bytes()).hexdigest()[:12]
    RESULTS.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(RESULTS / f"{name}_clips.csv", index=False)
    by_recording(t).to_csv(RESULTS / f"{name}_recordings.csv", index=False)
    (RESULTS / f"{name}.json").write_text(json.dumps(out | {"detector": recipe}, indent=2) + "\n")
    log = RESULTS / "scored.csv"
    seen = pd.read_csv(log) if log.exists() else pd.DataFrame(columns=["dataset", "detector"])
    if not ((seen["dataset"] == name) & (seen["detector"] == recipe)).any():
        line = pd.DataFrame([{"when": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dataset": name, "detector": recipe,
                              "right %": out["right %"], "balanced accuracy %": out["balanced accuracy %"]}])
        line.to_csv(log, mode="a", header=not log.exists(), index=False)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    for dataset in sys.argv[1:]:
        main(dataset)
