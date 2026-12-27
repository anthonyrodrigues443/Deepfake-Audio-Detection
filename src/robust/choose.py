"""Pick the layer, the settings and the cut-off with exams made from training data only, then freeze the recipe.

    python -m src.robust.choose

The second dataset and the unseen dataset are never read here.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.robust.clips import RESULTS
from src.robust.exams import Cells, equal_error, exams, read, right

VOICES = ["voice_changer", "griffin_lim", "hifigan", "univnet", "vocos", "encodec"]
RIDGES = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]


def grade(X: np.ndarray, t: pd.DataFrame, ridge: float, twin_share: float, cells: Cells, plan: list) -> tuple[pd.DataFrame, list]:
    y, rows, scores = t["fake"].to_numpy(), [], []
    for family, left_out, train, test in plan:
        s = cells.fit(train, ridge, twin_share)(X[test])
        clean = t["version"].to_numpy()[test] == 0
        for sound, part in (("clean", clean), ("rough", ~clean)):
            rows.append(dict(family=family, left_out=left_out, sound=sound, right=right(y[test][part], s[part]),
                             eer=equal_error(y[test][part], s[part])[0]))
        scores.append((family, y[test], s))
    return pd.DataFrame(rows), scores


def summary(rows: pd.DataFrame) -> dict[str, float]:
    by = rows.groupby("family")[["right", "eer"]].mean()
    return {"right": by["right"].mean(), "eer": by["eer"].mean(), "worst": by["right"].min(),
            **{f: by.loc[f, "right"] for f in by.index}}


def fair_cut(scores: list) -> float:
    """The cut where, averaged over exam families, as many real clips as fakes are misjudged."""
    cuts = np.linspace(-1, 1, 401)
    gaps = []
    for family in sorted({f for f, _, _ in scores}):
        gap = [np.mean([(s[y == 0] > c).mean() - (s[y == 1] <= c).mean() for f, y, s in scores if f == family]) for c in cuts]
        gaps.append(gap)
    return float(cuts[int(np.argmin(np.abs(np.mean(gaps, 0))))])


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("--voices", nargs="+", default=VOICES)
    ask.add_argument("--versions", nargs="+", type=int, default=[0, 1, 2])
    ask.add_argument("--layers", nargs="+", type=int, default=list(range(2, 13)))
    ask.add_argument("--save", default="exams")
    ask = ask.parse_args()
    names = ["first", "librispeech"] + [f"twins_{v}" for v in ask.voices]
    table, best = [], None
    for layer in ask.layers:
        both, t = read(names, ask.versions, [layer - 1])
        for pooling, X in (("average", both[:, 0, :1024]), ("average and spread", both[:, 0])):
            cells = Cells.of(X, t)
            plan = exams(cells.keys, t)
            for ridge in RIDGES:
                got = summary(grade(X, t, ridge, 0.5, cells, plan)[0])
                table.append(dict(layer=layer, pooling=pooling, ridge=ridge, **got))
            print(pd.DataFrame(table[-len(RIDGES):]).round(1).to_string(header=layer == ask.layers[0]), flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).round(3).to_csv(RESULTS / f"{ask.save}.csv", index=False)


if __name__ == "__main__":
    main()
