"""Pick the settings and the cut-off with exams made from training data only, then freeze the detector.

    python -m src.robust.choose --search     try settings on the exams, write results/robust/search.csv
    python -m src.robust.choose              freeze RECIPE into results/robust/detector.npz

The second dataset and the unseen dataset are never read here.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.robust.clips import RESULTS, WORKERS
from src.robust.exams import VIEWS, Cells, equal_error, exams, read, right, view

LEARN = ["hifigan", "univnet"]
VOICES = [*LEARN, "vocos", "encodec"]
VERSIONS = [0, 1]
RECIPE = dict(views=list(VIEWS), layers=[5, 6, 7, 8, 9, 10], ridge=0.1, twin_share=0.8, rough_weight=0.3)


def names(voices: list[str]) -> list[str]:
    return ["first", "librispeech"] + [f"twins_{v}" for v in voices]


def sit(X: np.ndarray, cells: Cells, plan: list, **settings) -> list[np.ndarray]:
    """The scores of every exam."""
    return [cells.fit(train, **settings)(X[test]) for _, _, train, test in plan]


def fair_cut(t: pd.DataFrame, plan: list, scores: list[np.ndarray]) -> float:
    """The cut where, averaged over the exam families, as many real clips as fakes are misjudged."""
    y, cuts = t["fake"].to_numpy(), np.linspace(-1.5, 1.5, 601)
    gaps: dict[str, list] = {}
    for (family, _, _, test), s in zip(plan, scores):
        real, fake = np.sort(s[y[test] == 0]), np.sort(s[y[test] == 1])
        false = 1 - np.searchsorted(real, cuts, side="right") / len(real)
        missed = np.searchsorted(fake, cuts, side="right") / len(fake)
        gaps.setdefault(family, []).append(false - missed)
    return float(cuts[int(np.argmin(np.abs(np.mean([np.mean(g, 0) for g in gaps.values()], 0))))])


def mark(t: pd.DataFrame, plan: list, scores: list[np.ndarray], cut: float) -> pd.DataFrame:
    y, version, rows = t["fake"].to_numpy(), t["version"].to_numpy(), []
    for (family, left_out, _, test), s in zip(plan, scores):
        for sound, part in (("clean", version[test] == 0), ("rough", version[test] > 0)):
            if part.any():
                rows.append(dict(family=family, left_out=left_out, sound=sound, right=right(y[test][part], s[part], cut),
                                 error=equal_error(y[test][part], s[part])[0]))
    return pd.DataFrame(rows)


def grade(t: pd.DataFrame, plan: list, scores: list[np.ndarray]) -> dict[str, float]:
    cut = fair_cut(t, plan, scores)
    by = mark(t, plan, scores, cut).groupby("family")[["right", "error"]].mean()
    return {"right": by["right"].mean(), "error": by["error"].mean(), "cut": cut, **by["right"].to_dict()}


def search() -> None:
    heard, t = read(names(VOICES), VERSIONS)
    rows, layers = [], range(4, heard.shape[2] + 1)
    grid = [(ridge, twin_share) for ridge in (0.1, 0.3) for twin_share in (0.5, 0.8)]
    for rough_weight in (0.3, 1.0):
        def one(job: tuple[str, int]) -> dict:
            X = view(heard, job[1], job[0])
            cells = Cells.of(X, t, rough_weight)
            return {(*job, *g): sit(X, cells, exams(cells.keys, t, LEARN), ridge=g[0], twin_share=g[1]) for g in grid}

        scores = {}
        with ThreadPoolExecutor(WORKERS) as pool:
            for part in pool.map(one, [(how, layer) for how in VIEWS for layer in layers]):
                scores |= part
        plan = exams(Cells.of(np.zeros((len(t), 1), dtype=np.float32), t).keys, t, LEARN)
        for g in grid:
            for views in (VIEWS[:1], VIEWS[1:2], VIEWS[2:], VIEWS[1:], VIEWS):
                for some in [(k,) for k in layers] + [range(4, 9), range(5, 11), range(6, 10)]:
                    mix = [np.mean(s, 0) for s in zip(*(scores[v, k, *g] for v in views for k in some))]
                    rows.append({"views": " and ".join(views), "layers": f"{some[0]} to {some[-1]}", "ridge": g[0],
                                 "twin_share": g[1], "rough_weight": rough_weight, **grade(t, plan, mix)})
    RESULTS.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows).round(2)
    table.to_csv(RESULTS / "search.csv", index=False)
    print(table.sort_values("error").head(20).to_string(index=False))


def freeze() -> None:
    heard, t = read(names(VOICES), VERSIONS)
    settings = {k: RECIPE[k] for k in ("ridge", "twin_share")}
    total, heads = [], []
    for how in RECIPE["views"]:
        for layer in RECIPE["layers"]:
            X = view(heard, layer, how)
            cells = Cells.of(X, t, RECIPE["rough_weight"])
            plan = exams(cells.keys, t, LEARN)
            total.append(sit(X, cells, plan, **settings))
            head = cells.fit(cells.keys["voice"].isin([*LEARN, ""]).to_numpy(), **settings)
            heads.append((how, layer, head.w, head.b))
    scores = [np.mean(s, 0) for s in zip(*total)]
    cut = fair_cut(t, plan, scores)
    rows = mark(t, plan, scores, cut)
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows.round(2).to_csv(RESULTS / "exams.csv", index=False)
    views, layers, weights, offsets = zip(*heads)
    np.savez(RESULTS / "detector.npz", views=np.array(views), layers=np.array(layers), weights=np.stack(weights),
             offsets=np.array(offsets), cut=cut)
    by = rows.groupby(["family", "sound"])[["right", "error"]].mean().round(1).unstack()
    used = t[(t["version"] == 0) & t["voice"].isin([*LEARN, ""])].groupby(["fake", "kind"]).agg(
        clips=("clip", "size"), recordings=("recording", "nunique"))
    (RESULTS / "recipe.json").write_text(json.dumps({
        "speech model": "facebook/wav2vec2-xls-r-300m, frozen, averaged over time", **RECIPE, "cut": round(cut, 4),
        "generators trained on": LEARN, "generators only used as exams": [v for v in VOICES if v not in LEARN],
        "exams, right %": {f: {s: float(by["right"][s][f]) for s in by["right"]} for f in by.index},
        "training clips": {k: {"clips": int(r["clips"]), "recordings": int(r["recordings"])} for (_, k), r in used.iterrows()},
    }, indent=2) + "\n")
    print(f"cut {cut:.3f}\n{by.to_string()}\naverage of the families:\n{by.mean().round(1).to_string()}")


if __name__ == "__main__":
    search() if "--search" in sys.argv else freeze()
