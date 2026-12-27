"""Exams made only from training data. In each one, whole sources are kept out of training and used as the test.

    new generator   one voice generator is left out, and so are the readers and videos it is tested on
    new tool        one text-to-speech tool and a third of the YouTube videos are left out
    new dataset     everything from the first dataset is left out: its videos, its tools and its twins
    new studio      everything from LibriSpeech is left out
    new world       a whole world (YouTube or LibriSpeech) and one generator are left out together

The head is a ridge classifier. Its sums are kept per cell (one kind of clip in one fold), so leaving a source out
means leaving its cells out of the sum, and hundreds of exams take seconds.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.robust.clips import WORK, load

FOLDS = 3


def read(names: list[str], versions: list[int]) -> tuple[np.ndarray, pd.DataFrame]:
    """What the speech model heard (clips, 3, layers, 1024) and what is known about each clip."""
    heard, tables = [], []
    for name in names:
        for version in versions:
            with np.load(WORK / f"heard_{name}_{version}.npz") as file:
                heard.append(file["heard"])
                rows = file["rows"]
            twins = name.startswith("twins")
            t = load(name)[1].loc[rows, ["clip", "fake", "source", "recording"] + (["voice"] if twins else [])]
            tables.append(t.assign(version=version, twin=twins))
    t = pd.concat(tables, ignore_index=True)
    t["voice"] = t["voice"].fillna("")
    t["world"] = np.where(t["source"] == "LibriSpeech", "studio", "youtube")
    t["tool"] = np.where((t["fake"] == 1) & ~t["twin"], t["source"], "")
    homes = pd.Series(t.loc[t["tool"] == "", "recording"].unique())
    fold = dict(zip(homes, np.random.default_rng(0).permutation(len(homes)) % FOLDS))
    t["fold"] = t["recording"].map(fold).fillna(-1).astype(int)
    t["kind"] = np.where(t["tool"] != "", "tool " + t["tool"], np.where(t["twin"], "twin " + t["voice"] + " " + t["world"], "real " + t["world"]))
    return np.concatenate(heard), t


VIEWS = ("alone", "against Vocos", "against HiFi-GAN")


def view(heard: np.ndarray, layer: int, how: str) -> np.ndarray:
    """The clip on its own, or how far it moves when a machine re-makes it."""
    alone = heard[:, 0, layer - 1].astype(np.float32)
    return alone if how == "alone" else heard[:, VIEWS.index(how), layer - 1].astype(np.float32) - alone


@dataclass
class Head:
    w: np.ndarray
    b: float

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b


@dataclass
class Cells:
    """Weighted count, sum and square sum of the features of every (kind, fold)."""
    keys: pd.DataFrame
    sums: np.ndarray
    squares: np.ndarray

    @classmethod
    def of(cls, X: np.ndarray, t: pd.DataFrame, rough_weight: float = 1.0) -> "Cells":
        keys, sums, squares = [], [], []
        for (kind, fold), part in t.groupby(["kind", "fold"]):
            size = part.groupby("recording")["fake"].transform("size").to_numpy()
            w = np.where(part["version"] > 0, rough_weight, 1.0) / np.sqrt(size)
            x = X[part.index.to_numpy()]
            keys.append(dict(kind=kind, fold=fold, weight=w.sum(), **part.iloc[0][["fake", "voice", "world", "tool"]]))
            sums.append(w @ x)
            squares.append((x * w[:, None]).T @ x)
        return cls(pd.DataFrame(keys), np.array(sums, dtype=np.float32), np.array(squares, dtype=np.float32))

    def fit(self, keep: np.ndarray, ridge: float, twin_share: float = 0.5) -> Head:
        """Real and fake get half the weight each. Twins get ``twin_share`` of the fake half, the tools get the rest."""
        k = self.keys[keep]
        part = k["weight"] / k.groupby("kind")["weight"].transform("sum")
        group = np.where(k["fake"] == 0, "real", np.where(k["tool"] != "", "tool", "twin"))
        has = set(group)
        share = {"real": 0.5, "twin": 0.5 * (twin_share if "tool" in has else 1), "tool": 0.5 * (1 - twin_share if "twin" in has else 1)}
        kinds = pd.Series(k["kind"].to_numpy()).groupby(group).nunique()
        mass, w = np.zeros(len(self.keys)), np.zeros(len(self.keys), dtype=np.float32)
        mass[keep] = [p * share[g] / kinds[g] for p, g in zip(part, group)]
        w[keep] = mass[keep] / k["weight"].to_numpy()
        y = np.where(self.keys["fake"] == 1, 1.0, -1.0).astype(np.float32)
        mean = w @ self.sums
        cover = np.tensordot(w, self.squares, 1) - np.outer(mean, mean)
        spread = np.sqrt(np.maximum(np.diag(cover), 1e-12))
        cross = (w * y) @ self.sums - (mass * y).sum() * mean
        cover = cover / spread[:, None] / spread
        cover[np.diag_indices_from(cover)] += ridge
        direction = np.linalg.solve(cover.astype(np.float64), (cross / spread).astype(np.float64)) / spread
        return Head(direction.astype(np.float32), float(-mean @ direction))


def exams(keys: pd.DataFrame, t: pd.DataFrame, learn: list[str]) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(family, what is left out, cells to train on, clips to test on).

    Only twins from the generators in ``learn`` are ever trained on. Twins from the others are always a test.
    """
    k, out = keys, []
    real, voices, tools = t["fake"] == 0, sorted(set(t["voice"]) - {""}), sorted(set(t["tool"]) - {""})
    allowed = k["voice"].isin([*learn, ""])
    for f in range(FOLDS):
        for v in voices:
            out.append(("new generator", f"{v}, part {f + 1}", allowed & (k["fold"] != f) & (k["voice"] != v),
                        (t["fold"] == f) & (real | (t["voice"] == v))))
        for tool in tools:
            out.append(("new tool", f"{tool}, part {f + 1}", allowed & (k["fold"] != f) & (k["tool"] != tool),
                        (real & (t["fold"] == f) & (t["world"] == "youtube")) | (t["tool"] == tool)))
    out.append(("new dataset", "first dataset", allowed & (k["world"] == "studio"),
                (t["world"] == "youtube") & (real | (t["tool"] != ""))))
    out.append(("new studio", "LibriSpeech", allowed & (k["world"] == "youtube"),
                (t["world"] == "studio") & (real | ~t["voice"].isin(learn))))
    for v in voices:
        for gone, stays in (("youtube", "studio"), ("studio", "youtube")):
            out.append(("new world", f"{gone} and {v}", allowed & (k["world"] == stays) & (k["voice"] != v),
                        (t["world"] == gone) & (real | (t["voice"] == v))))
    return [(a, b, np.asarray(c), np.asarray(d)) for a, b, c, d in out]


def right(y: np.ndarray, s: np.ndarray, cut: float = 0.0) -> float:
    """Average of the share of fakes caught and the share of real clips left alone, in percent."""
    return float(50 * ((s[y == 1] > cut).mean() + (s[y == 0] <= cut).mean()))


def equal_error(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    false, hit, cuts = roc_curve(y, s, drop_intermediate=False)
    i = int(np.argmin(np.abs(false - (1 - hit))))
    return float(50 * (false[i] + 1 - hit[i])), float(cuts[i])
