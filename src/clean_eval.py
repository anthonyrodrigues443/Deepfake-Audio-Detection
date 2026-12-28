"""The scores of the models from May 2026 and the README's chart, made from the saved files.

It puts two mistakes from the first write-up right:

1. 216 of the dataset's 1,866 clips are exact copies of another clip, and the Phase 4 test clips came from
   the same rows as its training clips. Here every clip is different and is scored by a model that never saw it.
2. ``roc_curve`` skips some thresholds by default, which moved a few EERs by about half a point.

It also shows what the first models leaned on. Only the real clips were converted from 44.1 to 16 kHz, and that leaves
a mark. See ``same_step`` and ``first_models`` here, and src/sample_rate_check.py.

The notebooks score a second dataset (Hemg) too. This script does not, because that dataset has no AI clips in it.
See src/robust/second_dataset_pairs.py.

    python -m src.clean_eval      # several minutes, no audio or downloads
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.eer import compute_eer

RES = Path(__file__).resolve().parents[1] / "results"
SHUFFLES = 10


def different_clips(X: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Keep the first of every group of identical rows, in the original order."""
    _, first = np.unique(np.round(X, 5), axis=0, return_index=True)
    first.sort()
    return tuple(a[first] for a in (X, *others))


def cross_validated_scores(make_model, X: np.ndarray, y: np.ndarray, seed: int, groups=None) -> np.ndarray:
    """One score per clip, each from a model that was not trained on that clip, or on any clip in its group."""
    folds = StratifiedKFold if groups is None else StratifiedGroupKFold
    score = np.zeros(len(y))
    for train, test in folds(5, shuffle=True, random_state=seed).split(X, y, groups):
        score[test] = make_model().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return score


def single_cut(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Share of clips that one cut on one number sorts correctly, and where the cut is, half way between two clips."""
    values = np.unique(x)
    cuts = (values[:-1] + values[1:]) / 2
    share, cut = max((max(((x <= c) == (y == 1)).mean(), ((x > c) == (y == 1)).mean()), c) for c in cuts)
    return float(share), float(cut)


def right_and_wrong(y: np.ndarray, score: np.ndarray) -> dict:
    fake = score >= 0.5
    return {"clips": len(y), "right": int((fake == y).sum()), "fakes_caught": int(fake[y == 1].sum()),
            "fakes": int(y.sum()), "real_called_fake": int(fake[y == 0].sum()),
            "eer": 100 * compute_eer(y, score)[0], "roc_auc": roc_auc_score(y, score)}


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, random_state=42))


def forest(seed: int = 42, **settings):
    return RandomForestClassifier(n_estimators=300, n_jobs=3, random_state=seed, **settings)


def boosted_trees():
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=3, verbosity=0)


def arr(name: str) -> np.ndarray:
    return np.nan_to_num(np.load(RES / name))


def signals():
    """Names of the 303 hand-built signals, and which of them measure spectral contrast and prosody."""
    names = json.loads((RES / "phase1_feature_names.json").read_text())
    return (names, np.array(["contrast" in n for n in names]),
            np.array([n.startswith(("f0", "jitter", "shimmer", "voic")) for n in names]))


def hand_built():
    """Every different clip of the first dataset, as measured in Phase 1, with its row in the dataset.

    ``phase4_hc_train.npy`` is left out on purpose. Phase 4 changed those clips at random (noise, volume,
    shift, codec) before it measured them.
    """
    y = arr("phase1_y.npy").astype(int)
    return different_clips(arr("phase1_X.npy"), y, np.arange(len(y)))


def wav2vec2():
    """The clips that have saved wav2vec2 features, each one once, with its row in the first dataset."""
    row = json.loads((RES / "phase4_subset_idx.json").read_text())
    return different_clips(np.r_[arr("phase4_w2v2_train.npy"), arr("phase4_w2v2_test.npy")],
                           np.r_[arr("phase4_y_train.npy"), arr("phase4_y_test.npy")].astype(int),
                           np.r_[row["train_idx"], row["test_idx"]])


def files() -> pd.DataFrame:
    """Every clip of the dataset, in its order, as written by src.sample_rate_check."""
    return pd.read_csv(RES / "sample_rate_check.csv")


def recordings() -> np.ndarray:
    """What each clip was cut from. yt_0009_part_084.flac comes from yt_0009."""
    return files()["file"].str.extract(r"^([a-z]+_\d+)")[0].to_numpy()


def same_step() -> pd.DataFrame:
    """The signal in the chart, before and after both kinds of clips go through the same step.

    "Real side" is the side of the cut where the real clips are. The cut is the best one for the files as they are,
    rounded to one decimal. ``best_cut`` is the share of clips that the best possible cut would sort in that row.
    """
    clips = files().query("copy == 'no'")
    ai = (clips["label"] == "AI").to_numpy()
    cut = round(single_cut(clips["as_is"].to_numpy(), ai.astype(int))[1], 1)
    rows = []
    for how, column in (("As my project does it", "as_is"), ("AI clips turned into 44.1 kHz first", "same_step"),
                        ("Real clips converted by ffmpeg", "with_ffmpeg")):
        real_side = (clips[column] > cut).to_numpy()
        rows.append({"how": how, "cut": cut, "ai_on_real_side": real_side[ai].sum(), "ai": ai.sum(),
                     "real_on_real_side": real_side[~ai].sum(), "real": (~ai).sum(),
                     "best_cut": 100 * single_cut(clips[column].to_numpy(), ai.astype(int))[0]})
    return pd.DataFrame(rows)


def first_models(seed: int = 42) -> pd.DataFrame:
    """The two Phase 1 models, trained on the same clips as in May. Then both are trained again on the same clips after
    the same step for both kinds. Every clip has the empty slice then, so it no longer tells real from AI."""
    X, y, after = arr("phase1_X.npy"), arr("phase1_y.npy").astype(int), arr("sample_rate_check_signals.npy")
    rest, test = train_test_split(np.arange(len(y)), test_size=0.20, random_state=42, stratify=y)
    train, _ = train_test_split(rest, test_size=0.25, random_state=42, stratify=y[rest])
    own, own_after = ("test clips", X[test]), ("test clips after the same step", after[test])
    rows = []
    for name, model in (("Random forest", forest(seed, class_weight="balanced")), ("Logistic regression", logistic())):
        for trained, A, tests in ((name, X, (own, own_after)), (f"{name}, same step for both", after, (own_after,))):
            model.fit(A[train], y[train])
            rows += [{"model": trained, "scored_on": where, "trained_on": len(train),
                      **right_and_wrong(y[test], model.predict_proba(Z)[:, 1])} for where, Z in tests]
    return pd.DataFrame(rows)


def first_models_and_other_seeds() -> pd.DataFrame:
    """The table above, and the lowest and highest counts with ten other random seeds. Only the forest uses the seed."""
    table, others = first_models(), pd.concat([first_models(seed) for seed in range(10)]).groupby(level=0)
    for count in ("right", "fakes_caught", "real_called_fake"):
        table[f"{count}_low"], table[f"{count}_high"] = others[count].min(), others[count].max()
    return table


def same_dataset() -> pd.DataFrame:
    """Each clip of the dataset once. Many clips are cut from the same recording, so the last three rows keep
    each recording whole, all in training or all in the test. The last one also puts both kinds of clips through
    the same step, so it shows what is left without the mark."""
    _, contrast, prosody = signals()
    X, y, row = hand_built()
    W, w, w_row = wav2vec2()
    source, after = recordings(), arr("sample_rate_check_signals.npy")[row]
    rows = []
    for name, model, A, b, reported, groups in (
            ("Frozen wav2vec2 + logistic head", logistic, W, w, 1.11, None),
            ("Random forest, all 303 signals", forest, X, y, 0.0, None),
            ("XGBoost, all but spectral contrast", boosted_trees, X[:, ~contrast], y, 1.07, None),
            ("XGBoost, spectral contrast only", boosted_trees, X[:, contrast], y, 0.0, None),
            ("XGBoost, prosody only", boosted_trees, X[:, prosody], y, 22.73, None),
            ("Frozen wav2vec2, recordings kept whole", logistic, W, w, None, source[w_row]),
            ("Random forest, recordings kept whole", forest, X, y, None, source[row]),
            ("Random forest, recordings kept whole, same step for both", forest, after, y, None, source[row])):
        scores = [cross_validated_scores(model, A, b, seed, groups) for seed in range(SHUFFLES)]
        e = np.array([100 * compute_eer(b, s)[0] for s in scores])
        rows.append({"model": name, "clips": len(b), "eer": e.mean(), "lowest": e.min(), "highest": e.max(),
                     "roc_auc": np.mean([roc_auc_score(b, s) for s in scores]),
                     "accuracy": 100 * np.mean([((s >= 0.5) == b).mean() for s in scores]), "first_reported": reported})
    return pd.DataFrame(rows)


def draw_chart(out: Path = RES / "clean_eval.png") -> None:
    """The one signal for every different clip, before and after the AI clips go through the same step."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clips, counts = files().query("copy == 'no'"), same_step()
    ai, cut = clips["label"] == "AI", counts["cut"][0]
    before, after = (f"{r.ai_on_real_side} of {r.ai}" for r in counts.iloc[:2].itertuples())
    ink, soft, faint, green, blue = "#1d2422", "#5b6762", "#e6eae8", "#2c7a57", "#7d8fd6"
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 13.5,
                         "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": soft})
    fig, panels = plt.subplots(2, 1, figsize=(10, 6.7), dpi=160)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.815, bottom=0.105, hspace=0.45)
    fig.text(0.02, 0.942, "Turned into 44.1 kHz, the AI clips look real too", size=21, weight="bold")
    fig.text(0.02, 0.897, f"One signal for each of the {len(clips):,} different clips. Taller means more clips.",
             color=soft)
    for ax, column, title, labels in (
            (panels[0], "as_is", f"Before: {before} AI clips are on the real side",
             ((green, "AI clips, 16 kHz files", 11, 245), (blue, "Real clips, 44.1 kHz files", 30.5, 245))),
            (panels[1], "same_step", f"After turning them into 44.1 kHz: {after} are on the real side",
             ((green, "The same AI clips, now 44.1 kHz", 11, 168),
              (blue, "Real clips, 44.1 kHz files", 11, 134)))):
        ax.hist([clips[column][ai], clips[column][~ai]], bins=np.arange(10, 49), stacked=True, color=[green, blue],
                rwidth=0.88, zorder=2)
        ax.set(xlim=(10, 48), ylim=(0, 300), xticks=[10, 20, 30, 40], yticks=[0, 100, 200])
        ax.set_title(title, loc="left", size=15.5, weight="bold", pad=9)
        ax.grid(axis="y", color=faint, linewidth=1, zorder=0)
        ax.tick_params(length=0, pad=6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c5cdc9")
        ax.axvline(cut, color=soft, linewidth=1.5, linestyle=(0, (5, 3)), zorder=3)
        ax.text(cut - 0.4, 289, "AI side", color=soft, ha="right", va="center")
        ax.text(cut + 0.4, 289, "real side", color=soft, va="center")
        for colour, text, x, height in labels:
            ax.scatter(x, height, s=85, marker="s", color=colour)
            ax.text(x + 0.6, height - 1, text, va="center")
    panels[1].set_xlabel("How far the strongest sound stands out from the weakest, 6.4 to 8 kHz")
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> None:
    for name, scores in (("clean_eval_same_step", same_step), ("clean_eval_first_models", first_models_and_other_seeds),
                         ("clean_eval", same_dataset)):
        table = scores().round(4)
        table.to_csv(RES / f"{name}.csv", index=False)
        print(table.to_string(index=False), "\n", flush=True)
    draw_chart()


if __name__ == "__main__":
    main()
