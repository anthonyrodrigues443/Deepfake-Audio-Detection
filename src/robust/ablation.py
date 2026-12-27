"""What made the difference: the same speech model and the same head, with parts of the fix taken away.

    python -m src.robust.ablation

Runs after the frozen detector has been scored. Nothing here feeds back into the detector.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.robust.choose import LEARN, RECIPE, VERSIONS, VOICES, names
from src.robust.clips import RESULTS, load
from src.robust.exams import VIEWS, Cells, equal_error, read, right, view
from src.robust.score import heard

TRAINING = {
    "first dataset only": lambda k: (k["voice"] == "") & (k["world"] == "youtube"),
    "and real LibriSpeech voices": lambda k: k["voice"] == "",
    "and fake twins": lambda k: k["voice"].isin([*LEARN, ""]),
}


def main(datasets: tuple[str, ...] = ("second", "unseen", "third")) -> None:
    sound, t = read(names(VOICES), VERSIONS)
    new = {name: heard(name) for name in datasets}
    totals: dict[tuple, list] = {}
    for how in VIEWS:
        for layer in RECIPE["layers"]:
            cells = Cells.of(view(sound, layer, how), t, RECIPE["rough_weight"])
            for training, keep in TRAINING.items():
                head = cells.fit(np.asarray(keep(cells.keys), dtype=bool), RECIPE["ridge"], RECIPE["twin_share"])
                for name, (found, clip) in new.items():
                    s = pd.Series(head(view(found, layer, how))).groupby(clip).mean().to_numpy()
                    totals.setdefault((name, training, how), []).append(s)
    rows = []
    for name in datasets:
        y = load(name)[1]["fake"].to_numpy()
        for training in TRAINING:
            both = {how: np.mean(totals[name, training, how], 0) for how in VIEWS}
            for how, s in (*both.items(), ("all views", np.mean(list(both.values()), 0))):
                rows.append({"dataset": name, "training": training, "view": how, "equal error rate %": equal_error(y, s)[0],
                             "auroc": roc_auc_score(y, s), "right %": 100 * ((s > 0) == (y == 1)).mean(), "balanced accuracy %": right(y, s)})
    table = pd.DataFrame(rows).round(3)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "ablation.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
