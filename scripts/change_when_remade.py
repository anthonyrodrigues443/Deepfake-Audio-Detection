"""Do real voices change more than fakes when a vocoder re-makes them?

The detector compares every clip with two re-made copies of itself. This measures how far each clip of the two outside
tests moves: the distance between what the speech model hears in the clip and in the copy, averaged over the layers the
detector uses. It reads the features that src.robust.score saves, so no model runs, and writes
results/change_when_remade.csv.

    python -m src.robust.score unseen third
    python -m scripts.change_when_remade
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.robust.choose import RECIPE
from src.robust.exams import VIEWS, view
from src.robust.score import heard

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    rows = []
    for name, dataset in (("unseen", "In-the-Wild"), ("third", "DEEP-VOICE")):
        sound, clip = heard(name)
        fake = pd.read_csv(RESULTS / "robust" / f"{name}_clips.csv")["fake"] == 1
        for how in VIEWS[1:]:
            moved = np.mean([np.linalg.norm(view(sound, layer, how), axis=1) for layer in RECIPE["layers"]], axis=0)
            change = pd.Series(moved).groupby(clip).mean()
            rows.append({"dataset": dataset, "remade_by": how.removeprefix("against "), "real_middle": change[~fake].median(),
                         "fake_middle": change[fake].median(), "real_changes_more_in_pairs_percent": 100 * roc_auc_score(~fake, change)})
    table = pd.DataFrame(rows).round(2)
    table.to_csv(RESULTS / "change_when_remade.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
