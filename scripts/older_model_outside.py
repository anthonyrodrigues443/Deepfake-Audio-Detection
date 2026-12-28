"""How does my older model do on the two outside tests?

This is the model that the app ran until December 2026. It runs here as it did there: it hears the first 1.5 seconds of a
clip and gives a number from 0 to 1, and 0.5 or more means fake. The clips are the ones the new detector was scored on, so
the two can be compared. It writes the number of every clip to results/older_model_outside.csv.

    python -m src.train
    python -m src.robust.downloads in-the-wild deep-voice
    python -m scripts.older_model_outside
"""
import io
from pathlib import Path

import pandas as pd
import soundfile as sf

from src.data_pipeline import to_fixed_mono
from src.predict import DEFAULT_THRESHOLD, predict_array
from src.robust.score import READERS, spread

RESULTS = Path(__file__).resolve().parents[1] / "results"
TESTS = {"In-the-Wild": "unseen", "DEEP-VOICE": "third"}


def summary(fake: pd.Series, called_fake: pd.Series) -> dict:
    caught, left_alone = 100 * called_fake[fake].mean(), 100 * (~called_fake)[~fake].mean()
    return {"fakes caught %": caught, "real voices left alone %": left_alone, "balanced accuracy %": (caught + left_alone) / 2}


def main() -> None:
    clips, rows = [], []
    for dataset, name in TESTS.items():
        sounds, table = READERS[name]()
        said = [predict_array(to_fixed_mono(*sf.read(io.BytesIO(sound), dtype="float32"))).fake_probability for sound in sounds]
        table = table.assign(dataset=dataset, fake_probability=said)
        clips.append(table[["dataset", "clip", "fake", "fake_probability"]])
        fake, new = table["fake"] == 1, pd.read_csv(RESULTS / "robust" / f"{name}_clips.csv")
        low, high = spread(table.assign(score=table["fake_probability"] - DEFAULT_THRESHOLD))
        rows += [{"dataset": dataset, "model": "older model", **summary(fake, table["fake_probability"] >= DEFAULT_THRESHOLD),
                  "95% range of balanced accuracy": f"{low} to {high}"},
                 {"dataset": dataset, "model": "new detector", **summary(new["fake"] == 1, new["score"] > 0)}]
    pd.concat(clips).round(4).to_csv(RESULTS / "older_model_outside.csv", index=False)
    print(pd.DataFrame(rows).round(1).to_string(index=False, na_rep=""))


if __name__ == "__main__":
    main()
