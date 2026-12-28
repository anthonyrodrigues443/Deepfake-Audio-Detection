"""Before DEEP-VOICE is scored: are its labels the right way round, and are its fakes really made by a machine?

    python -m src.robust.third_dataset_check

The second dataset failed exactly here. Its "fakes" shared 0.95 to 1.00 of their sound wave with a real clip.
No detector and no score is involved.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.robust.clips import RESULTS, WORK, decode_all, load, save
from src.robust.doubts import wave_match
from src.robust.score import READERS
from src.robust.sound import RATE, band_limit, frame_level_db


def loudness_match(a: np.ndarray, b: np.ndarray, most: int = 100) -> float:
    """Best match of the two loudness curves within a second. High when the words and the pace are the same."""
    a, b = (np.clip(e, np.percentile(e, 95) - 40, None) for e in (frame_level_db(a), frame_level_db(b)))
    n = min(len(a), len(b))
    return max(float(np.corrcoef(a[max(0, k): n + min(0, k)], b[max(0, -k): n - max(0, k)])[0, 1]) for k in range(-most, most + 1, 2))


def main(pairs: int = 400) -> None:
    if not (WORK / "third.parquet").exists():
        blobs, table = READERS["third"]()
        save("third", decode_all(blobs), table)
    sound, t = load("third")
    t["piece"] = t["clip"].str.extract(r"_frag(\d+)\.")[0].astype(int)
    word = t["clip"].str.split("/").str[0]
    real = t[t["fake"] == 0].set_index(["recording", "piece"])
    fakes = t[t["fake"] == 1].sample(frac=1, random_state=0)
    rows = []
    for _, f in fakes.iterrows():
        if (f["recording"], f["piece"]) not in real.index:
            continue
        r = real.loc[(f["recording"], f["piece"])]
        a, b = np.asarray(sound[f["start"]: f["end"]]), np.asarray(sound[r["start"]: r["end"]])
        if min(len(a), len(b)) > 2 * RATE:
            rows.append({"fake": f["clip"], "loudness match": loudness_match(a, b),
                         "wave match at the best shift": wave_match(band_limit(a), band_limit(b))})
        if len(rows) == pairs:
            break
    d = pd.DataFrame(rows)
    same_words = d[d["loudness match"] > 0.9]
    out = {"clips": {"real": int((t["fake"] == 0).sum()), "fake": int((t["fake"] == 1).sum())},
           "folder name against label": {f"{w}, label {k}": int(n) for (w, k), n in t.groupby([word, "fake"]).size().items()},
           "source recordings": sorted(t["recording"].unique()), "seconds per clip, middle": round(float(((t["end"] - t["start"]) / RATE).median()), 1),
           "fakes compared with the same piece number of their source": len(d),
           "pairs that clearly hold the same words at the same pace": len(same_words),
           "of all compared, sound wave still close to the source (above 0.6; a plain copy gives 0.9 or more)": int((d["wave match at the best shift"] > 0.6).sum()),
           "in those pairs": {c: {"middle": round(float(same_words[c].median()), 2), "highest": round(float(same_words[c].max()), 2)}
                              for c in ("loudness match", "wave match at the best shift")}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "third_dataset_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
