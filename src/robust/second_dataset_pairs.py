"""The 50 "fakes" of the second dataset are its own 50 real clips, turned up. This script shows it.

    python -m src.robust.second_dataset_pairs

fakeN_k is speakerM_k with M = N + 1 (and fake5 is speaker1). For every pair it measures how much of the sound wave
is the same, then does the same for real clips and copies that really were made by a machine.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.signal import coherence

from src.robust.clips import RAW, RESULTS, load, parquet_clips
from src.robust.sound import RATE, band_limit, decode
from src.robust.twins import sound_of

SOURCE = {1: 2, 2: 3, 3: 4, 4: 5, 5: 1}
SPEECH = (80, 7000)


def same_wave(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    n = min(len(a), len(b))
    a, b = band_limit(a[:n]), band_limit(b[:n])
    f, shared = coherence(a, b, RATE, nperseg=512)
    frames = [x[: n // 320 * 320].reshape(-1, 320) for x in (a, b)]
    gain = (frames[0] * frames[1]).sum(1) / ((frames[1] ** 2).sum(1) + 1e-9)
    left = ((frames[0] - gain[:, None] * frames[1]) ** 2).sum()
    return {"wave match": float(np.corrcoef(a, b)[0, 1]),
            "shared part of the speech band": float(shared[(f >= SPEECH[0]) & (f <= SPEECH[1])].mean()),
            "left over after undoing the volume, dB": float(10 * np.log10(left / (a ** 2).sum())),
            "louder by, dB": float(20 * np.log10(a.std() / b.std()))}


def main() -> None:
    blobs, clips, _ = parquet_clips(RAW / "hemg")
    sound = {c.removesuffix(".wav"): decode(b) for c, b in zip(clips, blobs)}
    pairs = pd.DataFrame([{"fake": f"fake{f}_{k}", "real": f"speaker{s}_{k}", **same_wave(sound[f"fake{f}_{k}"], sound[f"speaker{s}_{k}"])}
                          for f, s in SOURCE.items() for k in range(1, 11)])
    others = [same_wave(sound[f"fake{f}_{k}"], sound[f"speaker{s}_{k}"])["wave match"]
              for f in SOURCE for s in range(1, 6) if s != SOURCE[f] for k in range(1, 11)]
    machine = {}
    for voice in ("hifigan", "univnet", "vocos", "encodec"):
        t = load(f"twins_{voice}")[1]
        rows = np.random.default_rng(0).permutation(len(t))[:50]
        machine[voice] = pd.DataFrame([same_wave(sound_of((f"twins_{voice}", int(i))), sound_of((t["table"][i], int(t["row"][i])))) for i in rows])

    def middle(d: pd.DataFrame) -> dict:
        numbers = d.select_dtypes("number")
        return {c: {"middle": round(float(numbers[c].median()), 2), "lowest": round(float(numbers[c].min()), 2),
                    "highest": round(float(numbers[c].max()), 2)} for c in numbers}

    out = {"second dataset, its fakes against their real source (50 pairs)": middle(pairs),
           "second dataset, its fakes against other real clips, highest wave match": round(max(others), 2),
           **{f"real clips against copies made by {v} (50 pairs)": middle(d) for v, d in machine.items()}}
    RESULTS.mkdir(parents=True, exist_ok=True)
    pairs.round(3).to_csv(RESULTS / "second_dataset_pairs.csv", index=False)
    (RESULTS / "second_dataset_pairs.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
