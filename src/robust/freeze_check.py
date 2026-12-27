"""Did the detector change after it was frozen? The same clips through the code of the freeze commit and today's code.

    python -m src.robust.freeze_check

After the freeze (7f810c6) one step in features.py was rewritten: padding is zeroed by multiplying and not by an index,
because the index broke on a full GPU. Clips of different lengths are mixed in every batch here, so that step is used
far more than in a normal run.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import types

import numpy as np
import pandas as pd

from src.robust import features
from src.robust.clips import RESULTS, ROOT, load
from src.robust.score import DETECTOR, _window, rate
from src.robust.features import windows
from src.robust.sound import level
from src.robust.twins import sound_of

FREEZE = "7f810c6"
BATCH = 16


def at_freeze(path: str) -> bytes:
    return subprocess.run(["git", "show", f"{FREEZE}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


def frozen_code() -> types.ModuleType:
    module = types.ModuleType("features_at_freeze")
    exec(compile(at_freeze("src/robust/features.py").decode(), f"features.py at {FREEZE}", "exec"), module.__dict__)
    return module


def scores(listener, jobs: list, sounds: list[np.ndarray]) -> np.ndarray:
    """One score per clip, the average over its windows, as in score.py."""
    out = []
    for k in range(0, len(sounds), BATCH):
        for attempt in range(4):
            try:
                out.append(rate(listener(sounds[k: k + BATCH])))
                break
            except RuntimeError:
                if attempt == 3:
                    raise
    return pd.Series(np.concatenate(out)).groupby([f"{n}/{i}" for n, i, _ in jobs], sort=False).mean().to_numpy()


class PaddingLeftIn(features.Listener):
    """A control. It hears the silence after a short clip as if it were part of the clip, so the check has to notice."""

    def _average(self, x: np.ndarray, real: np.ndarray) -> np.ndarray:
        return super()._average(x, np.ones_like(real))


def gap(a: np.ndarray, b: np.ndarray) -> dict:
    return {"clips": len(a), "largest difference in the final score": round(float(np.abs(a - b).max()), 7),
            "typical difference": round(float(np.abs(a - b).mean()), 5),
            "clips whose verdict changes": int(((a > 0) != (b > 0)).sum())}


def main(each: int = 16) -> None:
    rng, jobs, official = np.random.default_rng(0), [], []
    for name in ("unseen", "third"):
        saved = pd.read_csv(RESULTS / f"{name}_clips.csv")
        for fake in (0, 1):
            for i in rng.choice(np.flatnonzero(saved["fake"] == fake), each, replace=False):
                jobs += [(name, int(i), k) for k in range(len(windows(level(sound_of((name, int(i)))))))]
                official.append(float(saved["score"][i]))
    sounds = [_window(j)[: features.BUCKETS[-1]] for j in jobs]
    old = frozen_code().Listener()
    assert hasattr(old, "pooled") and not hasattr(features.Listener, "pooled"), "both sides would run the same code"
    before = scores(old, jobs, sounds)
    listener = features.Listener()
    now, again = scores(listener, jobs, sounds), scores(listener, jobs, sounds)
    broken = scores(PaddingLeftIn(), jobs, sounds)
    lengths = [len(s) / 16000 for s in sounds]

    second = pd.read_csv(RESULTS / "second_clips.csv")["score"].to_numpy()
    jobs2 = [("second", i, k) for i in range(len(second)) for k in range(len(windows(level(sound_of(("second", i))))))]
    now2 = scores(listener, jobs2, [_window(j)[: features.BUCKETS[-1]] for j in jobs2])

    same = {p: hashlib.sha256(at_freeze(p)).hexdigest() == hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in ("results/robust/detector.npz", "results/robust/recipe.json", "src/robust/sound.py", "src/robust/generators.py",
                      "src/robust/exams.py", "src/robust/features.py")}
    out = {"identical to the freeze commit": same, "spread of the scores between clips": round(float(now.std()), 2),
           "clip lengths in the batches, seconds": [round(min(lengths), 1), round(max(lengths), 1)],
           "code at the freeze against today's code": gap(before, now), "today's code, run twice": gap(now, again),
           "control, padding left in on purpose": gap(now, broken),
           "official scores against today's code": gap(np.array(official), now),
           "second dataset, scored at the freeze, against today's code": gap(second, now2)}
    (RESULTS / "freeze_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
