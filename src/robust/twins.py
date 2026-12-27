"""Make a machine-made twin of every real clip.

A twin has the same speaker, words, room, length and loudness as its real clip. Only the last step of a voice
generator is different, so a model trained on the pair cannot use where the clip came from.

    python -m src.robust.twins hifigan univnet vocos encodec

Two cheaper ways of making twins, Griffin-Lim and a plain pitch changer, were tried first. They made the exams worse.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

from src.robust.clips import load, save
from src.robust.sound import set_loudness

MOST = {"YouTube": 40, "LibriSpeech": 10}
MOST_PER_TOOL = 100
_tables: dict = {}


def sound_of(where: tuple[str, int]) -> np.ndarray:
    name, row = where
    if name not in _tables:
        _tables[name] = load(name)
    sound, table = _tables[name]
    return np.asarray(sound[table["start"][row]: table["end"][row]])


def used_rows(name: str) -> np.ndarray:
    """At most 40 clips per video, 10 per reader and 100 per speech tool, so that no source drowns the others."""
    table = load(name)[1]
    table = table[~table["copy"]]
    fake = table["fake"] == 1
    count = table.groupby(np.where(fake, table["source"], table["recording"])).cumcount()
    return table.index[count < np.where(fake, MOST_PER_TOOL, table["source"].map(MOST).fillna(0))].to_numpy()


def real_clips() -> list[tuple[str, int]]:
    """(table, row) of every real clip in use. Each one gets a twin from every voice generator."""
    first = load("first")[1]
    return [("first", int(i)) for i in used_rows("first") if first["fake"][i] == 0] + [
        ("librispeech", int(i)) for i in used_rows("librispeech")]


def make(voice: str) -> None:
    from src.robust.generators import GENERATORS

    where, started, speak = real_clips(), time.time(), GENERATORS[voice]()
    sounds = []
    for w in where:
        x = sound_of(w)
        y = speak(x, seed=w[1])
        sounds.append(set_loudness(np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]))
    base = pd.concat([load(name)[1].loc[[i for n, i in where if n == name], ["clip", "source", "recording"]]
                      for name in ("first", "librispeech")], ignore_index=True)
    save(f"twins_{voice}", sounds, base.assign(fake=1, voice=voice, table=[t for t, _ in where], row=[i for _, i in where]))
    print(f"{voice}: {len(where)} twins in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        make(name)
