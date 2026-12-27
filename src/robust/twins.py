"""Make a machine-made twin of every real clip.

A twin has the same speaker, words, room, length and loudness as its real clip. Only the last step of a voice
generator is different, so a model trained on the pair cannot use where the clip came from.

    python -m src.robust.twins voice_changer griffin_lim hifigan univnet vocos encodec
"""
from __future__ import annotations

import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

from src.robust.clips import RAW, WORKERS, load, save
from src.robust.sound import RATE, set_loudness

MOST = {"YouTube": 40, "LibriSpeech": 10}
MOST_PER_TOOL = 100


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


def sound_of(where: tuple[str, int]) -> np.ndarray:
    sound, table = _cache(where[0])
    return np.asarray(sound[table["start"][where[1]]: table["end"][where[1]]])


_tables: dict = {}


def _cache(name: str):
    if name not in _tables:
        _tables[name] = load(name)
    return _tables[name]


def mel_bank(bands: int, size: int, rate: int, low: float, high: float) -> np.ndarray:
    hz = 700 * (10 ** (np.linspace(2595 * np.log10(1 + low / 700), 2595 * np.log10(1 + high / 700), bands + 2) / 2595) - 1)
    f = np.fft.rfftfreq(size, 1 / rate)
    up = (f - hz[:-2, None]) / np.diff(hz)[:-1, None]
    down = (hz[2:, None] - f) / np.diff(hz)[1:, None]
    return np.maximum(0, np.minimum(up, down))


def voice_changer(where: tuple[str, int]) -> np.ndarray:
    """Move the pitch and the voice shape by 2 to 5 semitones and keep the speed."""
    import av

    rng = np.random.default_rng(where[1])
    x = sound_of(where)
    factor = 2 ** (rng.choice([-1, 1]) * rng.uniform(2, 5) / 12)
    graph = av.filter.Graph()
    chain = [graph.add_abuffer(sample_rate=RATE, format="flt", layout="mono"),
             graph.add("asetrate", str(int(RATE * factor))), graph.add("aresample", str(RATE)),
             graph.add("atempo", f"{1 / factor:.5f}"), graph.add("aformat", "sample_fmts=flt"), graph.add("abuffersink")]
    for a, b in zip(chain, chain[1:]):
        a.link_to(b)
    graph.configure()
    frame = av.AudioFrame.from_ndarray(x[None].astype(np.float32), format="flt", layout="mono")
    frame.sample_rate = RATE
    chain[0].push(frame)
    chain[0].push(None)
    parts = []
    while True:
        try:
            parts.append(chain[-1].pull().to_ndarray()[0])
        except (av.error.EOFError, av.error.BlockingIOError):
            break
    return np.concatenate(parts)


def make(voice: str) -> None:
    where, started = real_clips(), time.time()
    if voice == "voice_changer":
        with get_context("spawn").Pool(WORKERS) as pool:
            made = pool.map(voice_changer, where, chunksize=16)
    else:
        from src.robust.generators import GENERATORS

        speak = GENERATORS[voice]()
        made = [speak(sound_of(w), RATE, seed=w[1]) for w in where]
    sounds = []
    for w, y in zip(where, made):
        size = len(sound_of(w))
        sounds.append(set_loudness(np.pad(y, (0, max(0, size - len(y))))[:size]))
    base = pd.DataFrame([_cache(t)[1].loc[i, ["clip", "source", "recording"]] for t, i in where]).reset_index(drop=True)
    save(f"twins_{voice}", sounds, base.assign(fake=1, voice=voice, table=[t for t, _ in where], row=[i for _, i in where]))
    print(f"{voice}: {len(where)} twins in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        make(name)
