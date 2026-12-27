"""Checks on the parts of src/robust that would quietly make a score too good. No downloads needed."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("av")

from src.robust import score  # noqa: E402
from src.robust.exams import Cells, exams  # noqa: E402
from src.robust.giveaways import best_cut  # noqa: E402
from src.robust.sound import RATE, compress, frame_level_db, level, roughen  # noqa: E402


def speech_like(seconds: float = 3.0, seed: int = 0) -> np.ndarray:
    rng, t = np.random.default_rng(seed), np.arange(int(seconds * RATE)) / RATE
    voice = sum(np.sin(2 * np.pi * 140 * k * t + rng.uniform(0, 6)) / k for k in range(1, 20))
    return (0.1 * voice * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def test_level_removes_loudness_and_outer_silence():
    x = speech_like()
    quiet_and_padded = np.r_[np.zeros(RATE), 0.05 * x, np.zeros(RATE)].astype(np.float32)
    a, b = level(x), level(quiet_and_padded)
    assert abs(len(a) - len(b)) < 0.1 * RATE
    assert np.sqrt((a ** 2).mean()) == pytest.approx(np.sqrt((b ** 2).mean()), rel=0.05)


def test_level_empties_the_top_of_the_band():
    x = level(np.random.default_rng(0).standard_normal(3 * RATE).astype(np.float32))
    power = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    assert power[f > 7200].mean() < 1e-5 * power[(f > 500) & (f < 6000)].mean()


def test_a_twin_is_cut_where_its_real_clip_is_cut():
    real = np.r_[np.zeros(RATE // 2), speech_like(), np.zeros(RATE), speech_like(seed=1)].astype(np.float32)
    twin = (real + 0.01 * np.random.default_rng(1).standard_normal(len(real))).astype(np.float32)
    assert len(level(twin, real)) == len(level(real))


def test_same_seed_gives_real_and_twin_the_same_treatment():
    x = level(speech_like())
    assert np.array_equal(roughen(x, 7), roughen(x, 7))
    assert len(roughen(x, 7)) == len(x)


@pytest.mark.parametrize("codec,kbps", [("mp3", 64), ("aac", 64), ("opus", 32)])
def test_compressed_sound_stays_lined_up(codec, kbps):
    x = level(speech_like())
    a, b = frame_level_db(x), frame_level_db(compress(x, codec, kbps))
    assert len(a) == len(b) and np.corrcoef(a, b)[0, 1] > 0.8


def test_best_cut():
    assert best_cut(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 0, 1, 1])) == 1.0
    assert best_cut(np.array([4.0, 3.0, 2.0, 1.0]), np.array([0, 0, 1, 1])) == 1.0


def clips_of_every_kind() -> pd.DataFrame:
    real = [dict(fake=0, source=s, world=w, voice="", tool="", twin=False, recording=f"{w}{i}", fold=i % 3)
            for s, w in (("YouTube", "youtube"), ("LibriSpeech", "studio")) for i in range(6)]
    twins = [dict(c, fake=1, voice=v, twin=True) for c in real for v in ("one", "two", "three")]
    tools = [dict(fake=1, source=s, world="youtube", voice="", tool=s, twin=False, recording=s, fold=-1) for s in ("Polly", "Kokoro")]
    t = pd.DataFrame(real + twins + tools).assign(version=0)
    return t.assign(kind=t["fake"].astype(str) + t["voice"] + t["tool"] + t["world"])


def test_exams_never_train_on_what_they_test():
    t = clips_of_every_kind()
    for family, left_out, train, test in exams(t, t, learn=["one", "two"]):
        a, b = t[train], t[test]
        assert set(b["fake"]) == {0, 1}, (family, left_out)
        assert not set(a["recording"]) & set(b["recording"]), (family, left_out)
        assert not set(a["voice"]) & set(b["voice"]) - {""}, (family, left_out)
        assert "three" not in set(a["voice"]), (family, left_out)


def test_leaving_cells_out_equals_training_without_them():
    t = clips_of_every_kind()
    X = np.random.default_rng(0).standard_normal((len(t), 5)).astype(np.float32)
    cells = Cells.of(X, t)
    keep = (cells.keys["voice"] != "one").to_numpy()
    less = t[t["voice"] != "one"].reset_index(drop=True)
    alone = Cells.of(X[(t["voice"] != "one").to_numpy()], less)
    a, b = cells.fit(keep, 0.1), alone.fit(np.ones(len(alone.keys), dtype=bool), 0.1)
    assert np.allclose(a(X), b(X), atol=1e-4)


def test_second_dataset_is_read_the_right_way_round(monkeypatch):
    monkeypatch.setattr(score, "parquet_clips", lambda folder: ([b"", b""], ["fake1_1.wav", "speaker1_1.wav"], [0, 1]))
    table = score.read_second()[1]
    assert table["fake"].tolist() == [1, 0]
    assert table["recording"].tolist() == ["fake1", "speaker1"]
