"""The app must say what the command line says, and what the saved results say about its limits.

A stand-in answers for the speech model, so these tests need no downloads. The last one uses the real model, if it is here.
"""
import io
import runpy
import sys
import wave
import zlib

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("av")
pytest.importorskip("streamlit")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from src.robust.downloads import FILES, place  # noqa: E402
from src.robust.features import windows  # noqa: E402
from src.robust.sound import RATE  # noqa: E402
from tests.test_readme import DEEP, PROJ, README, WILD  # noqa: E402

MODELS = ("xls-r-300m", "speecht5_hifigan", "vocos-mel-24khz")


class StandIn:
    """Answers in the shape of the speech model. The same sound always gets the same made-up numbers."""

    def __call__(self, sounds):
        seeds = [zlib.crc32(s.tobytes()) for s in sounds]
        return np.stack([np.random.default_rng(seed).normal(scale=3, size=(3, 10, 1024)) for seed in seeds]).astype(np.float32)


def open_app() -> AppTest:
    st.cache_data.clear()
    st.cache_resource.clear()
    app = AppTest.from_file(str(PROJ / "app.py"), default_timeout=120).run()
    assert not app.exception
    return app


@pytest.fixture
def app(monkeypatch) -> AppTest:
    monkeypatch.setattr("src.robust.downloads.whole", lambda *_: True)
    monkeypatch.setattr("src.robust.features.Listener", StandIn)
    yield open_app()
    st.cache_resource.clear()


def tone(seconds: float, loudness: float = 0.3) -> bytes:
    sound = loudness * np.sin(2 * np.pi * 200 * np.arange(int(seconds * RATE)) / RATE)
    file = io.BytesIO()
    with wave.open(file, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes((sound * 32767).astype("<i2").tobytes())
    return file.getvalue()


def verdict(app: AppTest, clip: bytes, how: str = "file_uploader") -> tuple[str, str]:
    getattr(app, how)[0].set_value(("clip.wav", clip, "audio/wav")).run()
    assert not app.exception
    score = next(m.value for m in app.markdown if m.value.startswith("Score"))
    assert "%" not in score and "It is not a percentage or a chance." in score
    return app.header[0].value.removeprefix("This sounds like a "), score.split("**")[1]


@pytest.fixture
def command_line(monkeypatch, tmp_path, capsys):
    def check(clip: bytes) -> tuple[str, str]:
        file = tmp_path / "clip.wav"
        file.write_bytes(clip)
        monkeypatch.setattr(sys, "argv", ["check.py", str(file)])
        runpy.run_path(str(PROJ / "src" / "robust" / "check.py"), run_name="__main__")
        return tuple(capsys.readouterr().out.split()[:2])
    return check


@pytest.mark.parametrize("how", ["file_uploader", "audio_input"])
def test_the_app_says_what_the_command_line_says(app, command_line, how):
    clips = [tone(seconds) for seconds in np.linspace(2.2, 20, 20)]
    said = [verdict(app, clip, how) for clip in clips]
    assert said == [command_line(clip) for clip in clips]
    assert {word for word, _ in said} == {"machine", "person"}


@pytest.mark.parametrize("score, says", [(0.004, ("machine", "+0.00")), (0.0, ("person", "+0.00")), (-0.004, ("person", "-0.00"))])
def test_both_turn_at_zero(app, command_line, monkeypatch, score, says):
    for module in ("score", "check"):
        monkeypatch.setattr(f"src.robust.{module}.rate", lambda _: np.array([score]))
    assert verdict(app, tone(3)) == command_line(tone(3)) == says


@pytest.mark.parametrize("clip", [tone(3, loudness=0), tone(0), b"this is not a sound file"])
def test_no_verdict_if_there_is_nothing_to_hear(app, clip):
    app.file_uploader[0].set_value(("clip.wav", clip, "audio/wav")).run()
    assert not app.exception and not app.header
    assert app.warning[0].value == "I hear no speech in this file, so there is no verdict."


def test_a_short_clip_gets_a_warning(app):
    verdict(app, tone(1.5))
    assert app.warning[0].value == "This clip has only 1.5 seconds of speech without the pauses. Do not rely on this verdict."
    verdict(app, tone(2.5))
    assert not app.warning


def test_it_asks_for_the_model_files_first(monkeypatch, tmp_path):
    monkeypatch.setattr("src.robust.downloads.RAW", tmp_path)
    app = open_app()
    assert app.code[0].value == f"python -m src.robust.downloads {' '.join(MODELS)}"
    assert f"{app.code[0].value}   # 1.4 GB, once" in README and "(1.4 GB, once)" in app.error[0].value
    assert not app.file_uploader


def test_limits_and_scores_are_the_saved_ones(app):
    page = "\n".join(m.value for m in app.markdown)
    for name, test in (("In-the-Wild, internet clips", WILD), ("DEEP-VOICE, AI voice swaps", DEEP)):
        assert f"| {name} | {len(test.clips):,} | {test.caught:.1f}% | {test.left_alone:.1f}% | {test.balanced:.1f}% |" in page
    assert "| Fakes caught | Real voices left alone | Balanced accuracy |" in page
    hour = np.zeros(3600 * RATE, dtype=np.float32)
    assert f"at least two seconds of speech, and it listens to {sum(map(len, windows(hour))) // RATE} seconds at most." in page
    assert "It still misses about 1 in 4 AI voice swaps in one outside test." in page and round(100 / (100 - DEEP.caught)) == 4
    short = pd.read_csv(PROJ / "results" / "short_clips.csv").iloc[0]
    assert f"it was wrong on {100 * short.real_called_fake / short.real:.0f}% of the real clips of two seconds or less." in page
    assert "A verdict is not proof against anyone." in page


def test_the_closer_to_zero_the_more_often_it_is_wrong():
    for test in (WILD, DEEP):
        distance = pd.cut(test.clips["score"].abs(), [0, 0.25, 0.5, 0.75, 1, np.inf], right=False)
        wrong = (test.called_fake != test.fake).groupby(distance, observed=True).mean()
        assert len(wrong) == 5 and wrong.is_monotonic_decreasing


def test_the_two_clips_in_the_readme():
    sounds = place("in-the-wild", FILES["in-the-wild"][2][0][0])
    if not all(place(name, file).exists() for name in (*MODELS, "in-the-wild") for file, _, _ in FILES[name][2]):
        pytest.skip("needs the model files and In-the-Wild, see src/robust/downloads.py")
    import pyarrow.parquet as pq

    names = {"2121.wav": "real.flac", "990.wav": "fake.flac"}
    clips = pq.read_table(sounds, columns=["path", "audio"], filters=[("path", "in", list(names))]).to_pylist()
    app = open_app()
    for clip in clips:
        says, score = verdict(app, clip["audio"]["bytes"])
        assert f"\n{says:7}  {score}  {names[clip['path']]}\n" in README
    assert len(clips) == 2
    st.cache_resource.clear()
