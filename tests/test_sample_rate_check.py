"""Tests for src/sample_rate_check.py: the converter does what it says, and the saved values are what the docs say.

None of them needs librosa or the raw audio. The one that needs ffmpeg is skipped without it.
"""
import io
import shutil
import wave

import numpy as np
import pytest

from src.clean_eval import arr, different_clips, files, signals as signal_names
from src.numpy_signals import RATE, signals, top_band
from src.sample_rate_check import CD_RATE, ffmpeg, rate_and_channels, to_16k, to_44k

CLIPS = files()
BAND = signal_names()[0].index("spec_contrast6_mean")


def tone(hz: float, rate: int) -> np.ndarray:
    return np.sin(2 * np.pi * hz * np.arange(rate) / rate)


def strength(x: np.ndarray) -> float:
    return np.sqrt(2 * (x[2000:-2000] ** 2).mean())


def wav(x: np.ndarray) -> bytes:
    file = io.BytesIO()
    with wave.open(file, "wb") as f:
        f.setparams((1, 2, CD_RATE, 0, "NONE", "not compressed"))
        f.writeframes((32767 * x).astype("<i2").tobytes())
    return file.getvalue()


@pytest.mark.parametrize("hz, kept", [(1000, 1.0), (7300, 1.0), (7655, 0.5), (7950, 0.0)])
def test_the_step_to_16k_empties_the_slice_below_8k(hz, kept):
    assert strength(to_16k(tone(hz, CD_RATE))) == pytest.approx(kept, abs=0.01)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_ffmpeg_does_not_empty_the_slice():
    assert strength(ffmpeg(wav(tone(7950, CD_RATE)), "-ar", str(RATE))) == pytest.approx(1 / 3, abs=0.03)


@pytest.mark.parametrize("hz", [1000, 7300, 7655, 7900])
def test_turning_it_into_44k_leaves_the_sound_alone(hz):
    assert strength(to_44k(tone(hz, RATE))) == pytest.approx(1.0, abs=0.01)


def test_plain_noise_gets_the_mark_too():
    """There is no voice in noise, real or AI. It looks real as soon as it goes through the step."""
    noise = 0.1 * np.random.default_rng(0).normal(size=4 * RATE)
    assert top_band(noise) < 20
    assert top_band(to_16k(to_44k(noise))) > 35


def test_all_303_signals_are_there_and_finite():
    values = signals(0.1 * np.random.default_rng(1).normal(size=2 * RATE))
    assert values.shape == (len(signal_names()[0]),) and np.isfinite(values).all()


def test_sample_rate_is_read_from_the_header():
    assert rate_and_channels(wav(np.zeros(10))) == (44100, 1)
    flac = b"fLaC" + bytes(14) + (16000 << 44 | 1 << 41 | 23 << 36).to_bytes(8, "big")
    assert rate_and_channels(flac) == (16000, 2)


def test_files_are_what_the_readme_says():
    assert CLIPS.groupby("label")["sample_rate"].agg(["min", "max", "size"]).to_dict("index") == {
        "AI": {"min": 16000, "max": 16000, "size": 933}, "real": {"min": 44100, "max": 44100, "size": 933}}


def test_labels_and_copies_agree_with_the_saved_arrays():
    y = arr("phase1_y.npy")
    assert ((CLIPS["label"] == "AI") == (y == 1)).all()
    _, kept = different_clips(arr("phase1_X.npy"), np.arange(len(y)))
    assert (np.flatnonzero(CLIPS["copy"] == "no") == kept).all()


def test_values_are_as_close_to_the_saved_ones_as_the_docstring_says():
    gap = (CLIPS["as_is"] - arr("phase1_X.npy")[:, BAND]).abs()
    ai, real = gap[CLIPS["label"] == "AI"], gap[CLIPS["label"] == "real"]
    assert ai.max() < 0.001
    assert real.median() == pytest.approx(0.03, abs=0.005) and real.max() == pytest.approx(0.76, abs=0.005)
    middle = CLIPS[CLIPS["copy"] == "no"].groupby("label")["as_is"].median()
    assert middle.round(1).to_dict() == {"AI": 16.4, "real": 38.8}


def test_saved_files_hold_the_same_signal():
    assert np.abs(arr("sample_rate_check_signals.npy")[:, BAND] - CLIPS["same_step"]).max() < 0.001
