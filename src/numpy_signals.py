"""The 303 signals of audio_features.py, written with numpy and scipy only.

src.sample_rate_check uses them, so that check runs without librosa. The formulas, the order and the defaults
are the ones audio_features.py gets from librosa.

I checked them on the 933 AI clips, which need no converting, against results/phase1_X.npy. Every value is within
0.1% of that signal's spread, except for 18 pitch values in 5 clips.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dct, irfft, rfft
from scipy.signal import savgol_filter

RATE, SECONDS = 16000, 4
SIZE, HOP = 512, 160
LONG = 4 * SIZE
HZ = np.arange(SIZE // 2 + 1) * RATE / SIZE
WINDOW = np.pad(np.hanning(401)[:400], (SIZE - 400) // 2)


def first_seconds(y: np.ndarray) -> np.ndarray:
    y = y[: RATE * SECONDS]
    return np.pad(y, (0, RATE * SECONDS - len(y))).astype(np.float32)


def frames(y: np.ndarray, size: int, mode: str = "constant") -> np.ndarray:
    """One row for every 10 ms of sound, with that moment in the middle of the row."""
    return np.lib.stride_tricks.sliding_window_view(np.pad(y, size // 2, mode=mode), size)[::HOP]


def spectrum(y: np.ndarray) -> np.ndarray:
    """How strong each of the 257 frequencies is (rows) at each moment (columns)."""
    return np.abs(rfft(frames(first_seconds(y), SIZE) * WINDOW, axis=1)).T.astype(np.float32)


def decibels(x: np.ndarray) -> np.ndarray:
    x = 10 * np.log10(np.maximum(x, 1e-10))
    return np.maximum(x, x.max() - 80)


def contrast(S: np.ndarray) -> np.ndarray:
    """The strongest against the weakest frequencies in 7 bands. The last band is 6.4 to 8 kHz."""
    strong, weak = [], []
    for k in range(7):
        inside = np.flatnonzero((HZ >= (100 * 2**k if k else 0)) & (HZ <= 200 * 2**k))
        first, last = max(inside[0] - 1, 0), inside[-1]
        n = max(round(0.02 * (last - first + 1)), 1)
        band = np.sort(S[first: last + (k == 6)], axis=0)
        weak.append(band[:n].mean(axis=0))
        strong.append(band[-n:].mean(axis=0))
    return decibels(np.array(strong)) - decibels(np.array(weak))


def top_band(y: np.ndarray) -> float:
    """``spec_contrast6_mean``, the one signal that sorts the first dataset."""
    return float(contrast(spectrum(y))[6].mean())


def mel_filters(count: int = 128) -> np.ndarray:
    """Slaney's scale: even steps up to 1 kHz, even ratios above it."""
    step = np.linspace(0, 15 + 27 * np.log(RATE / 2000) / np.log(6.4), count + 2)
    edge = np.where(step < 15, step * 200 / 3, 1000 * np.exp((step - 15) * np.log(6.4) / 27))
    rise = (HZ - edge[:-2, None]) / np.diff(edge)[:-1, None]
    fall = (edge[2:, None] - HZ) / np.diff(edge)[1:, None]
    return np.maximum(0, np.minimum(rise, fall)) * (2 / (edge[2:] - edge[:-2]))[:, None]


MEL = mel_filters()


def pitch(y: np.ndarray, low: int = 50, high: int = 500, good_enough: float = 0.1) -> np.ndarray:
    """The YIN pitch tracker, one value for every 10 ms."""
    rows = frames(y, LONG).astype(np.float64)
    shortest, longest = RATE // high, RATE // low
    same = irfft(np.abs(rfft(rows, 2 * LONG, axis=1)) ** 2, 2 * LONG, axis=1)[:, : longest + 1]
    differs = 2 * (same[:, :1] - same[:, 1:]) - np.cumsum(rows**2, axis=1)[:, :longest]
    average = np.cumsum(differs, axis=1) / np.arange(1, longest + 1)
    d = (differs / (average + np.finfo(np.float32).tiny))[:, shortest - 1:]

    dip = np.zeros_like(d, dtype=bool)
    dip[:, 1:-1] = (d[:, 1:-1] < d[:, :-2]) & (d[:, 1:-1] <= d[:, 2:])
    dip[:, 0], dip[:, -1] = d[:, 0] < d[:, 1], d[:, -1] < d[:, -2]
    clear = dip & (d < good_enough)
    best = np.where(clear.any(axis=1), clear.argmax(axis=1), d.argmin(axis=1))

    bend, slope = d[:, 2:] + d[:, :-2] - 2 * d[:, 1:-1], (d[:, 2:] - d[:, :-2]) / 2
    shift = np.zeros_like(d)
    np.divide(-slope, bend, out=shift[:, 1:-1], where=np.abs(slope) < np.abs(bend))
    return RATE / (shortest + best + shift[np.arange(len(d)), best])


def voice(y: np.ndarray) -> np.ndarray:
    """Pitch, jitter, shimmer and how much of the clip has a pitch."""
    f0 = pitch(y)
    voiced = (f0 >= 52.5) & (f0 <= 475)
    if voiced.sum() < 3:
        return np.zeros(11)
    hz, period = f0[voiced], 1 / f0[voiced]
    level = np.sqrt((frames(y, LONG).astype(np.float64) ** 2).mean(axis=1))[voiced]
    return np.array([hz.mean(), hz.std(), hz.min(), hz.max(), *np.percentile(hz, [50, 25, 75]),
                     np.abs(np.diff(period)).mean() / period.mean(),
                     np.abs(np.diff(level)).mean() / level.mean() if level.mean() > 0 else 0.0,
                     voiced.mean(), voiced.mean()])


def summary(x: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(x)
    return np.concatenate([x.mean(axis=1), x.std(axis=1), x.min(axis=1), x.max(axis=1)])


def signals(y: np.ndarray) -> np.ndarray:
    """All 303 signals of one clip of 16 kHz mono sound, in the order of ``feature_names()``."""
    y = first_seconds(y)
    S = spectrum(y).astype(np.float64)
    power, total = S**2, S.sum(axis=0)
    share = S / np.where(total > 0, total, 1)
    mfcc = dct(decibels(MEL @ power), axis=0, norm="ortho")[:20]
    centroid = HZ @ share
    bandwidth = np.sqrt((share * (HZ[:, None] - centroid) ** 2).sum(axis=0))
    rolloff = HZ[(np.cumsum(S, axis=0) >= 0.85 * np.cumsum(S, axis=0)[-1]).argmax(axis=0)]
    floor = np.maximum(power, 1e-10)
    flatness = np.exp(np.log(floor).mean(axis=0)) / floor.mean(axis=0)
    wave = frames(y, LONG, mode="edge")
    crossings = np.diff(np.signbit(np.where(np.abs(wave) <= 1e-10, 0, wave)), axis=1).sum(axis=1) / LONG
    loudness = np.sqrt(2 * (power.sum(axis=0) - (power[0] + power[-1]) / 2)) / SIZE
    return np.concatenate([
        summary(mfcc), summary(savgol_filter(mfcc, 9, 1, deriv=1)), summary(savgol_filter(mfcc, 9, 2, deriv=2)),
        summary(centroid), summary(bandwidth), summary(rolloff), summary(flatness), summary(contrast(S)),
        summary(crossings), summary(loudness), voice(y)]).astype(np.float32)
