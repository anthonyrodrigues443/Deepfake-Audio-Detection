"""Read any clip the same way, level it, and roughen it up.

``level`` runs on every clip in every dataset, so real and fake cannot be told apart by file format,
loudness, silence or the top of the band. ``roughen`` runs only in training, with the same settings for a
real clip and its machine-made twin.
"""
from __future__ import annotations

import io
from fractions import Fraction

import av
import numpy as np
from scipy.signal import firwin, oaconvolve, resample_poly

RATE = 16000
LOW_HZ, HIGH_HZ = 80, 7000
LOUDNESS = 0.05


def _read(file: io.BytesIO, rate: int) -> np.ndarray:
    resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
    with av.open(file) as box:
        parts = [out.to_ndarray()[0] for frame in box.decode(audio=0) for out in resampler.resample(frame)]
    parts += [out.to_ndarray()[0] for out in resampler.resample(None)]
    return np.concatenate(parts).astype(np.float32)


def decode(data: bytes, rate: int = RATE) -> np.ndarray:
    return _read(io.BytesIO(data), rate)


def resample(x: np.ndarray, old: int, new: int) -> np.ndarray:
    if old == new:
        return x
    ratio = Fraction(new, old)
    return resample_poly(x, ratio.numerator, ratio.denominator, window=("kaiser", 12.0)).astype(np.float32)


def band_limit(x: np.ndarray, low: float = LOW_HZ, high: float = HIGH_HZ) -> np.ndarray:
    taps = firwin(1025, [low, high], pass_zero=False, fs=RATE, window=("kaiser", 8.0))
    return oaconvolve(x, taps, mode="same").astype(np.float32)


def mel_bank(bands: int, size: int, rate: int, low: float, high: float) -> np.ndarray:
    hz = 700 * (10 ** (np.linspace(2595 * np.log10(1 + low / 700), 2595 * np.log10(1 + high / 700), bands + 2) / 2595) - 1)
    f = np.fft.rfftfreq(size, 1 / rate)
    up = (f - hz[:-2, None]) / np.diff(hz)[:-1, None]
    down = (hz[2:, None] - f) / np.diff(hz)[1:, None]
    return np.maximum(0, np.minimum(up, down))


def frame_level_db(x: np.ndarray, size: int = 400, hop: int = 160) -> np.ndarray:
    if len(x) < size:
        x = np.pad(x, (0, size - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    return 10 * np.log10((frames ** 2).mean(axis=1) + 1e-12)


def trim(x: np.ndarray, like: np.ndarray | None = None, below_peak_db: float = 35, longest_pause: float = 0.3) -> np.ndarray:
    """Cut silence at both ends and shorten long pauses inside. A twin is cut in the same places as its real clip."""
    level = frame_level_db(x if like is None else like)
    loud = level > np.percentile(level, 95) - below_peak_db
    if not loud.any():
        return x
    keep = np.zeros(len(loud), dtype=bool)
    quiet_run, limit = 0, int(longest_pause * 100)
    first, last = np.flatnonzero(loud)[[0, -1]]
    for i in range(first, last + 1):
        quiet_run = 0 if loud[i] else quiet_run + 1
        keep[i] = quiet_run <= limit
    samples = np.repeat(keep, 160)
    samples = np.r_[samples, np.full(max(0, len(x) - len(samples)), keep[-1])][:len(x)]
    return x[samples]


def set_loudness(x: np.ndarray, target: float = LOUDNESS) -> np.ndarray:
    level = frame_level_db(x)
    speech = level > np.percentile(level, 95) - 25
    rms = np.sqrt(np.mean(10 ** (level[speech] / 10)))
    return (x * (target / max(rms, 1e-6))).astype(np.float32)


def level(x: np.ndarray, like: np.ndarray | None = None, floor_db: float = 45) -> np.ndarray:
    """The same band, silence, loudness and faint background hiss for every clip."""
    x = set_loudness(trim(band_limit(x), None if like is None else band_limit(like)))
    hiss = band_limit(np.random.default_rng(len(x)).standard_normal(len(x)))
    return (x + LOUDNESS * 10 ** (-floor_db / 20) * hiss).astype(np.float32)


CODECS = {
    "mp3": ("mp3", "libmp3lame", "s16p", (24, 32, 48, 64, 96, 128)),
    "aac": ("adts", "aac", "fltp", (24, 32, 48, 64, 96, 128)),
    "opus": ("ogg", "libopus", "flt", (12, 16, 24, 32, 48, 64)),
}


def compress(x: np.ndarray, codec: str, kbps: int) -> np.ndarray:
    """Pack the sound with a real codec, unpack it, and line it up with the input again."""
    box_format, encoder, sample_format, _ = CODECS[codec]
    file = io.BytesIO()
    with av.open(file, "w", format=box_format) as box:
        stream = box.add_stream(encoder, rate=RATE, layout="mono", format=sample_format)
        stream.bit_rate = kbps * 1000
        frame = av.AudioFrame.from_ndarray(np.clip(x, -1, 1)[None].astype(np.float32), format="flt", layout="mono")
        frame.sample_rate = RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            box.mux(packet)
    file.seek(0)
    return line_up(x, _read(file, RATE))


def line_up(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Shift ``y`` to match ``x`` in time and give it the same length."""
    size = 2 ** int(np.ceil(np.log2(len(x) + len(y))))
    match = np.fft.irfft(np.fft.rfft(y, size) * np.conj(np.fft.rfft(x, size)), size)
    late = int(np.argmax(np.r_[match[-4000:], match[:4000]])) - 4000
    y = y[late:] if late >= 0 else np.pad(y, (-late, 0))
    return np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]


def add_noise(x: np.ndarray, snr_db: float, colour: float, rng: np.random.Generator) -> np.ndarray:
    """Noise whose power falls as 1 / f**colour: 0 is white, 1 is pink, 2 is a rumble."""
    spectrum = np.fft.rfft(rng.standard_normal(len(x)))
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    noise = np.fft.irfft(spectrum / np.maximum(f, 50) ** (colour / 2), n=len(x))
    noise *= np.sqrt((x ** 2).mean() / ((noise ** 2).mean() + 1e-12) / 10 ** (snr_db / 10))
    return (x + noise).astype(np.float32)


def add_room(x: np.ndarray, seconds: float, wetness_db: float, rng: np.random.Generator) -> np.ndarray:
    """A made-up room: a direct path plus an echo tail that fades by 60 dB in ``seconds``."""
    t = np.arange(int(seconds * RATE)) / RATE
    tail = rng.standard_normal(len(t)) * 10 ** (-3 * t / seconds)
    tail[: int(0.002 * RATE)] = 0
    tail *= np.sqrt(10 ** (wetness_db / 10) / ((tail ** 2).sum() + 1e-12))
    tail[0] = 1.0
    return oaconvolve(x, tail)[: len(x)].astype(np.float32)


def tilt(x: np.ndarray, rng: np.random.Generator, most_db: float = 6) -> np.ndarray:
    """A gentle random tone control, like a different microphone."""
    f = np.array([0, 150, 400, 1000, 2500, 5000, 8000])
    gain = np.interp(np.fft.rfftfreq(len(x), 1 / RATE), f, rng.uniform(-most_db, most_db, len(f)))
    return np.fft.irfft(np.fft.rfft(x) * 10 ** (gain / 20), n=len(x)).astype(np.float32)


def roughen(x: np.ndarray, seed: int) -> np.ndarray:
    """What the web does to a recording: microphone, room, noise, band limit and compression. Same seed, same mix."""
    rng = np.random.default_rng(seed)
    use = rng.random(5)
    if use[0] < 0.5:
        x = tilt(x, rng)
    if use[1] < 0.3:
        x = add_room(x, rng.uniform(0.1, 0.5), rng.uniform(-20, -6), rng)
    if use[2] < 0.5:
        x = add_noise(x, rng.uniform(15, 40), rng.uniform(0, 2), rng)
    if use[3] < 0.2:
        x = band_limit(x, LOW_HZ, rng.uniform(3400, HIGH_HZ))
    if use[4] < 0.7:
        codec = str(rng.choice(list(CODECS)))
        x = compress(x, codec, int(rng.choice(CODECS[codec][-1])))
    return x
