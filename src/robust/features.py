"""Turn a clip into three lists of numbers: how it sounds to a frozen speech model, and how it sounds after being re-made.

    python -m src.robust.features first librispeech twins_hifigan --versions 0 1

The speech model is XLS-R 300M, cut off after layer 10 and averaged over time. Two small voice generators, Vocos and
HiFi-GAN, re-make the clip. A real voice changes a lot when a machine re-makes it, a voice that came out of a machine
changes less, and the speaker, the room and the microphone are the same before and after, so they drop out.

Version 0 is the levelled clip. Versions 1 and up are roughened and cropped at random, always the same way for a real clip
and its twins.
"""
from __future__ import annotations

import argparse
import time
import zlib
from multiprocessing import get_context

import numpy as np

from src.robust.clips import RAW, WORK, WORKERS, load
from src.robust.sound import RATE, level, roughen
from src.robust.twins import sound_of, used_rows

MODEL = RAW / "xls-r-300m"
LAYERS, WIDTH = 10, 1024
BUCKETS = [int(s * RATE) for s in (1.5, 2.5, 3.5, 4.5, 5.5)]
BATCH = 16


def small_copy(torch):
    """A half-precision copy of the weights, so that every later start needs 0.6 GB instead of 2.5."""
    from safetensors.torch import load_file, save_file

    file = MODEL / "half.safetensors"
    if not file.exists():
        full = torch.load(MODEL / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
        save_file({k.removeprefix("wav2vec2."): v.half().contiguous() for k, v in full.items() if k.startswith("wav2vec2.")}, file)
    return load_file(file)


class Listener:
    def __init__(self):
        import torch
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        from src.robust.generators import HifiGan, Vocos

        self.torch, self.pooled, self.frames = torch, [], None
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.kind = torch.float16 if self.device == "mps" else torch.float32
        config = Wav2Vec2Config.from_pretrained(MODEL, num_hidden_layers=LAYERS, layerdrop=0.0, attn_implementation="sdpa")
        with torch.device("meta"):
            model = Wav2Vec2Model(config)
        weights = {k.replace("weight_g", "parametrizations.weight.original0").replace("weight_v", "parametrizations.weight.original1"): v
                   for k, v in small_copy(torch).items()}
        wanted = model.state_dict().keys()
        model.load_state_dict({k: v for k, v in weights.items() if k in wanted}, assign=True, strict=True)
        self.model = model.to(self.device, self.kind).eval()
        for layer in self.model.encoder.layers:
            layer.register_forward_hook(self._average)
        self.remakers = [Vocos().again, HifiGan().again]

    def _average(self, _, __, out) -> None:
        h = (out[0] if isinstance(out, tuple) else out).float()
        self.pooled.append((h * self.frames).sum(1) / self.frames.sum(1))

    def frames_in(self, samples: int) -> int:
        for size, step in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            samples = (samples - size) // step + 1
        return samples

    def hear(self, sounds: list[np.ndarray]) -> np.ndarray:
        """(clips, layers, 1024)"""
        torch = self.torch
        size = next((b for b in BUCKETS if b >= max(map(len, sounds))), max(map(len, sounds)))
        x = np.zeros((len(sounds), size), dtype=np.float32)
        for i, s in enumerate(sounds):
            x[i, : len(s)] = (s - s.mean()) / (s.std() + 1e-7)
        # Worked out here and not on the GPU, which once returned a wrong index.
        full = np.arange(self.frames_in(size))[None] < np.array([self.frames_in(len(s)) for s in sounds])[:, None]
        with torch.no_grad():
            mask = torch.from_numpy(full).to(self.device)
            self.frames = mask[:, :, None].float()
            self.model._get_feature_vector_attention_mask = lambda *_, **__: mask
            self.pooled.clear()
            self.model(torch.from_numpy(x).to(self.device, self.kind), attention_mask=mask)
            out = torch.stack(self.pooled, 1).cpu().numpy()
        if self.device == "mps":
            torch.mps.empty_cache()
        if not np.isfinite(out).all():
            raise RuntimeError("the speech model returned a broken number")
        return out

    def __call__(self, sounds: list[np.ndarray]) -> np.ndarray:
        """(clips, 3, layers, 1024): the clip as it is, re-made by Vocos, and re-made by HiFi-GAN."""
        return np.stack([self.hear(sounds), *(self.hear(remake(sounds)) for remake in self.remakers)], axis=1)


def listen_all(jobs: list, prepare, listener: Listener, note: str) -> np.ndarray:
    """``prepare(job)`` makes the sound on spare CPU cores while the GPU listens to the ones already made."""
    out = np.zeros((len(jobs), 3, LAYERS, WIDTH), dtype=np.float16)
    waiting: dict[int, list] = {b: [] for b in BUCKETS}
    started = time.time()

    def flush(bucket: int) -> None:
        rows, waiting[bucket] = waiting[bucket], []
        if rows:
            out[[i for i, _ in rows]] = listener([s for _, s in rows])

    with get_context("spawn").Pool(WORKERS) as pool:
        for i, sound in enumerate(pool.imap(prepare, jobs, chunksize=8)):
            bucket = next(b for b in BUCKETS if b >= min(len(sound), BUCKETS[-1]))
            waiting[bucket].append((i, sound[: BUCKETS[-1]]))
            if len(waiting[bucket]) == BATCH:
                flush(bucket)
        for bucket in BUCKETS:
            flush(bucket)
    print(f"{note}: {len(jobs)} clips, {len(jobs) / (time.time() - started):.1f} a second", flush=True)
    return out


def windows(x: np.ndarray, seconds: float = 5.0, most: int = 3) -> list[np.ndarray]:
    size = int(seconds * RATE)
    if len(x) <= size:
        return [x]
    count = min(most, int(np.ceil(len(x) / size)))
    return [x[s: s + size] for s in np.linspace(0, len(x) - size, count).astype(int)]


def training_sound(job: tuple[tuple[str, int], tuple[str, int], int]) -> np.ndarray:
    """``like`` is the real clip that decides the cuts, the crop and the roughening, for itself and its twins."""
    where, like, version = job
    x = level(sound_of(where), None if like == where else sound_of(like))
    if version == 0:
        start = max(0, len(x) - 5 * RATE) // 2
        return x[start: start + 5 * RATE]
    seed = zlib.crc32(f"{like[0]}/{like[1]}/{version}".encode())
    rng = np.random.default_rng(seed)
    size = min(len(x), int(rng.uniform(2, 5) * RATE))
    start = int(rng.integers(0, len(x) - size + 1))
    return roughen(x[start: start + size], seed)


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("tables", nargs="+")
    ask.add_argument("--versions", nargs="+", type=int, default=[0, 1])
    ask = ask.parse_args()
    listener = Listener()
    for name in ask.tables:
        table = load(name)[1]
        rows = np.arange(len(table)) if "voice" in table else used_rows(name)
        likes = [(table["table"][i], int(table["row"][i])) if "voice" in table else (name, int(i)) for i in rows]
        for version in ask.versions:
            file = WORK / f"heard_{name}_{version}.npz"
            if not file.exists():
                jobs = [((name, int(i)), like, version) for i, like in zip(rows, likes)]
                np.savez(file, heard=listen_all(jobs, training_sound, listener, f"{name}, version {version}"), rows=rows)


if __name__ == "__main__":
    main()
