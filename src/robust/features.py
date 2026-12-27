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

        self.torch = torch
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
        self.remakers = [Vocos().again, HifiGan().again]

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
        real = np.arange(self.frames_in(size))[None] < np.array([self.frames_in(len(s)) for s in sounds])[:, None]
        for attempt in range(3):
            try:
                out = self._average(x, real)
                if np.isfinite(out).all():
                    return out
            except RuntimeError as error:
                if attempt == 2:
                    raise
                print(f"trying a batch again: {str(error)[:80]}", flush=True)
        raise RuntimeError("the speech model keeps returning broken numbers")

    def _average(self, x: np.ndarray, real: np.ndarray) -> np.ndarray:
        """The library's own steps, except that padding is zeroed by multiplying. Its way, with an index, breaks on a full GPU."""
        torch, model = self.torch, self.model
        with torch.no_grad():
            real = torch.from_numpy(real).to(self.device)
            frames = real[:, :, None]
            h = model.feature_extractor(torch.from_numpy(x).to(self.device, self.kind)).transpose(1, 2)
            h = model.feature_projection(h)[0] * frames
            h = h + model.encoder.pos_conv_embed(h)
            attend = real[:, None, None, :].expand(-1, 1, h.shape[1], -1)
            out = []
            for layer in model.encoder.layers:
                h = layer(h, attention_mask=attend)[0]
                out.append((h.float() * frames).sum(1) / frames.sum(1))
            out = torch.stack(out, 1).cpu().numpy()
        if self.device == "mps":
            torch.mps.empty_cache()
        return out

    def __call__(self, sounds: list[np.ndarray]) -> np.ndarray:
        """(clips, 3, layers, 1024): the clip as it is, re-made by Vocos, and re-made by HiFi-GAN."""
        return np.stack([self.hear(sounds), *(self.hear(remake(sounds)) for remake in self.remakers)], axis=1)


def listen_all(jobs: list, prepare, listener: Listener, note: str) -> np.ndarray:
    """``prepare(job)`` makes the sound on spare CPU cores while the GPU listens to the ones already made.

    Finished clips are kept on disk as it goes, so a run that stops carries on where it was.
    """
    part, flags = WORK / f"part_{note}.npy", WORK / f"part_{note}_done.npy"
    shape = (len(jobs), 3, LAYERS, WIDTH)
    if part.exists() and flags.exists() and np.load(part, mmap_mode="r").shape == shape:
        out, done = np.lib.format.open_memmap(part, mode="r+"), np.load(flags)
    else:
        out, done = np.lib.format.open_memmap(part, mode="w+", dtype=np.float16, shape=shape), np.zeros(len(jobs), dtype=bool)
    todo = np.flatnonzero(~done)
    waiting: dict[int, list] = {b: [] for b in BUCKETS}
    started, batches = time.time(), 0

    def flush(bucket: int) -> None:
        nonlocal batches
        rows, waiting[bucket] = waiting[bucket], []
        if not rows:
            return
        index = [i for i, _ in rows]
        out[index] = listener([s for _, s in rows])
        done[index] = True
        batches += 1
        if batches % 20 == 0:
            out.flush()
            np.save(flags, done)
            print(f"{note}: {int(done.sum())} of {len(jobs)}", flush=True)

    with get_context("spawn").Pool(WORKERS) as pool:
        for i, sound in zip(todo, pool.imap(prepare, [jobs[i] for i in todo], chunksize=8)):
            bucket = next(b for b in BUCKETS if b >= min(len(sound), BUCKETS[-1]))
            waiting[bucket].append((i, sound[: BUCKETS[-1]]))
            if len(waiting[bucket]) == BATCH:
                flush(bucket)
        for bucket in BUCKETS:
            flush(bucket)
    print(f"{note}: {len(jobs)} clips, {len(todo) / (time.time() - started):.1f} a second", flush=True)
    heard = np.array(out)
    part.unlink()
    flags.unlink(missing_ok=True)
    return heard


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
                np.savez(file, heard=listen_all(jobs, training_sound, listener, f"{name}_{version}"), rows=rows)


if __name__ == "__main__":
    main()
