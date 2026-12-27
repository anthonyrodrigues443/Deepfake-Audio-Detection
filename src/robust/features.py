"""Average what a frozen speech model (XLS-R 300M) hears in a clip, one vector per layer.

    python -m src.robust.features first librispeech twins_hifigan --versions 0 1

Version 0 is the levelled clip. Versions 1 and up are roughened and cropped at random, always the same way for a
real clip and its twins.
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
BUCKETS = [int(s * RATE) for s in (1.5, 2.5, 3.5, 4.5, 5.5)]
BATCH = 8


def small_copy(torch):
    """A half-precision copy of the weights, so that every later start needs 0.6 GB instead of 2.5."""
    from safetensors.torch import load_file, save_file

    file = MODEL / "half.safetensors"
    if not file.exists():
        full = torch.load(MODEL / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
        keep = {k.removeprefix("wav2vec2."): v.half().contiguous() for k, v in full.items() if k.startswith("wav2vec2.")}
        save_file(keep, file)
    return load_file(file)


class Encoder:
    def __init__(self, layers: int = 24):
        import torch
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        self.torch, self.layers, self.pooled, self.frames = torch, layers, [], None
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.kind = torch.float16 if self.device == "mps" else torch.float32
        if self.device == "mps":
            torch.mps.set_per_process_memory_fraction(0.2)
        config = Wav2Vec2Config.from_pretrained(MODEL, num_hidden_layers=layers, layerdrop=0.0, attn_implementation="sdpa")
        with torch.device("meta"):
            model = Wav2Vec2Model(config)
        weights = {k.replace("weight_g", "parametrizations.weight.original0").replace("weight_v", "parametrizations.weight.original1"): v
                   for k, v in small_copy(torch).items()}
        wanted = model.state_dict().keys()
        model.load_state_dict({k: v for k, v in weights.items() if k in wanted}, assign=True, strict=True)
        self.model = model.to(self.device, self.kind).eval()
        for layer in self.model.encoder.layers:
            layer.register_forward_hook(self._pool)

    def _pool(self, _, __, out) -> None:
        h = (out[0] if isinstance(out, tuple) else out).float()
        n = self.frames.sum(1)
        mean = (h * self.frames).sum(1) / n
        spread = (((h - mean[:, None]) ** 2 * self.frames).sum(1) / n).clamp_min(0).sqrt()
        self.pooled.append(self.torch.cat([mean, spread], -1))

    def __call__(self, sounds: list[np.ndarray]) -> np.ndarray:
        """(clips, layers, 2048): the mean and the spread over time of every layer."""
        torch = self.torch
        size = next((b for b in BUCKETS if b >= max(map(len, sounds))), max(map(len, sounds)))
        x = np.zeros((len(sounds), size), dtype=np.float32)
        mask = np.zeros((len(sounds), size), dtype=np.int64)
        for i, s in enumerate(sounds):
            x[i, : len(s)] = (s - s.mean()) / (s.std() + 1e-7)
            mask[i, : len(s)] = 1
        with torch.no_grad():
            length = self.model._get_feat_extract_output_lengths(size)
            mask = torch.from_numpy(mask).to(self.device)
            self.frames = self.model._get_feature_vector_attention_mask(int(length), mask)[:, :, None].float()
            self.pooled.clear()
            self.model(torch.from_numpy(x).to(self.device, self.kind), attention_mask=mask)
            out = torch.stack(self.pooled, 1).cpu().numpy()
        if self.device == "mps":
            torch.mps.empty_cache()
        return out


def encode_all(jobs: list, prepare, encoder: Encoder, note: str = "") -> np.ndarray:
    """``prepare(job)`` makes the sound on spare CPU cores while the GPU listens to the ones already made."""
    out = np.zeros((len(jobs), encoder.layers, 2048), dtype=np.float16)
    waiting: dict[int, list] = {b: [] for b in BUCKETS}
    started = time.time()

    def flush(bucket: int) -> None:
        rows, waiting[bucket] = waiting[bucket], []
        if rows:
            out[[i for i, _ in rows]] = encoder([s for _, s in rows])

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
    size = min(len(x), int(rng.uniform(1.5, 5) * RATE))
    start = int(rng.integers(0, len(x) - size + 1))
    return roughen(x[start: start + size], seed)


def main() -> None:
    ask = argparse.ArgumentParser()
    ask.add_argument("tables", nargs="+")
    ask.add_argument("--versions", nargs="+", type=int, default=[0, 1])
    ask.add_argument("--layers", type=int, default=24)
    ask = ask.parse_args()
    encoder = Encoder(ask.layers)
    for name in ask.tables:
        table = load(name)[1]
        rows = np.arange(len(table)) if "voice" in table else used_rows(name)
        likes = [(table["table"][i], int(table["row"][i])) if "voice" in table else (name, int(i)) for i in rows]
        for version in ask.versions:
            stem = WORK / f"features_{name}_{version}"
            if stem.with_name(f"{stem.name}_rows.npy").exists():
                continue
            jobs = [((name, int(i)), like, version) for i, like in zip(rows, likes)]
            found = encode_all(jobs, training_sound, encoder, f"{name}, version {version}")
            np.save(f"{stem}.npy", found)
            np.save(f"{stem}_rows.npy", rows)


if __name__ == "__main__":
    main()
