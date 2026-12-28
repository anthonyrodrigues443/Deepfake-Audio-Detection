"""Turn the raw downloads into one table of clips and one file of 16 kHz sound.

Each clip gets a ``source`` (YouTube, LibriSpeech or the speech tool that made it) and a ``recording`` (the
video, reader or tool file it was cut from), so that whole sources can be left out later. 1 always means fake.
"""
from __future__ import annotations

import hashlib
import re
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.robust.sound import RATE, decode

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
WORK = ROOT / "data" / "processed" / "robust"
RESULTS = ROOT / "results" / "robust"
WORKERS = 4
TOOLS = {"po": "Amazon Polly", "el": "ElevenLabs", "hg": "Kokoro", "hu": "Hume", "lv": "Luvvoice", "sp": "Speechify"}


def save(name: str, sounds: list[np.ndarray], table: pd.DataFrame) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    ends = np.cumsum([len(s) for s in sounds])
    table = table.reset_index(drop=True).assign(start=np.r_[0, ends[:-1]], end=ends)
    np.save(WORK / f"{name}.npy", np.concatenate(sounds).astype(np.float32))
    table.to_parquet(WORK / f"{name}.parquet")


def load(name: str) -> tuple[np.ndarray, pd.DataFrame]:
    return np.load(WORK / f"{name}.npy", mmap_mode="r"), pd.read_parquet(WORK / f"{name}.parquet")


def decode_all(blobs: list[bytes]) -> list[np.ndarray]:
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(decode, blobs))


def parquet_clips(folder: Path) -> tuple[list[bytes], list[str], list[int]]:
    import pyarrow.parquet as pq

    blobs, names, labels = [], [], []
    for file in sorted(folder.glob("train-*.parquet")):
        table = pq.read_table(file)
        for audio, label in zip(table.column("audio").to_pylist(), table.column("label").to_pylist()):
            blobs.append(audio["bytes"])
            names.append(audio["path"])
            labels.append(int(label))
    return blobs, names, labels


def first_dataset() -> None:
    blobs, names, labels = parquet_clips(RAW / "garystafford")
    sounds = decode_all(blobs)
    recording = [re.match(r"[a-z]+_\d+", n).group(0) for n in names]
    table = pd.DataFrame({
        "clip": names, "fake": labels, "recording": recording,
        "source": ["YouTube" if n.startswith("yt") else TOOLS[n[:2]] for n in names],
        "copy": pd.Series([hashlib.md5(s.tobytes()).hexdigest() for s in sounds]).duplicated().to_numpy()})
    save("first", sounds, table)
    print(f"first dataset: {len(table)} clips, {int(table['copy'].sum())} exact copies, "
          f"{table.groupby('fake').recording.nunique().to_dict()} recordings by label")


def librispeech(most_per_reader: int = 40) -> None:
    blobs, names = [], []
    with tarfile.open(RAW / "librispeech" / "dev-clean.tar.gz") as tar:
        for member in tar:
            if member.name.endswith(".flac"):
                names.append(Path(member.name).stem)
                blobs.append(tar.extractfile(member).read())
    table = pd.DataFrame({"clip": names, "fake": 0, "recording": ["ls_" + n.split("-")[0] for n in names],
                          "source": "LibriSpeech", "copy": False})
    pick = table.sample(frac=1, random_state=0).groupby("recording").head(most_per_reader).index.sort_values()
    sounds = [s[: 13 * RATE] for s in decode_all([blobs[i] for i in pick])]
    save("librispeech", sounds, table.loc[pick])
    print(f"LibriSpeech: {len(pick)} clips from {table.recording.nunique()} readers")


if __name__ == "__main__":
    first_dataset()
    librispeech()
