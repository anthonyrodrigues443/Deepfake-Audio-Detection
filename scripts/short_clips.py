"""How clip length changes the new detector's mistakes on In-the-Wild.

It reads the length of every clip from the audio file and the score from results/robust/unseen_clips.csv, and writes
results/short_clips.csv. No model runs.

    python -m src.robust.downloads in-the-wild
    python scripts/short_clips.py
"""
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data" / "raw" / "in-the-wild" / "test-00000-of-00008.parquet"
RESULTS = ROOT / "results"


def seconds(flac: bytes) -> float:
    """From the FLAC header: 20 bits of sample rate, 8 bits of format, 36 bits of sample count."""
    head = int.from_bytes(flac[18:26], "big")
    return (head & 2**36 - 1) / (head >> 44)


def main() -> None:
    length = {}
    for batch in pq.ParquetFile(AUDIO).iter_batches(batch_size=64, columns=["path", "audio"]):
        length |= {clip["path"]: seconds(clip["audio"]["bytes"]) for clip in batch.to_pylist()}
    clips = pd.read_csv(RESULTS / "robust" / "unseen_clips.csv")
    called_fake, short = clips["score"] > 0, clips["clip"].map(length) <= 2
    rows = []
    for name, part in (("up to 2 seconds", short), ("longer", ~short)):
        real, fake = part & (clips["fake"] == 0), part & (clips["fake"] == 1)
        rows.append({"length": name, "real": real.sum(), "real_called_fake": (real & called_fake).sum(),
                     "fakes": fake.sum(), "fakes_caught": (fake & called_fake).sum()})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "short_clips.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
