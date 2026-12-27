"""Every outside file this work needs, at a fixed version, with its size and checksum.

    python -m src.robust.downloads                 list what is needed and what is already here
    python -m src.robust.downloads hemg vocos-mel-24khz
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

from src.robust.clips import RAW

HUB = "https://huggingface.co"
FILES = {
    "garystafford": ("first dataset", f"{HUB}/datasets/garystafford/deepfake-audio-detection/resolve/fcf5344bb7f82b54b6b932291326d29750ef1e82", [
        ("data/train-00000-of-00002.parquet", 460512813, "f74c93ffcd695f96f60c1d866ffcaa04fb4e257612cd32a793d79177b37e984a"),
        ("data/train-00001-of-00002.parquet", 113951465, "4f1165929c1e461d0bf7b3903f2e908be5666691d56eccc11b2279f68f599b4a"),
    ]),
    "hemg": ("second dataset, test only", f"{HUB}/datasets/Hemg/Deepfake-Audio-Dataset/resolve/2ce719e9940c5bdeeaf292a985e02cdb772da3c6", [
        ("data/train-00000-of-00001-ab2dff7d513c15ff.parquet", 85240791, "18077c7232b9848e189ec014521041bdad2c26e9a348de9298d93e02ab233e23"),
    ]),
    "in-the-wild": ("unseen dataset, test only", f"{HUB}/datasets/SpeechAntiSpoofingBenchmarks/InTheWild/resolve/bc3656f5b154d2e36a9419f85396cb31902d3278", [
        ("data/test-00000-of-00008.parquet", 282098059, "fbf8ffc7966278b07b7afbaa32d6e68215c241a2f97ef7e68391aec03e3a4ce7"),
    ]),
    "deep-voice": ("third dataset, test only", f"{HUB}/datasets/SpeechAntiSpoofingBenchmarks/DeepVoice/resolve/675de4d23e4bc9c5ff12ce6a99f3b72a9ff0d499", [
        ("data/test-00000-of-00002.parquet", 280822155, "d626dfb8daff4ecf525062281ec5e46ade829d66cebdfa22dc62ac4e5bac94c6"),
        ("data/test-00001-of-00002.parquet", 269593868, "e70c8242f508c530013453c014e22cc8ecc5ebdb7c409958398a1168b3d9297e"),
    ]),
    "xls-r-300m": ("speech model", f"{HUB}/facebook/wav2vec2-xls-r-300m/resolve/1a640f32ac3e39899438a2931f9924c02f080a54", [
        ("config.json", 1568, None),
        ("preprocessor_config.json", 212, None),
        ("pytorch_model.bin", 1269737156, "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"),
    ]),
    "speecht5_hifigan": ("voice generator", f"{HUB}/microsoft/speecht5_hifigan/resolve/bb6f429406e86a9992357a972c0698b22043307d", [
        ("config.json", 636, None),
        ("pytorch_model.bin", 50672453, "b171e9bcd8a2b50dc9780040478dfa26783a9ee4be012cf5776914f091d6887b"),
    ]),
    "univnet-dev": ("voice generator", f"{HUB}/dg845/univnet-dev/resolve/fbfdd9ac17e7708deb785156e18131e7aee10ee3", [
        ("config.json", 719, None),
        ("preprocessor_config.json", 627, None),
        ("pytorch_model.bin", 59185270, "9e4fc60886a2897afb1974a9f1c3137151e5519ca6a9fdb6d88a353ed18146bb"),
    ]),
    "vocos-mel-24khz": ("voice generator", f"{HUB}/charactr/vocos-mel-24khz/resolve/0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21", [
        ("config.yaml", 461, None),
        ("pytorch_model.bin", 54365991, "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"),
    ]),
    "encodec_24khz": ("voice generator", f"{HUB}/facebook/encodec_24khz/resolve/c1dbe2ae3f1de713481a3b3e7c47f357092ee040", [
        ("config.json", 809, None),
        ("preprocessor_config.json", 234, None),
        ("model.safetensors", 93119608, "37a7cb100f71a29e6c1d815aca8666a1d7ea8885ebe44c306c751a5103559d57"),
    ]),
    "librispeech": ("real voices", "https://www.openslr.org/resources/12", [
        ("dev-clean.tar.gz", 337926286, "md5:42e2234ba48799c1f50f24a7926300a1"),
    ]),
}


def place(folder: str, file: str) -> Path:
    name = Path(file).name.replace("-ab2dff7d513c15ff", "")
    return RAW / folder / name


def whole(path: Path, size: int, check: str | None) -> bool:
    if not path.exists() or path.stat().st_size != size:
        return False
    if check is None:
        return True
    kind, _, value = check.rpartition(":")
    digest = hashlib.new(kind or "sha256")
    with path.open("rb") as f:
        while part := f.read(1 << 22):
            digest.update(part)
    return digest.hexdigest() == value


def fetch(folder: str) -> None:
    _, base, files = FILES[folder]
    for file, size, check in files:
        path = place(folder, file)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not whole(path, size, check):
            subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "-C", "-", "-o", str(path), f"{base}/{file}"], check=True)
        if not whole(path, size, check):
            raise SystemExit(f"{path} does not match its checksum")
        print(f"ok {path.relative_to(RAW)} {size / 1e6:.1f} MB", flush=True)


def main() -> None:
    if sys.argv[1:]:
        for folder in sys.argv[1:]:
            fetch(folder)
        return
    for folder, (what, _, files) in FILES.items():
        here = all(place(folder, f).exists() and place(folder, f).stat().st_size == size for f, size, _ in files)
        print(f"{'here   ' if here else 'missing'} {folder:18} {sum(s for _, s, _ in files) / 1e6:7.0f} MB  {what}")


if __name__ == "__main__":
    main()
