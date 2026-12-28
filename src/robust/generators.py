"""Four small neural voice generators, the last step inside many voice-cloning and speech tools.

Each one takes a real recording and returns the same words in the same voice, rebuilt by the network.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import nn

from src.robust.clips import RAW
from src.robust.sound import RATE, band_limit, mel_bank, resample, set_loudness

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
if DEVICE == "mps":
    torch.mps.set_per_process_memory_fraction(0.25)
LONGEST = 13
warnings.filterwarnings("ignore", message=".*was resized.*")


def _pad(x: np.ndarray, rate: int) -> torch.Tensor:
    """Whole seconds only, so the GPU sees a handful of sizes instead of thousands."""
    size = int(np.ceil(len(x) / rate)) * rate
    return torch.from_numpy(np.pad(x, (0, size - len(x))).astype(np.float32))


def _finish(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return set_loudness(band_limit(np.pad(y, (0, max(0, len(x) - len(y))))[: len(x)]))


class Generator:
    rate = 24000

    def __call__(self, x: np.ndarray, rate: int = RATE, seed: int = 0) -> np.ndarray:
        x = resample(x, rate, self.rate)[: LONGEST * self.rate]
        self.rng, self.noise = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
        with torch.no_grad():
            y = self.rebuild(x / (np.abs(x).max() + 1e-9) * 0.9)
        return resample(np.asarray(y, dtype=np.float32)[: len(x)], self.rate, rate)


class HifiGan(Generator):
    rate = 16000

    def __init__(self):
        from transformers import SpeechT5FeatureExtractor, SpeechT5HifiGan

        self.mel = SpeechT5FeatureExtractor()
        self.model = SpeechT5HifiGan.from_pretrained(RAW / "speecht5_hifigan").to(DEVICE).eval()

    def rebuild(self, x: np.ndarray) -> np.ndarray:
        return self.model(self.picture(_pad(x, self.rate).numpy()).to(DEVICE)).cpu().numpy()

    def picture(self, x: np.ndarray) -> torch.Tensor:
        return self.mel(audio_target=x, sampling_rate=self.rate, return_tensors="pt").input_values[0]

    def again(self, sounds: list[np.ndarray], group: int = 4) -> list[np.ndarray]:
        """Re-make a batch of levelled 16 kHz clips and level the result the same way."""
        mels = [self.picture(np.pad(x / (np.abs(x).max() + 1e-9) * 0.9, (0, 1024)).astype(np.float32)) for x in sounds]
        size = int(np.ceil(max(map(len, mels)) / 32)) * 32
        batch = torch.stack([nn.functional.pad(m, (0, 0, 0, size - len(m)), value=-10.0) for m in mels])
        with torch.no_grad():
            made = [self.model(part.to(DEVICE)).cpu().numpy() for part in batch.split(group)]
        if DEVICE == "mps":
            torch.mps.empty_cache()
        return [_finish(x, y) for x, y in zip(sounds, np.concatenate(made))]


class UnivNet(Generator):
    def __init__(self):
        from transformers import UnivNetFeatureExtractor, UnivNetModel

        self.mel = UnivNetFeatureExtractor()
        self.model = UnivNetModel.from_pretrained(RAW / "univnet-dev").to(DEVICE).eval()

    def rebuild(self, x: np.ndarray) -> np.ndarray:
        mel = self.mel(_pad(x, self.rate).numpy(), sampling_rate=self.rate, return_tensors="pt", return_noise=False).input_features
        noise = torch.randn(1, mel.shape[1], self.model.config.model_in_channels, generator=self.noise)
        return self.model(input_features=mel.float().to(DEVICE), noise_sequence=noise.to(DEVICE)).waveforms[0].cpu().numpy()


class Encodec(Generator):
    def __init__(self):
        from transformers import EncodecModel

        self.model = EncodecModel.from_pretrained(RAW / "encodec_24khz").to(DEVICE).eval()

    def rebuild(self, x: np.ndarray) -> np.ndarray:
        sound = _pad(x, self.rate)[None, None].to(DEVICE)
        return self.model(sound, bandwidth=float(self.rng.choice([3.0, 6.0, 12.0]))).audio_values[0, 0].cpu().numpy()


class VocosBlock(nn.Module):
    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, inner)
        self.pwconv2 = nn.Linear(inner, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = self.norm(self.dwconv(x).transpose(1, 2))
        return x + (self.gamma * self.pwconv2(nn.functional.gelu(self.pwconv1(y)))).transpose(1, 2)


class VocosNet(nn.Module):
    """The published Vocos layout (arXiv 2306.00814), with the same parameter names as its weights file."""

    def __init__(self, bands: int = 100, dim: int = 512, inner: int = 1536, depth: int = 8, size: int = 1024):
        super().__init__()
        self.backbone = nn.ModuleDict({
            "embed": nn.Conv1d(bands, dim, 7, padding=3), "norm": nn.LayerNorm(dim, eps=1e-6),
            "convnext": nn.ModuleList(VocosBlock(dim, inner) for _ in range(depth)),
            "final_layer_norm": nn.LayerNorm(dim, eps=1e-6)})
        self.head = nn.ModuleDict({"out": nn.Linear(dim, size + 2)})

    def forward(self, mel):
        b = self.backbone
        x = b["norm"](b["embed"](mel).transpose(1, 2)).transpose(1, 2)
        for block in b["convnext"]:
            x = block(x)
        return self.head["out"](b["final_layer_norm"](x.transpose(1, 2))).transpose(1, 2).chunk(2, dim=1)


class Vocos(Generator):
    def __init__(self):
        weights = torch.load(RAW / "vocos-mel-24khz" / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.model = VocosNet()
        self.model.load_state_dict({k: v for k, v in weights.items() if k.startswith(("backbone.", "head.out."))})
        self.model.to(DEVICE).eval()
        self.window = torch.hann_window(1024)
        self.bank = torch.from_numpy(mel_bank(100, 1024, self.rate, 0, self.rate / 2)).float()

    def rebuild(self, x: np.ndarray) -> np.ndarray:
        return self.rebuild_all(_pad(x, self.rate)[None])[0].numpy()

    def rebuild_all(self, sounds: torch.Tensor) -> torch.Tensor:
        amount = torch.stft(sounds, 1024, 256, window=self.window, return_complex=True).abs()
        with torch.no_grad():
            loud, phase = self.model(torch.log((self.bank @ amount).clamp_min(1e-7)).to(DEVICE))
        spectrum = torch.polar(loud.exp().clamp_max(100).cpu(), phase.cpu())
        return torch.istft(spectrum, 1024, 256, window=self.window)

    def again(self, sounds: list[np.ndarray]) -> list[np.ndarray]:
        """Re-make a batch of levelled 16 kHz clips and level the result the same way."""
        up = [resample(x / (np.abs(x).max() + 1e-9) * 0.9, RATE, self.rate) for x in sounds]
        size = int(np.ceil(max(map(len, up)) / 12000)) * 12000
        made = self.rebuild_all(torch.from_numpy(np.stack([np.pad(x, (0, size - len(x))) for x in up]))).numpy()
        return [_finish(x, resample(y[: len(u)], self.rate, RATE)) for x, u, y in zip(sounds, up, made)]


GENERATORS = {"hifigan": HifiGan, "univnet": UnivNet, "encodec": Encodec, "vocos": Vocos}
