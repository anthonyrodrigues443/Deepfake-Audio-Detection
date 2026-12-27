"""Griffin-Lim and four small neural voice generators, the last step inside many voice-cloning and speech tools.

Each one takes a real recording and returns the same words in the same voice, rebuilt by the network.
"""
from __future__ import annotations

import warnings

import numpy as np
import torch
from torch import nn

from src.robust.clips import RAW
from src.robust.sound import RATE, resample

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
if DEVICE == "mps":
    torch.mps.set_per_process_memory_fraction(0.12)
LONGEST = 13
warnings.filterwarnings("ignore", message=".*was resized.*")


def _pad(x: np.ndarray, rate: int) -> torch.Tensor:
    """Whole seconds only, so the GPU sees a handful of sizes instead of thousands."""
    size = int(np.ceil(len(x) / rate)) * rate
    return torch.from_numpy(np.pad(x, (0, size - len(x))).astype(np.float32))


class Generator:
    rate = 24000

    def __call__(self, x: np.ndarray, rate: int = RATE, seed: int = 0) -> np.ndarray:
        x = resample(x, rate, self.rate)[: LONGEST * self.rate]
        self.rng, self.noise = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
        with torch.no_grad():
            y = self.rebuild(x / (np.abs(x).max() + 1e-9) * 0.9)
        return resample(np.asarray(y, dtype=np.float32)[: len(x)], self.rate, rate)


class GriffinLim(Generator):
    """No network: keep only a mel spectrogram, then guess the waveform back from it."""
    rate = 16000

    def __init__(self):
        from src.robust.twins import mel_bank

        self.window = torch.hann_window(1024).to(DEVICE)
        self.banks = [torch.from_numpy(mel_bank(n, 1024, self.rate, 0, 8000)).float() for n in (80, 100, 128)]
        self.backs = [torch.linalg.pinv(b).to(DEVICE) for b in self.banks]
        self.banks = [b.to(DEVICE) for b in self.banks]

    def rebuild(self, x: np.ndarray) -> np.ndarray:
        pick, hop, rounds = int(self.rng.integers(3)), int(self.rng.choice([160, 200, 256])), int(self.rng.choice([24, 48]))
        grid = dict(n_fft=1024, hop_length=hop, window=self.window)
        sound = _pad(x, self.rate).to(DEVICE)
        amount = (self.backs[pick] @ (self.banks[pick] @ torch.stft(sound, return_complex=True, **grid).abs())).clamp_min(0)
        phase, before = torch.polar(torch.ones_like(amount), 6.2832 * torch.rand(amount.shape, generator=self.noise).to(DEVICE)), 0
        for _ in range(rounds):
            now = torch.stft(torch.istft(amount * phase, length=len(sound), **grid), return_complex=True, **grid)
            guess = now + 0.9 * (now - before)
            phase, before = guess / (guess.abs() + 1e-9), now
        return torch.istft(amount * phase, length=len(sound), **grid).cpu().numpy()


class HifiGan(Generator):
    rate = 16000

    def __init__(self):
        from transformers import SpeechT5FeatureExtractor, SpeechT5HifiGan

        self.mel = SpeechT5FeatureExtractor()
        self.model = SpeechT5HifiGan.from_pretrained(RAW / "speecht5_hifigan").to(DEVICE).eval()

    def rebuild(self, x: np.ndarray) -> np.ndarray:
        mel = self.mel(audio_target=_pad(x, self.rate).numpy(), sampling_rate=self.rate, return_tensors="pt").input_values[0]
        return self.model(mel.to(DEVICE)).cpu().numpy()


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
        from src.robust.twins import mel_bank

        weights = torch.load(RAW / "vocos-mel-24khz" / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.model = VocosNet()
        self.model.load_state_dict({k: v for k, v in weights.items() if k.startswith(("backbone.", "head.out."))})
        self.model.to(DEVICE).eval()
        self.window = torch.hann_window(1024)
        self.bank = torch.from_numpy(mel_bank(100, 1024, self.rate, 0, self.rate / 2)).float()

    def rebuild(self, x: np.ndarray) -> np.ndarray:
        amount = torch.stft(_pad(x, self.rate), 1024, 256, window=self.window, return_complex=True).abs()
        loud, phase = self.model(torch.log((self.bank @ amount).clamp_min(1e-7))[None].to(DEVICE))
        spectrum = torch.polar(loud.exp().clamp_max(100).cpu(), phase.cpu())
        return torch.istft(spectrum, 1024, 256, window=self.window)[0].numpy()


GENERATORS = {"griffin_lim": GriffinLim, "hifigan": HifiGan, "univnet": UnivNet, "encodec": Encodec, "vocos": Vocos}
