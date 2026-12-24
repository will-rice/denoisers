"""Audio dataset."""

import random
from pathlib import Path
from typing import NamedTuple

import torch
from audiomentations import AddColorNoise, AddGaussianNoise, Compose
from torch.utils.data import Dataset
from torchcodec.decoders import AudioDecoder

from denoisers.transforms import AlignedRoomSimulator

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}
SAMPLE_RATES = [8000, 16000, 22050, 24000, 32000, 44100, 48000]


class Batch(NamedTuple):
    """Batch of inputs."""

    audio: torch.Tensor
    noisy: torch.Tensor
    lengths: torch.Tensor


class AudioDataset(Dataset):
    """Simple audio dataset."""

    def __init__(
        self,
        root: Path,
        max_length: int,
        sample_rate: int,
        variable_sample_rate: bool = True,
    ) -> None:
        super().__init__()
        self._root = root

        self._paths = []
        for ext in SUPPORTED_EXTENSIONS:
            self._paths.extend(list(self._root.glob(f"**/*{ext}")))

        self._max_length = max_length
        self._sample_rate = sample_rate
        self._variable_sample_rate = variable_sample_rate

        self._transforms = Compose(
            [
                AlignedRoomSimulator(
                    p=0.8, leave_length_unchanged=True, use_ray_tracing=False
                ),
                AddColorNoise(p=0.97),
                AddGaussianNoise(p=0.97),
            ]
        )

    def __len__(self) -> int:
        """Return length of dataset."""
        return len(self._paths)

    # The base class names this parameter `index`; renaming ours would break callers.
    def __getitem__(self, idx: int) -> Batch:  # ty: ignore[lost-keyword-for-regular-parameter]
        """Return item from dataset."""
        path = self._paths[idx]
        new_sr = (
            random.choice(SAMPLE_RATES)
            if self._variable_sample_rate
            else self._sample_rate
        )
        decoder = AudioDecoder(path, sample_rate=new_sr, num_channels=1)
        audio = decoder.get_all_samples().data

        audio_length = min(audio.shape[-1], self._max_length)

        if audio_length < self._max_length:
            pad_length = self._max_length - audio_length
            audio = torch.nn.functional.pad(audio, (0, pad_length))
        else:
            start_idx = random.randint(0, audio.shape[-1] - self._max_length)
            audio = audio[:, start_idx : start_idx + self._max_length]

        noisy = self._transforms(audio.clone().numpy(), sample_rate=new_sr)
        noisy = torch.from_numpy(noisy)

        return Batch(audio=audio, noisy=noisy, lengths=torch.tensor(audio_length))
