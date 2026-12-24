"""Transforms."""

import random
from pathlib import Path

import numpy as np
import pyroomacoustics as pra
import torch
import torchaudio
from audiomentations import RoomSimulator
from pedalboard import Reverb
from torch import Tensor, nn
from torchcodec.decoders import AudioDecoder


def _load_random_audio(
    root: Path, pattern: str, sample_rate: int, num_samples: int
) -> list[Tensor]:
    """Load audio files sampled with replacement from those matching a pattern."""
    paths = random.choices(list(root.glob(pattern)), k=num_samples)
    return [
        AudioDecoder(path, sample_rate=sample_rate).get_all_samples().data
        for path in paths
    ]


class AlignedRoomSimulator(RoomSimulator):
    """Room simulator whose direct sound matches its input in time and level.

    Simulated impulse responses delay the signal by the time sound takes to travel
    from the source to the microphone, plus a fixed filter delay, and scale it by
    the inverse of that distance. Without undoing both, the clean input is a
    misaligned and mis-scaled training target for the output.
    """

    def direct_path_distance(self) -> float:
        """Distance from the source to the microphone in the current room, in meters."""
        source = self.room.sources[0].position
        microphone = self.room.mic_array.R[:, 0]
        return float(np.linalg.norm(source - microphone))

    def direct_path_delay(self, sample_rate: int) -> int:
        """Delay of the direct path in the current impulse response, in samples."""
        travel_seconds = self.direct_path_distance() / self.room.c
        filter_delay = pra.constants.get("frac_delay_length") // 2
        return round(travel_seconds * sample_rate) + filter_delay

    def apply(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        """Apply the impulse response, undoing its direct-path delay and gain."""
        delay = self.direct_path_delay(sample_rate)
        # Pad so that advancing the output does not shorten it.
        padding = [(0, 0)] * (samples.ndim - 1) + [(0, delay)]
        output = super().apply(np.pad(samples, padding), sample_rate)[..., delay:]
        return output * self.direct_path_distance()


class RandomTransform(nn.Module):
    """Base class for transforms applied with probability p."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__()
        self.p = p

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        raise NotImplementedError

    def forward(self, x: Tensor | np.ndarray) -> Tensor:
        """Forward Pass."""
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x)

        if random.random() < self.p:
            x = self.augment(x)

        return x


class GaussianNoise(RandomTransform):
    """Gaussian Noise Transform."""

    def __init__(self, p: float = 0.5, db_min: int = 1, db_max: int = 30) -> None:
        super().__init__(p)
        self.db_min = db_min
        self.db_max = db_max

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        db = torch.randint(self.db_min, self.db_max, (1,))
        return torchaudio.functional.add_noise(x, torch.randn_like(x), snr=db)


class FilterTransform(RandomTransform):
    """Filter Transform."""

    def __init__(
        self,
        sample_rate: int = 24000,
        freq_ceil: int = 12000,
        freq_floor: int = 0,
        gain_ceil: int = 20,
        gain_floor: int = -20,
        q: float = 0.707,
        p: float = 0.5,
    ) -> None:
        super().__init__(p)
        self.sample_rate = sample_rate
        self.freq_ceil = freq_ceil
        self.freq_floor = freq_floor
        self.gain_ceil = gain_ceil
        self.gain_floor = gain_floor
        self.q = q

    def get_gain(self) -> float:
        """Calculate gain."""
        return random.uniform(self.gain_ceil, self.gain_floor)

    def get_center_freq(self) -> float:
        """Calculate center frequency."""
        return random.uniform(self.freq_ceil, self.freq_floor)

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        gain = self.get_gain()
        center_freq = self.get_center_freq()

        x = torchaudio.functional.equalizer_biquad(
            x,
            sample_rate=self.sample_rate,
            center_freq=center_freq,
            gain=gain,
            Q=self.q,
        )
        return x


class ClipTransform(RandomTransform):
    """Clip Transform."""

    def __init__(
        self,
        clip_ceil: float = 1.0,
        clip_floor: float = 0.5,
        p: float = 0.5,
    ) -> None:
        super().__init__(p)
        self.clip_ceil = clip_ceil
        self.clip_floor = clip_floor

    def get_clip(self) -> float:
        """Calculate clip level."""
        return random.uniform(self.clip_ceil, self.clip_floor)

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        clip_level = self.get_clip()
        return x.clamp(-clip_level, clip_level)


class BreakTransform(RandomTransform):
    """Break Transform."""

    def __init__(
        self,
        sample_rate: int = 24000,
        break_duration: float = 0.001,
        break_ceil: int = 50,
        break_floor: int = 10,
        p: float = 0.5,
    ) -> None:
        super().__init__(p)
        self.sample_rate = sample_rate
        self.break_segment = sample_rate * break_duration
        self.break_ceil = break_ceil
        self.break_floor = break_floor

    def get_mask(self, x: Tensor) -> Tensor:
        """Calculate mask."""
        break_count = random.uniform(self.break_ceil, self.break_floor)
        break_duration = break_count * self.break_segment
        mask = torch.ones(x.size())
        break_start = int(x.size(0) * random.random())
        break_end = int(min(x.size(0), break_start + break_duration))
        mask[break_start:break_end] = 0
        return mask

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        break_mask = self.get_mask(x)
        x = x * break_mask
        return x


class ReverbFromSoundboard(RandomTransform):
    """Reverb Transform."""

    def __init__(self, sample_rate: int = 24000, p: float = 0.5) -> None:
        super().__init__(p)
        self.sample_rate = sample_rate
        self.reverb = Reverb()

    @torch.no_grad()
    def augment(self, x: Tensor) -> Tensor:
        """Apply reverb with a random room size."""
        self.reverb.room_size = random.random()
        return torch.from_numpy(self.reverb.process(x.numpy(), self.sample_rate))


class SpecTransform(RandomTransform):
    """Spectrogram Transform."""

    def __init__(self, p: float = 0.5) -> None:
        super().__init__(p)
        self.a_hp = torch.tensor([-1.99599, 0.99600])
        self.b_hp = torch.tensor([-2, 1])

    def _uni_rand(self) -> Tensor:
        return torch.rand(1) - 0.5

    def _rand_resp(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        a1 = 0.75 * self._uni_rand()
        a2 = 0.75 * self._uni_rand()
        b1 = 0.75 * self._uni_rand()
        b2 = 0.75 * self._uni_rand()
        return a1, a2, b1, b2

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        a1, a2, b1, b2 = self._rand_resp()
        x = torchaudio.functional.biquad(
            x,
            1,
            float(self.b_hp[0]),
            float(self.b_hp[1]),
            1,
            float(self.a_hp[0]),
            float(self.a_hp[1]),
        )
        x = torchaudio.functional.biquad(
            x, 1, float(b1), float(b2), 1, float(a1), float(a2)
        )
        return x


class VolTransform(RandomTransform):
    """Volume Transform."""

    def __init__(
        self,
        sample_rate: int = 24000,
        segment_len: float = 0.5,
        vol_ceil: int = 10,
        vol_floor: int = -10,
        p: float = 0.5,
    ) -> None:
        super().__init__(p)
        self.sample_rate = sample_rate
        self.segment_len = segment_len
        self.segment_samples = int(self.sample_rate * self.segment_len)
        self.vol_ceil = vol_ceil
        self.vol_floor = vol_floor

    def get_vol(self, sample_length: int) -> Tensor:
        """Get volume."""
        segments = sample_length / (self.segment_len * self.sample_rate)
        step_db = torch.arange(
            self.vol_ceil,
            self.vol_floor,
            (self.vol_floor - self.vol_ceil) / segments,
        )
        return step_db

    @staticmethod
    def apply_gain(segments: Tensor, db: Tensor) -> Tensor:
        """Apply gain."""
        gain = torch.pow(10.0, (0.05 * db))
        segments = segments * gain
        return segments

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        step_db = self.get_vol(x.size(0))
        for i in range(step_db.size(0)):
            start = i * self.segment_samples
            end = min((i + 1) * self.segment_samples, x.size(0))
            x[start:end] = self.apply_gain(x[start:end], step_db[i])
        return x


class NoiseFromFile(RandomTransform):
    """Add background noise from random file."""

    def __init__(
        self,
        root: Path,
        p: float = 1.0,
        sample_rate: int = 24000,
        num_samples: int = 1000,
    ) -> None:
        super().__init__(p)
        self.root = root
        self.sample_rate = sample_rate
        self.noises = _load_random_audio(root, "**/*.flac", sample_rate, num_samples)
        print(f"Loaded {len(self.noises)} noises")

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        noise = random.choice(self.noises).to(x.device)
        return x + noise[:, : x.size(1)]


class ReverbFromFile(RandomTransform):
    """Add reverb to a sample from a rir file."""

    def __init__(
        self,
        root: Path,
        p: float = 0.5,
        sample_rate: int = 24000,
        num_samples: int = 1000,
    ) -> None:
        super().__init__(p)
        self.root = root
        self.sample_rate = sample_rate
        self.responses = _load_random_audio(root, "**/*.wav", sample_rate, num_samples)

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        response = random.choice(self.responses)
        rir = response[random.randint(0, response.shape[0] - 1)][None]
        rir = rir / torch.norm(rir, p=2)
        rir = torch.flip(rir, [1])
        x = torch.nn.functional.pad(x, (rir.shape[1] - 1, 0))
        return nn.functional.conv1d(x[None, ...], rir[None, ...])[0]


class FreqMask(RandomTransform):
    """Frequency Mask."""

    def __init__(self, num_masks: int, size: int, p: float = 0.5) -> None:
        super().__init__(p)
        self.num_masks = num_masks
        self.size = size
        self.transform = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=self.size,
        )

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        for _ in range(self.num_masks):
            x = self.transform(x)
        return x


class TimeMask(RandomTransform):
    """Time Mask."""

    def __init__(self, num_masks: int, size: int, p: float = 0.5) -> None:
        super().__init__(p)
        self.num_masks = num_masks
        self.size = size
        self.transform = torchaudio.transforms.TimeMasking(
            time_mask_param=self.size,
            p=1.0,
        )

    def augment(self, x: Tensor) -> Tensor:
        """Apply the transform unconditionally."""
        for _ in range(self.num_masks):
            x = self.transform(x)
        return x
