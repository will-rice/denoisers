"""Test transforms."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torchaudio
from torch import Tensor
from torchcodec.decoders import AudioDecoder

from denoisers.testing import sine_wave
from denoisers.transforms import (
    AlignedRoomSimulator,
    BreakTransform,
    ClipTransform,
    FilterTransform,
    FreqMask,
    GaussianNoise,
    NoiseFromFile,
    ReverbFromFile,
    ReverbFromSoundboard,
    SpecTransform,
    TimeMask,
    VolTransform,
)


def test_gaussian_noise() -> None:
    """Test gaussian noise."""
    transform = GaussianNoise(p=1.0)
    audio = sine_wave(800, 1, 16000)
    noisy_audio = transform(audio.clone())

    assert isinstance(noisy_audio, Tensor)
    assert noisy_audio.shape == audio.shape
    assert not torch.isclose(audio, noisy_audio).all()

    noisy_audio = transform(audio.numpy())
    assert isinstance(noisy_audio, Tensor)


def test_filter_transform() -> None:
    """Test filter transform."""
    transform = FilterTransform(p=1.0)
    audio = sine_wave(800, 1, 16000)
    noisy_audio = transform(audio.clone())

    assert isinstance(noisy_audio, Tensor)
    assert audio.shape == noisy_audio.shape
    assert not torch.isclose(audio, noisy_audio).all()

    noisy_audio = transform(audio.numpy())
    assert isinstance(noisy_audio, Tensor)


def test_clip_transform() -> None:
    """Test clip transform."""
    transform = ClipTransform(p=1.0, clip_ceil=0.5, clip_floor=0.5)
    audio = sine_wave(800, 1, 16000)
    noisy_audio = transform(audio.clone())

    assert isinstance(noisy_audio, Tensor)
    assert audio.shape == noisy_audio.shape
    assert not torch.isclose(audio, noisy_audio).all()

    # Clipping is symmetric, so negative peaks keep their sign.
    torch.testing.assert_close(noisy_audio, audio.clamp(-0.5, 0.5))

    noisy_audio = transform(audio.numpy())
    assert isinstance(noisy_audio, Tensor)


def test_break_transform() -> None:
    """Test break transform."""
    transform = BreakTransform(p=1.0)
    audio = sine_wave(800, 1, 16000)
    noisy_audio = transform(audio.clone())

    assert isinstance(noisy_audio, Tensor)
    assert audio.shape == noisy_audio.shape
    assert not torch.isclose(audio, noisy_audio).all()

    noisy_audio = transform(audio.numpy())
    assert isinstance(noisy_audio, Tensor)


def test_reverb_from_soundboard() -> None:
    """Test reverb from soundboard."""
    transform = ReverbFromSoundboard(p=1.0)
    audio = sine_wave(800, 1, 16000)
    noisy_audio = transform(audio.clone())

    assert isinstance(noisy_audio, Tensor)
    assert audio.shape == noisy_audio.shape
    assert not torch.isclose(audio, noisy_audio).all()

    noisy_audio = transform(audio.numpy())
    assert isinstance(noisy_audio, Tensor)


def test_spec_transform() -> None:
    """Test spec transform."""
    transform = SpecTransform(p=1.0)
    audio = sine_wave(800, 1, 16000)
    noisy_audio = transform(audio.clone())

    assert isinstance(noisy_audio, Tensor)
    assert audio.shape == noisy_audio.shape
    assert not torch.isclose(audio, noisy_audio).all()

    noisy_audio = transform(audio.numpy())
    assert isinstance(noisy_audio, Tensor)


def test_vol_transform() -> None:
    """Test vol transform."""
    transform = VolTransform(p=1.0, sample_rate=16000)
    audio = sine_wave(800, 1, 16000)
    noisy_audio = transform(audio.clone())

    assert isinstance(noisy_audio, Tensor)
    assert audio.shape == noisy_audio.shape
    assert not torch.isclose(audio, noisy_audio).all()

    noisy_audio = transform(audio.numpy())
    assert isinstance(noisy_audio, Tensor)


def test_noise_from_file(tmpdir) -> None:
    """Test noise from file."""
    save_path = Path(tmpdir) / "noises"
    save_path.mkdir(exist_ok=True, parents=True)

    audio = sine_wave(800, 1, 16000)
    torchaudio.save(str(save_path / "noise.flac"), torch.randn_like(audio), 16000)
    noise = AudioDecoder(
        save_path / "noise.flac", sample_rate=16000
    ).get_all_samples().data

    transform = NoiseFromFile(save_path, p=1.0, sample_rate=16000, num_samples=1)
    noisy_audio = transform(audio.numpy())

    torch.testing.assert_close(noisy_audio, audio + noise)
    torch.testing.assert_close(noise, noisy_audio - audio)
    torch.testing.assert_close(audio, noisy_audio - noise)


def test_reverb_from_file() -> None:
    """Test reverb from file."""
    audio = sine_wave(800, 1, 8000)

    transform = ReverbFromFile(
        Path("tests/assets/reverb"),
        p=1.0,
        sample_rate=8000,
        num_samples=1,
    )

    noisy_audio = transform(audio.clone())
    assert isinstance(noisy_audio, Tensor)
    assert audio.shape == noisy_audio.shape
    assert not torch.isclose(audio, noisy_audio).all()

    noisy_audio = transform(audio.numpy())
    assert isinstance(noisy_audio, Tensor)


def test_freq_mask() -> None:
    """Test freq mask."""
    spec = torch.ones(1, 2048, 100)
    noisy_spec = FreqMask(num_masks=2, size=80, p=1.0)(spec)
    assert noisy_spec.shape == spec.shape
    assert noisy_spec.sum() < spec.sum()


def test_time_mask() -> None:
    """Test time mask."""
    spec = torch.ones(1, 2048, 100)
    noisy_spec = TimeMask(num_masks=2, size=20, p=1.0)(spec)
    assert noisy_spec.shape == spec.shape
    assert noisy_spec.sum() < spec.sum()


@pytest.mark.parametrize("sample_rate", [8000, 24000, 48000])
def test_aligned_room_simulator(sample_rate: int) -> None:
    """The direct path of the reverberant output lines up with the input."""
    transform = AlignedRoomSimulator(
        p=1.0, leave_length_unchanged=True, use_ray_tracing=False
    )
    impulse = np.zeros((1, sample_rate), dtype=np.float32)
    impulse[0, 1000] = 1.0

    for _ in range(5):
        output = transform(impulse, sample_rate)
        assert output.shape == impulse.shape
        assert output.dtype == impulse.dtype
        assert abs(int(np.argmax(np.abs(output))) - 1000) <= 1


@pytest.mark.parametrize("sample_rate", [8000, 24000, 48000])
def test_aligned_room_simulator_level(sample_rate: int) -> None:
    """Without reflections, the output is as loud as the input."""
    transform = AlignedRoomSimulator(
        p=1.0, max_order=0, leave_length_unchanged=True, use_ray_tracing=False
    )
    audio = 0.1 * sine_wave(800, 1, sample_rate).numpy()

    for _ in range(5):
        output = transform(audio, sample_rate)
        assert output.dtype == audio.dtype
        assert np.std(output) == pytest.approx(np.std(audio), rel=0.05)
