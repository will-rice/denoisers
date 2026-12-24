"""Test audio datasets."""

import random
from pathlib import Path

import numpy as np
import pytest
import torchaudio

from denoisers.datasets.audio import AudioDataset
from denoisers.testing import sine_wave


def test_audio_dataset(tmpdir):
    """Test audio dataset."""
    save_root = Path(tmpdir) / "test_dataset"
    save_root.mkdir(exist_ok=True, parents=True)
    save_path = save_root / "sample.flac"

    audio = sine_wave(800, 1, 16000)
    torchaudio.save(str(save_path), audio, 16000)

    dataset = AudioDataset(save_path.parent, sample_rate=16000, max_length=16384)
    assert len(dataset) == 1
    batch = dataset[0]
    assert batch.audio.shape == (1, 16384)
    assert batch.noisy.shape == (1, 16384)
    assert batch.lengths.shape == ()


def test_noise_scales_with_audio_level(tmp_path: Path) -> None:
    """Quiet recordings get proportionally quieter noise."""
    dataset = AudioDataset(tmp_path, sample_rate=16000, max_length=16000)
    audio = sine_wave(800, 1, 16000).numpy()

    residuals = []
    for level in (0.5, 0.005):
        random.seed(0)
        np.random.seed(0)
        clean = level * audio
        noisy = dataset._transforms(clean, sample_rate=16000)
        residuals.append(np.std(noisy - clean) / level)

    assert residuals[0] > 0
    assert residuals[1] == pytest.approx(residuals[0], rel=0.01)
