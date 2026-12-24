"""Test transforms."""

import numpy as np
import pytest

from denoisers.testing import sine_wave
from denoisers.transforms import AlignedRoomSimulator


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
