"""Transforms."""

import numpy as np
import pyroomacoustics as pra
from audiomentations import RoomSimulator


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
