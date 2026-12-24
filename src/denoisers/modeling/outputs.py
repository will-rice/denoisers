"""Model outputs."""

from typing import Optional

from torch import Tensor


class DenoiserModelOutputs:
    """Denoised audio and, for models that predict it, the estimated noise."""

    def __init__(self, audio: Tensor, noise: Optional[Tensor] = None) -> None:
        self.audio = audio
        self.noise = noise
