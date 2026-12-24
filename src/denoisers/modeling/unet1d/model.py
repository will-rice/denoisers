"""UNet1D model."""

from typing import Any, Optional

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel

from denoisers.modeling.outputs import DenoiserModelOutputs
from denoisers.modeling.unet1d.config import DEFAULT_CHANNELS, UNet1DConfig
from denoisers.modeling.unet1d.modules import MidBlock1D, build_decoder, build_encoder

UNet1DModelOutputs = DenoiserModelOutputs


class UNet1DModel(PreTrainedModel):
    """Pretrained UNet1D Model."""

    config_class: Any = UNet1DConfig

    def __init__(self, config: UNet1DConfig) -> None:
        super().__init__(config)
        self.config = config
        self.model = UNet1D(
            channels=config.channels,
            kernel_size=config.kernel_size,
            num_groups=config.num_groups,
            activation=config.activation,
            dropout=config.dropout,
            norm_type=config.norm_type,
            legacy_layout=config.legacy_layout,
        )
        self.post_init()

    def forward(self, inputs: Tensor) -> UNet1DModelOutputs:
        """Forward Pass."""
        if self.config.autoencoder:
            audio = self.model(inputs)
            return UNet1DModelOutputs(audio=audio)
        else:
            noise = self.model(inputs)
            denoised = inputs - noise
            return UNet1DModelOutputs(audio=denoised, noise=noise)


class UNet1D(nn.Module):
    """UNet1D model."""

    def __init__(
        self,
        channels: tuple[int, ...] = DEFAULT_CHANNELS,
        kernel_size: int = 3,
        num_groups: Optional[int] = None,
        activation: str = "silu",
        dropout: float = 0.1,
        norm_type: str = "layer",
        legacy_layout: bool = False,
    ) -> None:
        super().__init__()
        self.in_conv = nn.Conv1d(
            1,
            channels[0],
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        block_kwargs: dict[str, Any] = {
            "kernel_size": kernel_size,
            "num_groups": num_groups,
            "dropout": dropout,
            "activation": activation,
            "norm_type": norm_type,
            "legacy_layout": legacy_layout,
        }
        self.encoder_layers = build_encoder(channels, **block_kwargs)
        self.middle = MidBlock1D(channels[-1], channels[-1], **block_kwargs)
        self.decoder_layers = build_decoder(channels, **block_kwargs)
        self.out_conv = nn.Sequential(
            nn.Conv1d(channels[0] + 1, 1, kernel_size=1, padding=0),
            nn.Tanh(),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        """Forward Pass."""
        out = self.in_conv(inputs)

        skips = []
        for layer in self.encoder_layers:
            out = layer(out)
            skips.append(out)

        out = self.middle(out)

        for skip, layer in zip(reversed(skips), self.decoder_layers, strict=False):
            out = layer(out[..., : skip.size(-1)] + skip)

        out = torch.concat([out, inputs], dim=1)
        out = self.out_conv(out)

        return out.float()
