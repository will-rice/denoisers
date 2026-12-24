"""General utilities for the denoisers."""

from collections.abc import Iterable, Sequence
from typing import Any, Optional

import librosa
import matplotlib.pyplot as plt
import torch
import torchaudio
import wandb

SPEC_FN = torchaudio.transforms.Spectrogram(
    n_fft=2048,
    win_length=1024,
    hop_length=256,
    center=True,
    pad_mode="constant",
    power=2.0,
)


def sequence_mask(length: Any, max_length: Optional[Any] = None) -> torch.Tensor:
    """Create a boolean mask from sequence lengths."""
    if max_length is None:
        max_length = length.max()
    x = torch.arange(max_length, dtype=length.dtype, device=length.device)
    mask = x.unsqueeze(0) < length.unsqueeze(1)
    return mask.unsqueeze(1)


def _log_image_grid(rows: Iterable[Sequence[Any]], name: str) -> None:
    """Log a (clean, noisy, preds) image grid to wandb, one example per row."""
    rows = list(rows)
    fig, axes = plt.subplots(len(rows), 3, figsize=(20, 5 * len(rows)), squeeze=False)
    for row_axes, images in zip(axes, rows, strict=True):
        for ax, image, title in zip(
            row_axes, images, ("clean", "noisy", "preds"), strict=True
        ):
            ax.imshow(image, origin="lower", aspect="auto")
            ax.axis("off")
            ax.set_title(title)

    wandb.log({f"{name}_images": wandb.Image(fig)})
    plt.close(fig)


def plot_image_batch(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    preds: torch.Tensor,
    name: str,
) -> None:
    """Plot a batch of images and log them to wandb."""
    images = [x.squeeze(1).float().numpy(force=True)[:5] for x in (clean, noisy, preds)]
    _log_image_grid(zip(*images, strict=False), name)


def plot_image_from_audio(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    preds: torch.Tensor,
    lengths: torch.Tensor,
    name: str,
) -> None:
    """Plot spectrograms of a batch of audio and log them to wandb."""
    audio = [x.squeeze(1).float().cpu().detach()[:5] for x in (clean, noisy, preds)]
    rows = [
        [librosa.power_to_db(SPEC_FN(x[:length])) for x in example]
        for *example, length in zip(*audio, lengths, strict=False)
    ]
    _log_image_grid(rows, name)


def log_audio_batch(
    clean: torch.Tensor,
    noisy: torch.Tensor,
    preds: torch.Tensor,
    lengths: torch.Tensor,
    name: str,
    sample_rate: int = 24000,
) -> None:
    """Log a batch of audio to wandb."""
    np_clean = clean.squeeze(1).float().numpy(force=True)[0][: int(lengths[0])]
    np_noisy = noisy.squeeze(1).float().numpy(force=True)[0][: int(lengths[0])]
    np_preds = preds.squeeze(1).float().numpy(force=True)[0][: int(lengths[0])]

    wandb.log(
        {
            f"{name}_audio": {
                f"{name}_clean": wandb.Audio(np_clean, sample_rate=sample_rate),
                f"{name}_noisy": wandb.Audio(np_noisy, sample_rate=sample_rate),
                f"{name}_pred": wandb.Audio(np_preds, sample_rate=sample_rate),
            },
        },
    )
