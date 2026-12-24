"""Tests for the publish script."""

import sys
from pathlib import Path

import pytest
import torch

from denoisers import UNet1DConfig, UNet1DModel
from denoisers.scripts import publish


def test_publishes_saved_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model pushed to the hub has the weights and config saved at the path."""
    saved = UNet1DModel(UNet1DConfig(channels=(8, 16)))
    saved.save_pretrained(tmp_path)

    pushed = {}
    monkeypatch.setattr(
        UNet1DModel, "push_to_hub", lambda self, name: pushed.update({name: self})
    )
    monkeypatch.setattr(sys, "argv", ["publish", "unet1d", "name", str(tmp_path)])
    publish.main()

    assert tuple(pushed["name"].config.channels) == (8, 16)
    for key, value in saved.state_dict().items():
        torch.testing.assert_close(pushed["name"].state_dict()[key], value)
