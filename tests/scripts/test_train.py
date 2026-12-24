"""Tests for the train script."""

import sys
from pathlib import Path
from unittest import mock

import pytest

from denoisers.scripts import train


def test_default_num_devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Training starts on one device by default, with or without a GPU."""
    argv = ["train", "unet1d", "name", str(tmp_path), "--log_path", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train.loggers, "WandbLogger", mock.Mock())
    trainer = mock.Mock()
    monkeypatch.setattr(train, "Trainer", trainer)

    train.main()

    assert trainer.call_args.kwargs["devices"] == 1
    assert trainer.call_args.kwargs["strategy"] == "auto"
    trainer.return_value.fit.assert_called_once()
