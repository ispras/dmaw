"""CLI option tests."""

import sys
from pathlib import Path

import numpy as np
import pytest
from bitarray import bitarray

from dmaw import __main__ as cli
from dmaw.algorithms.fsvc.results import FSVCExtractResult
from dmaw.algorithms.neural.results import NeuralExtractResult
from dmaw.settings import Settings


def _run_embed_cli(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    device: str,
    model_version: str | None = None,
) -> Settings:
    captured: dict[str, Settings] = {}

    def fake_embed_io(
        settings: Settings,
        input_path: Path | None,
        output_path: Path | None,
        data: str,
        self_test: bool = False,
    ) -> bool:
        captured["settings"] = settings
        return True

    monkeypatch.setattr(cli, "embed_io", fake_embed_io)
    arguments = [
        "dmaw",
        "--embed",
        "deadbeaf",
        "-i",
        "input.wav",
        "-o",
        "output.wav",
        "-p",
        profile,
        "--device",
        device,
    ]
    if model_version is not None:
        arguments.extend(["--model-version", model_version])
    monkeypatch.setattr(sys, "argv", arguments)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 0
    return captured["settings"]


def test_device_option_is_applied_to_neural_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _run_embed_cli(monkeypatch, "loc64", "cpu")

    assert settings.profile == "loc64"
    assert settings.neural.device == "cpu"


def test_device_option_is_ignored_for_fsvc_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _run_embed_cli(monkeypatch, "fsvc-light", "not-a-device")

    assert settings.profile == "fsvc-light"
    assert settings.neural.device is None


def test_model_version_option_is_applied_to_neural_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _run_embed_cli(monkeypatch, "loc64", "cpu", "v1.0")

    assert settings.neural.model_version == "v1.0"


def test_neural_extraction_logs_watermark_presence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[str] = []
    result = NeuralExtractResult(
        rate=22050,
        wm_audio=np.zeros(1, dtype=np.float32),
        watermark=bitarray("1"),
        watermark_present=True,
    )
    monkeypatch.setattr(cli, "info", messages.append)

    cli._log_extraction_status(result, 0.99)

    assert messages == ["watermark_present: True"]


def test_fsvc_extraction_logs_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[str] = []
    result = FSVCExtractResult(
        rate=22050,
        wm_audio=np.zeros(1, dtype=np.float32),
    )
    monkeypatch.setattr(cli, "info", messages.append)

    cli._log_extraction_status(result, 0.8765)

    assert messages == ["confidence: 87.65%"]
