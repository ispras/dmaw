"""Closed-loop tests for the public profile task interface."""

import math
from pathlib import Path

import librosa
import numpy as np
import pytest
import torch
from bitarray import bitarray
from bitarray.util import hex2ba

from dmaw.algorithms.neural.model_repository import (
    ModelRepositoryError,
    resolve_model_artifacts,
)
from dmaw.misc.metrics import ExtractMetrics
from dmaw.settings import Settings
from dmaw.tasks import build_embed_task, build_extract_task


@pytest.fixture(scope="session")
def sample_audio() -> tuple[np.ndarray, int]:
    """Load the repository's short, deterministic audio fixture."""
    audio_path = Path(__file__).resolve().parents[3] / "test" / "original.wav"
    audio, sample_rate = librosa.load(audio_path, sr=None, mono=True)
    return audio, sample_rate


def _profile_payload(profile: str) -> bitarray:
    """Build a fixed hex payload with the length required by the profile."""
    mode = Settings.from_profile(profile).profile_spec.neural
    payload_bits = mode.payload_bits if mode is not None else 256
    hex_length = payload_bits // 4
    payload_hex = ("deadbeaf" * math.ceil(hex_length / 8))[:hex_length]
    return hex2ba(payload_hex)


def _assert_profile_round_trip(
    profile: str,
    sample_audio: tuple[np.ndarray, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embed and extract one profile's payload, requiring zero bit errors."""
    settings = Settings.from_profile(profile)
    if settings.profile_spec.neural is not None:
        try:
            artifacts = resolve_model_artifacts(profile, local_files_only=True)
        except ModelRepositoryError as error:
            pytest.skip(f"Neural model is not cached locally: {error}")
        settings.neural.model_version = artifacts.version
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        if not torch.cuda.is_available():
            pytest.skip("Neural profile integration tests require a CUDA device")

    audio, sample_rate = sample_audio
    payload = _profile_payload(profile)
    embed_task = build_embed_task(settings)
    embed_result = embed_task.embed(audio, payload, sample_rate)

    assert embed_result.wm_audio is not None
    assert len(embed_result.wm_audio) == len(audio)

    extract_result = build_extract_task(settings).extract(
        embed_result.wm_audio, sample_rate
    )
    extracted, confidence = ExtractMetrics(extract_result).watermark()

    assert extracted == payload
    assert confidence > 0.0


def test_fsvc_light_profile_round_trip(
    sample_audio: tuple[np.ndarray, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_profile_round_trip("fsvc-light", sample_audio, monkeypatch)


def test_fsvc_medium_profile_round_trip(
    sample_audio: tuple[np.ndarray, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_profile_round_trip("fsvc-medium", sample_audio, monkeypatch)


def test_fsvc_hard_profile_round_trip(
    sample_audio: tuple[np.ndarray, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_profile_round_trip("fsvc-hard", sample_audio, monkeypatch)


def test_sync72_profile_round_trip(
    sample_audio: tuple[np.ndarray, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_profile_round_trip("sync72", sample_audio, monkeypatch)


def test_loc64_profile_round_trip(
    sample_audio: tuple[np.ndarray, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_profile_round_trip("loc64", sample_audio, monkeypatch)


def test_loc256_profile_round_trip(
    sample_audio: tuple[np.ndarray, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_profile_round_trip("loc256", sample_audio, monkeypatch)


def test_sync256_profile_round_trip(
    sample_audio: tuple[np.ndarray, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_profile_round_trip("sync256", sample_audio, monkeypatch)
