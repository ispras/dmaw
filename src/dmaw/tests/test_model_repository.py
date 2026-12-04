"""Network-free tests for Hugging Face model resolution and cache reuse."""

import logging
from pathlib import Path
from typing import Any

import pytest

from dmaw.algorithms.neural import backend, model_repository
from dmaw.algorithms.neural.model_repository import (
    ModelArtifacts,
    ModelRepositoryError,
    resolve_model_artifacts,
)
from dmaw.settings import Settings

_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _mock_hub_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    cache_dir = tmp_path / "hub-cache"
    snapshot = cache_dir / "models--dmt-obd--dmaw" / "snapshots" / _REVISION
    manifest_path = snapshot / "models.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        """models:
  loc64:
    latest: v2.0
    versions:
      v1.0:
        config: loc64/v1.0/loc64.yaml
        weights: loc64/v1.0/loc64.safetensors
      v2.0:
        config: loc64/v2.0/loc64.yaml
        weights: loc64/v2.0/loc64.safetensors
  sync72:
    latest: v1.0
    versions:
      v1.0:
        config: sync72/v1.0/sync72.yaml
        weights: sync72/v1.0/sync72.safetensors
""",
        encoding="utf-8",
    )

    calls: list[dict[str, Any]] = []
    downloads: list[str] = []
    cache: dict[tuple[str, str], Path] = {
        ("main", "models.yaml"): manifest_path,
    }

    def fake_download(**kwargs: Any) -> str:
        calls.append(kwargs)
        cache_key = (kwargs["revision"], kwargs["filename"])
        if cache_key not in cache:
            path = snapshot / kwargs["filename"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("cached artifact", encoding="utf-8")
            cache[cache_key] = path
            downloads.append(kwargs["filename"])
        return str(cache[cache_key])

    def fake_cache_lookup(
        repo_id: str,
        filename: str,
        cache_dir: Path | None = None,
        revision: str | None = None,
        repo_type: str | None = None,
    ) -> str | None:
        del repo_id, cache_dir, repo_type
        cached_path = cache.get((revision or "main", filename))
        return str(cached_path) if cached_path is not None else None

    monkeypatch.setattr(model_repository, "hf_hub_download", fake_download)
    monkeypatch.setattr(model_repository, "try_to_load_from_cache", fake_cache_lookup)
    monkeypatch.setenv("DMAW_CACHE_DIR", str(cache_dir))
    return calls, downloads


def test_model_artifacts_use_manifest_latest_and_reuse_hub_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls, downloads = _mock_hub_cache(monkeypatch, tmp_path)
    caplog.set_level(logging.INFO, logger=model_repository.__name__)

    first = resolve_model_artifacts("loc64")
    second = resolve_model_artifacts("loc64")

    assert first.version == "v2.0"
    assert first.revision == _REVISION
    assert first.config_path.name == "loc64.yaml"
    assert first.weights_path.name == "loc64.safetensors"
    assert second == first
    assert downloads == ["loc64/v2.0/loc64.yaml", "loc64/v2.0/loc64.safetensors"]
    assert len(calls) == 6
    assert all(call["cache_dir"] == tmp_path / "hub-cache" for call in calls)
    assert all(call["repo_id"] == "dmt-obd/dmaw" for call in calls)
    assert {call["revision"] for call in calls[1:3]} == {_REVISION}
    assert "Looking for neural model 'loc64' (requested version: latest)" in caplog.text
    assert "Neural model 'loc64' version 'v2.0' found in cache" in caplog.text
    assert str(first.config_path) in caplog.text
    assert str(first.weights_path) in caplog.text
    assert "Downloaded config for neural model 'loc64' version 'v2.0'" in caplog.text
    assert "Downloaded weights for neural model 'loc64' version 'v2.0'" in caplog.text


def test_model_artifacts_allow_explicit_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _mock_hub_cache(monkeypatch, tmp_path)

    artifacts = resolve_model_artifacts("loc64", version="v1.0")

    assert artifacts.version == "v1.0"
    assert artifacts.config_path.as_posix().endswith("loc64/v1.0/loc64.yaml")


def test_model_artifact_resolution_can_be_forced_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls, _ = _mock_hub_cache(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    resolve_model_artifacts("sync72")

    assert calls
    assert all(call["local_files_only"] for call in calls)


def test_missing_model_has_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _mock_hub_cache(monkeypatch, tmp_path)

    with pytest.raises(ModelRepositoryError, match="Model 'unknown' is not available"):
        resolve_model_artifacts("unknown")


def test_hub_failure_falls_back_to_cached_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls, downloads = _mock_hub_cache(monkeypatch, tmp_path)
    real_mock = model_repository.hf_hub_download

    def offline_after_initial_attempt(**kwargs: Any) -> str:
        if kwargs["filename"] == "models.yaml" and not kwargs["local_files_only"]:
            calls.append(kwargs)
            raise ConnectionError("network unavailable")
        return real_mock(**kwargs)

    monkeypatch.setattr(
        model_repository, "hf_hub_download", offline_after_initial_attempt
    )

    artifacts = resolve_model_artifacts("loc64")

    assert artifacts.version == "v2.0"
    assert downloads == ["loc64/v2.0/loc64.yaml", "loc64/v2.0/loc64.safetensors"]
    assert any(call["filename"] == "models.yaml" for call in calls)


def test_backend_logs_loaded_model_and_artifact_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config_path = tmp_path / "loc64.yaml"
    weights_path = tmp_path / "loc64.safetensors"
    artifacts = ModelArtifacts(
        model="loc64",
        version="v1.0",
        revision=_REVISION,
        config_path=config_path,
        weights_path=weights_path,
    )

    class FakeInference:
        def __init__(self, _config: Any) -> None:
            pass

    monkeypatch.setattr(backend, "resolve_model_artifacts", lambda **_: artifacts)
    monkeypatch.setattr(backend, "WatermarkInference", FakeInference)
    caplog.set_level(logging.INFO, logger=backend.__name__)

    backend.NeuralWatermarkCoder(Settings.from_profile("loc64"))

    assert "Loaded neural model 'loc64' version 'v1.0'" in caplog.text
    assert str(config_path) in caplog.text
    assert str(weights_path) in caplog.text
