"""Lazy model artifact resolution through the Hugging Face Hub cache."""

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import Timeout

MODEL_REPOSITORY = "dmt-obd/dmaw"
MODEL_MANIFEST = "models.yaml"
logger = logging.getLogger(__name__)
_SNAPSHOT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_HUB_DOWNLOAD_ERRORS = (
    ConnectionError,
    RequestsConnectionError,
    Timeout,
    EntryNotFoundError,
    HfHubHTTPError,
)


class ModelRepositoryError(RuntimeError):
    """Raised when a model or one of its Hub artifacts cannot be resolved."""


@dataclass(frozen=True)
class ModelArtifacts:
    """Resolved files for one model version from a single Hub revision."""

    model: str
    version: str
    revision: str
    config_path: Path
    weights_path: Path


def _cache_dir(configured: Path | None) -> Path | None:
    env_dir = os.environ.get("DMAW_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    return configured.expanduser() if configured is not None else None


def _cache_location(cache_dir: Path | None) -> Path:
    """Return the effective Hub cache directory for error messages."""
    return cache_dir or Path(constants.HF_HUB_CACHE)


def _filesystem_error(
    filename: str, cache_dir: Path | None, error: OSError
) -> ModelRepositoryError:
    location = Path(error.filename) if error.filename else _cache_location(cache_dir)
    if isinstance(error, PermissionError):
        return ModelRepositoryError(
            f"Permission denied while accessing the Hugging Face cache at "
            f"'{location}' while retrieving {filename!r}. Choose a writable cache "
            "directory with DMAW_CACHE_DIR, for example: "
            "export DMAW_CACHE_DIR=$HOME/.cache/dmaw."
        )
    return ModelRepositoryError(
        f"Filesystem error while accessing the Hugging Face cache at '{location}' "
        f"while retrieving {filename!r}: {error}. Check directory permissions, "
        "available disk space, and mount status, or choose another directory with "
        "DMAW_CACHE_DIR."
    )


def _download_file(
    filename: str,
    revision: str,
    cache_dir: Path | None,
    local_files_only: bool,
) -> Path:
    arguments: dict[str, Any] = {
        "repo_id": MODEL_REPOSITORY,
        "filename": filename,
        "revision": revision,
        "cache_dir": cache_dir,
        "local_files_only": local_files_only,
    }
    try:
        return Path(hf_hub_download(**arguments))
    except PermissionError as error:
        raise _filesystem_error(filename, cache_dir, error) from error
    except _HUB_DOWNLOAD_ERRORS as error:
        if not local_files_only:
            try:
                arguments["local_files_only"] = True
                return Path(hf_hub_download(**arguments))
            except PermissionError as cache_error:
                raise _filesystem_error(
                    filename, cache_dir, cache_error
                ) from cache_error
            except _HUB_DOWNLOAD_ERRORS:
                pass
            except OSError as cache_error:
                raise _filesystem_error(
                    filename, cache_dir, cache_error
                ) from cache_error
        if local_files_only:
            detail = (
                " The file is not available in the local cache; connect to the "
                "network once or use a cache containing this model."
            )
        else:
            detail = (
                " Check the network connection, repository access, and requested "
                "model version."
            )
        raise ModelRepositoryError(
            f"Unable to retrieve {filename!r} from Hugging Face repository "
            f"{MODEL_REPOSITORY!r}.{detail} Hugging Face reported: {error}"
        ) from error
    except OSError as error:
        raise _filesystem_error(filename, cache_dir, error) from error


def _snapshot_revision(manifest_path: Path) -> str:
    """Return the immutable Hub commit containing the downloaded manifest."""
    for parent in manifest_path.parents:
        if parent.parent.name == "snapshots" and _SNAPSHOT_PATTERN.fullmatch(
            parent.name
        ):
            return parent.name
    # Nonstandard local cache paths are useful in tests and custom Hub setups.
    return "main"


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ModelRepositoryError(f"Unable to read model manifest: {path}") from error
    if not isinstance(manifest, dict) or not isinstance(manifest.get("models"), dict):
        raise ModelRepositoryError(
            f"Invalid Hugging Face model manifest structure: {path}"
        )
    return manifest["models"]


def _cached_path(filename: str, revision: str, cache_dir: Path | None) -> Path | None:
    cached = try_to_load_from_cache(
        repo_id=MODEL_REPOSITORY,
        filename=filename,
        revision=revision,
        cache_dir=cache_dir,
    )
    return Path(cached) if isinstance(cached, str) else None


def resolve_model_artifacts(
    model: str,
    version: str | None = None,
    cache_dir: Path | None = None,
    local_files_only: bool = False,
) -> ModelArtifacts:
    """Resolve one profile/version and download only its config and weights.

    The manifest is a small repository index. Its immutable commit is used for
    both artifacts so a config can never be paired with weights from another
    update to the repository.
    """
    logger.info(
        "Looking for neural model '%s' (requested version: %s) in Hugging Face "
        "repository '%s'.",
        model,
        version or "latest",
        MODEL_REPOSITORY,
    )
    effective_cache = _cache_dir(cache_dir)
    offline = local_files_only or os.environ.get("HF_HUB_OFFLINE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    manifest_path = _download_file(
        MODEL_MANIFEST, "main", effective_cache, local_files_only=offline
    )
    models = _read_manifest(manifest_path)
    model_info = models.get(model)
    if not isinstance(model_info, dict):
        raise ModelRepositoryError(
            f"Model {model!r} is not available in {MODEL_REPOSITORY!r}. "
            f"Available models: {', '.join(sorted(models))}."
        )

    selected_version = version or model_info.get("latest")
    versions = model_info.get("versions")
    version_info = (
        versions.get(selected_version) if isinstance(versions, dict) else None
    )
    if not isinstance(version_info, dict):
        available = (
            ", ".join(sorted(versions)) if isinstance(versions, dict) else "none"
        )
        raise ModelRepositoryError(
            f"Version {selected_version!r} is not available for model {model!r}. "
            f"Available versions: {available}."
        )

    config_name = version_info.get("config")
    weights_name = version_info.get("weights")
    if not isinstance(config_name, str) or not isinstance(weights_name, str):
        raise ModelRepositoryError(
            f"Model manifest entry for {model!r} version {selected_version!r} "
            "must specify string paths for 'config' and 'weights'."
        )

    revision = _snapshot_revision(manifest_path)
    try:
        cached_config = _cached_path(config_name, revision, effective_cache)
        cached_weights = _cached_path(weights_name, revision, effective_cache)
    except OSError as error:
        raise _filesystem_error(MODEL_MANIFEST, effective_cache, error) from error
    if cached_config is not None and cached_weights is not None:
        logger.info(
            "Neural model '%s' version '%s' found in cache: config=%s; weights=%s.",
            model,
            selected_version,
            cached_config,
            cached_weights,
        )
    else:
        if cached_config is not None:
            logger.info(
                "Config for neural model '%s' version '%s' found in cache at %s.",
                model,
                selected_version,
                cached_config,
            )
        if cached_weights is not None:
            logger.info(
                "Weights for neural model '%s' version '%s' found in cache at %s.",
                model,
                selected_version,
                cached_weights,
            )
        logger.info(
            "Downloading missing files for neural model '%s' version '%s'.",
            model,
            selected_version,
        )

    config_path = _download_file(config_name, revision, effective_cache, offline)
    weights_path = _download_file(weights_name, revision, effective_cache, offline)
    for artifact_name, cached_path, resolved_path in (
        ("config", cached_config, config_path),
        ("weights", cached_weights, weights_path),
    ):
        if cached_path is None:
            logger.info(
                "Downloaded %s for neural model '%s' version '%s' to %s.",
                artifact_name,
                model,
                selected_version,
                resolved_path,
            )
    return ModelArtifacts(
        model=model,
        version=str(selected_version),
        revision=revision,
        config_path=config_path,
        weights_path=weights_path,
    )
