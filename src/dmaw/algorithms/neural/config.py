import json
from pathlib import Path
from typing import Any

import yaml

from dmaw.algorithms.neural.network_config import MessageConfig, STFTConfig


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        if path.suffix in {".yaml", ".yml"}:
            return yaml.safe_load(f)

        if path.suffix == ".json":
            return json.load(f)

    raise ValueError(f"Unsupported config format: {path.suffix}")


def cfg_get(cfg: dict[str, Any], path: str, default=None):
    current = cfg

    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]

    return current


def make_stft_config(cfg: dict[str, Any]) -> STFTConfig:
    return STFTConfig(
        n_fft=int(cfg_get(cfg, "stft.n_fft", 1023)),
        win_length=int(cfg_get(cfg, "stft.win_length", 1023)),
        hop_length=int(cfg_get(cfg, "stft.hop_length", 511)),
        n_frames=int(cfg_get(cfg, "stft.n_frames", 64)),
        eps=float(cfg_get(cfg, "stft.eps", 1.0e-8)),
        center=bool(cfg_get(cfg, "stft.center", True)),
        pad_mode=str(cfg_get(cfg, "stft.pad_mode", "reflect")),
        normalized=bool(cfg_get(cfg, "stft.normalized", False)),
        onesided=bool(cfg_get(cfg, "stft.onesided", True)),
    )


def make_message_config(cfg: dict[str, Any]) -> MessageConfig:
    return MessageConfig(
        num_bits=int(cfg_get(cfg, "model.num_bits", 512)),
        latent_h=int(cfg_get(cfg, "model.latent_h", 16)),
        latent_w=int(cfg_get(cfg, "model.latent_w", 2)),
    )
