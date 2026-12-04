"""PyTorch adapter for the neural watermark profiles."""

import logging

import numpy as np
import torch
from bitarray import bitarray
from numpy.typing import NDArray

from dmaw.algorithms.base import Coder
from dmaw.algorithms.neural.audio_utils import resample_mono
from dmaw.algorithms.neural.inference import (
    WatermarkInference,
    WatermarkInferenceConfig,
)
from dmaw.algorithms.neural.model_repository import resolve_model_artifacts
from dmaw.algorithms.neural.payload import sync_bits_tensor
from dmaw.algorithms.neural.results import NeuralExtractOutput
from dmaw.settings import Settings

logger = logging.getLogger(__name__)


def _resolve_device(requested: str | None) -> torch.device:
    value = (requested or "auto").lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"PyTorch CUDA device {value!r} was requested, but CUDA is unavailable"
        )
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("neural.device must be 'auto', 'cpu', 'cuda' or 'cuda:N'")
    if device.type == "cuda" and device.index is not None:
        if device.index >= torch.cuda.device_count():
            raise ValueError(
                f"CUDA device index {device.index} is out of range; "
                f"PyTorch sees {torch.cuda.device_count()} device(s)"
            )
    return device


class NeuralWatermarkCoder(Coder[NDArray[np.float32], NeuralExtractOutput]):
    """Use the source PyTorch inference implementation for one neural profile."""

    sample_rate = 22050

    def __init__(self, settings: Settings):
        profile = settings.profile
        mode = settings.profile_spec.neural
        if mode is None:
            raise ValueError(f"Unsupported neural profile: {profile}")

        cache_dir = settings.neural.cache_dir or settings.neural.checkpoint_dir
        artifacts = resolve_model_artifacts(
            model=profile,
            version=settings.neural.model_version,
            cache_dir=cache_dir,
        )
        device = _resolve_device(settings.neural.device)
        inference_config = WatermarkInferenceConfig(
            checkpoint_path=artifacts.weights_path,
            config_path=artifacts.config_path,
            message_mode=profile,
            device=device,
            batch_size=settings.neural.batch_size,
        )
        self.inference = WatermarkInference(inference_config)
        logger.info(
            "Loaded neural model '%s' version '%s'; config path: %s; weights path: %s.",
            artifacts.model,
            artifacts.version,
            artifacts.config_path,
            artifacts.weights_path,
        )
        self.profile = profile
        self.mode = mode
        self.device = device

    def _to_model_audio(
        self, audio: NDArray[np.float32], source_rate: int
    ) -> torch.Tensor:
        waveform = torch.as_tensor(np.asarray(audio), dtype=torch.float32).reshape(-1)
        return resample_mono(waveform, source_rate, self.sample_rate).to(self.device)

    def _to_source_rate(
        self, audio: torch.Tensor, target_length: int, target_rate: int
    ) -> NDArray[np.float32]:
        waveform = resample_mono(audio, self.sample_rate, target_rate)
        waveform = waveform[:target_length]
        if waveform.numel() < target_length:
            waveform = torch.nn.functional.pad(
                waveform, (0, target_length - waveform.numel())
            )
        return waveform.detach().cpu().numpy().astype(np.float32, copy=False)

    def _message(self, data: bitarray) -> torch.Tensor:
        if len(data) != self.mode.payload_bits:
            raise ValueError(
                f"Profile {self.profile!r} requires {self.mode.payload_bits} payload "
                f"bits ({self.mode.payload_bits // 8} bytes), got {len(data)} bits"
            )
        payload = torch.tensor(data.tolist(), dtype=torch.float32)
        if self.mode.sync_bits:
            sync = sync_bits_tensor(torch.device("cpu"), self.profile).reshape(-1)
            payload = torch.cat((payload, sync))
        return payload.reshape(1, -1).to(self.device)

    def embed(
        self,
        signal: NDArray[np.float32],
        data: bitarray,
        sample_rate: int | None = None,
    ) -> NDArray[np.float32]:
        source_rate = sample_rate if sample_rate is not None else self.sample_rate
        waveform = self._to_model_audio(signal, source_rate)
        marked = self.inference.embed(waveform, self._message(data)).clamp(-1.0, 1.0)
        return self._to_source_rate(marked, len(signal), source_rate)

    def extract(
        self, signal: NDArray[np.float32], sample_rate: int | None = None
    ) -> NeuralExtractOutput:
        source_rate = sample_rate if sample_rate is not None else self.sample_rate
        waveform = self._to_model_audio(signal, source_rate)
        result = self.inference.decode(waveform, mode="sliding")

        if result.extracted is None:
            watermark_bits = (0,) * self.mode.payload_bits
            confidence = 0.0
        else:
            watermark_bits = tuple(
                int(value) for value in result.extracted.id_bits.tolist()
            )
            selected = result.selected_indices
            if selected:
                logits = result.scan.logits[selected]
                confidence = float(torch.sigmoid(logits.abs()).mean().item())
            else:
                confidence = 0.0

        return NeuralExtractOutput(
            watermark_bits=watermark_bits,
            confidence=confidence,
            watermark_present=result.watermark_present,
            metadata=result.metadata,
        )
