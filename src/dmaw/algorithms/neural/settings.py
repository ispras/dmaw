"""Configuration and profile parameters for neural watermarking."""

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class NeuralMode:
    """Fixed model and decoder parameters for a neural watermark profile."""

    payload_bits: int
    sync_bits: int = 0
    sync_word: int = 0
    n_frames: int = 128
    hop_length: int = 176
    localizer_threshold: float | None = None

    @property
    def total_bits(self) -> int:
        return self.payload_bits + self.sync_bits

    @property
    def chunk_length(self) -> int:
        # Centered STFT with odd n_fft yields this number of waveform samples.
        return (self.n_frames - 1) * self.hop_length + 1


class NeuralSettings(BaseModel):
    """Runtime configuration used exclusively by neural inference."""

    model_version: str | None = Field(
        default=None,
        description="Hugging Face model version; defaults to the manifest's latest",
    )
    cache_dir: Path | None = Field(
        default=None, description="Optional Hugging Face Hub cache directory"
    )
    checkpoint_dir: Path | None = Field(
        default=None,
        description="Deprecated alias for the Hugging Face Hub cache directory",
    )
    device: str | None = Field(
        default=None, description="PyTorch device: auto, cuda:0 or cpu"
    )
    batch_size: int = Field(default=8, ge=1, description="Inference window batch size")


NEURAL_PROFILES: dict[str, NeuralMode] = {
    "sync72": NeuralMode(payload_bits=64, sync_bits=8, sync_word=0x8D),
    "loc64": NeuralMode(payload_bits=64, localizer_threshold=0.910330057144165),
    "loc256": NeuralMode(
        payload_bits=256,
        n_frames=256,
        hop_length=352,
        localizer_threshold=0.37410488724708557,
    ),
    "sync256": NeuralMode(
        payload_bits=240,
        sync_bits=16,
        sync_word=0xDDAA,
        n_frames=256,
        hop_length=352,
    ),
}
