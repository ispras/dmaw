"""Neural task result data."""

from collections import Counter
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from bitarray import bitarray

from dmaw.results import EmbedResult, ExtractResult

MetadataValue = str | int | float | bool | None


@dataclass(frozen=True)
class NeuralExtractOutput:
    """Immutable output returned by the neural decoder backend."""

    watermark_bits: tuple[int, ...]
    confidence: float
    watermark_present: bool | None
    metadata: Mapping[str, MetadataValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "watermark_bits", tuple(self.watermark_bits))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass
class NeuralEmbedResult(EmbedResult):
    """Embedding result for a whole-waveform PyTorch model."""


@dataclass
class NeuralExtractResult(ExtractResult):
    """Extraction result for a whole-waveform PyTorch model."""

    watermark: bitarray
    """Watermark selected by the neural decoder."""

    data: Counter[str] = field(default_factory=Counter)
    """The selected watermark value, with a single occurrence."""

    watermark_confidence: float | None = None
    """Decoder confidence, when supplied by the model."""

    watermark_present: bool | None = None
    """Backend watermark-presence decision, when available."""

    metadata: dict = field(default_factory=dict)
    """Diagnostics produced by the source decoder."""
