"""Result fields shared across algorithm-specific task outputs."""

from dataclasses import dataclass

import numpy as np
from bitarray import bitarray


@dataclass
class EmbedResult:
    rate: int
    """Audio sampling rate."""

    raw_audio: np.ndarray
    """Input audio samples."""

    data: bitarray
    """Binary watermark data."""

    wm_audio: np.ndarray | None = None
    """Audio with embedded data."""


@dataclass
class ExtractResult:
    rate: int
    """Audio sampling rate."""

    wm_audio: np.ndarray
    """Input audio samples."""
