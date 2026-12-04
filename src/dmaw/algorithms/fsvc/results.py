"""FSVC-specific task result data."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from bitarray import bitarray

from dmaw.results import EmbedResult, ExtractResult


@dataclass
class FSVCEmbedResult(EmbedResult):
    """Embedding result with per-frame FSVC details."""

    raw_frames: dict[int, np.ndarray] = field(default_factory=dict)
    """Audio frames before watermark embedding."""

    wm_frames: dict[int, np.ndarray] = field(default_factory=dict)
    """Audio frames with embedded data."""

    frame_partitioning: dict[int, tuple[int, int]] = field(default_factory=dict)
    """Frame offsets as ``[frame_begin, frame_end)``."""


@dataclass
class FSVCExtractResult(ExtractResult):
    """Extraction result with per-frame FSVC details."""

    data: Counter[str] = field(default_factory=Counter)
    """Extracted watermark values and their occurrence counts."""

    frame_data: dict[int, bitarray] = field(default_factory=dict)
    """Watermark extracted from each audio frame."""

    wm_frames: dict[int, np.ndarray] = field(default_factory=dict)
    """Audio frames used during extraction."""

    frame_partitioning: dict[int, tuple[int, int]] = field(default_factory=dict)
    """Frame offsets as ``[frame_begin, frame_end)``."""
