"""Neural PyTorch embedding and extraction tasks."""

from collections import Counter

import numpy as np
from bitarray import bitarray

from dmaw.algorithms.base import BaseTask
from dmaw.algorithms.neural.backend import NeuralWatermarkCoder
from dmaw.algorithms.neural.results import NeuralEmbedResult, NeuralExtractResult
from dmaw.settings import Settings


class NeuralTask(BaseTask):
    """Shared setup for whole-waveform neural tasks."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        coder: NeuralWatermarkCoder | None = None,
    ):
        super().__init__(settings)
        profile = self.settings.profile
        if self.settings.profile_spec.neural is None:
            raise ValueError(f"Neural task cannot use profile {profile!r}")
        if coder is not None and coder.profile != profile:
            raise ValueError(
                f"Neural coder profile {coder.profile!r} does not match task profile "
                f"{profile!r}"
            )
        # Construction validates the runtime and loads the selected HF model.
        self.coder = coder if coder is not None else NeuralWatermarkCoder(self.settings)


class NeuralEmbedTask(NeuralTask):
    """Embed one watermark across a whole waveform with a PyTorch model."""

    def embed(
        self, input_audio: np.ndarray, data: bitarray, sr: int | None = 44100
    ) -> NeuralEmbedResult:
        sample_rate = sr if sr is not None else self.coder.sample_rate
        marked = self.coder.embed(input_audio, data, sample_rate=sample_rate)
        return NeuralEmbedResult(
            raw_audio=input_audio,
            rate=sample_rate,
            data=data,
            wm_audio=marked,
        )


class NeuralExtractTask(NeuralTask):
    """Extract one watermark from a whole waveform with a PyTorch model."""

    def extract(
        self, input_audio: np.ndarray, sr: int | None = 44100
    ) -> NeuralExtractResult:
        sample_rate = sr if sr is not None else self.coder.sample_rate
        extracted = self.coder.extract(input_audio, sample_rate=sample_rate)
        watermark = bitarray(extracted.watermark_bits)
        return NeuralExtractResult(
            wm_audio=input_audio,
            rate=sample_rate,
            watermark=watermark,
            data=Counter({hex(int(watermark.to01(), base=2)): 1}),
            watermark_confidence=extracted.confidence,
            watermark_present=extracted.watermark_present,
            metadata=dict(extracted.metadata),
        )


def build_neural_tasks(
    settings: Settings | None = None,
) -> tuple[NeuralEmbedTask, NeuralExtractTask]:
    """Build embed and extract tasks that share one loaded neural coder."""
    selected = settings or Settings()
    if selected.profile_spec.backend != "neural":
        raise ValueError("build_neural_tasks requires a neural profile")

    coder = NeuralWatermarkCoder(selected)
    return (
        NeuralEmbedTask(selected, coder=coder),
        NeuralExtractTask(selected, coder=coder),
    )
