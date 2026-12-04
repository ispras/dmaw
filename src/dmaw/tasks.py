"""Common task selection and compatibility facades."""

import numpy as np
from bitarray import bitarray

from dmaw.algorithms.base import Coder
from dmaw.algorithms.fsvc.results import FSVCEmbedResult, FSVCExtractResult
from dmaw.algorithms.fsvc.tasks import FSVCEmbedTask, FSVCExtractTask
from dmaw.algorithms.neural.results import NeuralEmbedResult, NeuralExtractResult
from dmaw.algorithms.neural.tasks import (
    NeuralEmbedTask,
    NeuralExtractTask,
)
from dmaw.algorithms.neural.tasks import (
    build_neural_tasks as build_neural_tasks,
)
from dmaw.results import EmbedResult, ExtractResult
from dmaw.settings import Settings


def build_embed_task(
    settings: Settings | None = None,
) -> FSVCEmbedTask | NeuralEmbedTask:
    selected = settings or Settings()
    if selected.profile_spec.backend == "neural":
        return NeuralEmbedTask(selected)
    return FSVCEmbedTask(selected)


def build_extract_task(
    settings: Settings | None = None,
) -> FSVCExtractTask | NeuralExtractTask:
    selected = settings or Settings()
    if selected.profile_spec.backend == "neural":
        return NeuralExtractTask(selected)
    return FSVCExtractTask(selected)


class EmbedTask:
    """Compatibility facade; new code should use ``build_embed_task``."""

    def __init__(self, settings: Settings | None = None):
        self._task = build_embed_task(settings)

    @property
    def coder(self) -> Coder:
        return self._task.coder

    def embed(
        self, input_audio: np.ndarray, data: bitarray, sr: int | None = 44100
    ) -> FSVCEmbedResult | NeuralEmbedResult:
        return self._task.embed(input_audio, data, sr)


class ExtractTask:
    """Compatibility facade; new code should use ``build_extract_task``."""

    def __init__(self, settings: Settings | None = None):
        self._task = build_extract_task(settings)

    @property
    def coder(self) -> Coder:
        return self._task.coder

    def extract(
        self, input_audio: np.ndarray, sr: int | None = 44100
    ) -> FSVCExtractResult | NeuralExtractResult:
        return self._task.extract(input_audio, sr)
