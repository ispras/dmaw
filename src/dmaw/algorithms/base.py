"""Contracts shared by watermarking algorithms."""

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import numpy as np
from bitarray import bitarray

from dmaw.settings import Settings

EmbedOutput = TypeVar("EmbedOutput")
ExtractOutput = TypeVar("ExtractOutput")


class BaseTask:
    """Shared task settings; backend setup belongs to algorithm packages."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()


class Coder(ABC, Generic[EmbedOutput, ExtractOutput]):
    """Common embed/extract interface implemented by each algorithm backend."""

    sr: int

    @abstractmethod
    def embed(self, signal: np.ndarray, data: bitarray) -> EmbedOutput: ...

    @abstractmethod
    def extract(self, signal: np.ndarray) -> ExtractOutput: ...
