from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class FrameVariant:
    first: int
    """Index of first sample in frame varian in audio file"""
    last: int
    """Index of the next sample after last in frame varian in audio file"""
    confidence: float
    data: np.ndarray


class Framer(ABC):
    @abstractmethod
    def split(
        self, audio: np.ndarray
    ) -> tuple[list[list[FrameVariant]], np.ndarray]: ...

    @abstractmethod
    def join(self, frames: list[list[FrameVariant]]) -> np.ndarray: ...


class SimpleFramer(Framer):
    def __init__(self, size: int):
        self.frame_size = size

    def split(self, audio: np.ndarray) -> tuple[list[list[FrameVariant]], np.ndarray]:
        curr_pos = 0
        frames: list[list[FrameVariant]] = []
        while curr_pos + self.frame_size < len(audio):
            variant = FrameVariant(
                first=curr_pos,
                last=curr_pos + self.frame_size,
                confidence=1.0,
                data=audio[curr_pos : curr_pos + self.frame_size],
            )
            frames.append([variant])
            curr_pos += self.frame_size
        return frames, audio[curr_pos:]

    def join(self, frames):
        return np.concatenate(frames)
