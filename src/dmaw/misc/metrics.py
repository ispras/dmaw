import math
from operator import add, gt, sub
from statistics import mean

import librosa
import numpy as np
from bitarray import bitarray
from pesq import pesq
from pystoi import stoi

from dmaw.algorithms.fsvc.results import FSVCExtractResult
from dmaw.algorithms.neural.results import NeuralExtractResult
from dmaw.results import EmbedResult


def P(a):
    return sum([x**2 for x in a])


def SNR(ref_audio: np.ndarray, deg_audio: np.ndarray) -> float:
    num = P(deg_audio)
    denum = P([x - y for x, y in zip(deg_audio, ref_audio)])
    return 10 * math.log(num / denum, 10)


def PESQ(ref_audio: np.ndarray, deg_audio: np.ndarray, rate: int = 44100) -> float:
    # https://pypi.org/project/pesq/
    ref_audio = ref_audio.copy()
    deg_audio = deg_audio.copy()
    if not (8000 <= rate <= 16000):
        target_rate = 16000
        ref_audio = librosa.resample(ref_audio, orig_sr=rate, target_sr=target_rate)
        deg_audio = librosa.resample(deg_audio, orig_sr=rate, target_sr=target_rate)
        rate = target_rate
    return pesq(rate, ref_audio, deg_audio)


def STOI(ref_audio: np.ndarray, deg_audio: np.ndarray, rate: int = 44100) -> float:
    # https://github.com/mpariente/pystoi
    ref_audio = ref_audio.copy()
    deg_audio = deg_audio.copy()
    if not (8000 <= rate <= 16000):
        target_rate = 16000
        ref_audio = librosa.resample(ref_audio, orig_sr=rate, target_sr=target_rate)
        deg_audio = librosa.resample(deg_audio, orig_sr=rate, target_sr=target_rate)
        rate = target_rate
    return stoi(ref_audio, deg_audio, rate, extended=False)


class EmbedMetrics:
    def __init__(self, result: EmbedResult):
        self.result = result

    @property
    def watermarked_audio(self) -> np.ndarray:
        if self.result.wm_audio is None:
            raise ValueError("Embedding result does not contain watermarked audio")
        return self.result.wm_audio

    def snr(self) -> float:
        return SNR(self.result.raw_audio, self.watermarked_audio)

    def pesq(self) -> float:
        return PESQ(self.result.raw_audio, self.watermarked_audio, self.result.rate)

    def stoi(self) -> float:
        return STOI(self.result.raw_audio, self.watermarked_audio, self.result.rate)


class ExtractMetrics:
    def __init__(
        self,
        result: FSVCExtractResult | NeuralExtractResult,
        reference: bitarray | None = None,
    ):
        self.result = result
        self.reference = reference.copy() if reference is not None else None

    def watermark(self) -> tuple[bitarray, float]:
        """Calculate most possible label"""
        if isinstance(self.result, NeuralExtractResult):
            confidence = self.result.watermark_confidence
            if confidence is None:
                confidence = (
                    float(self.result.watermark_present)
                    if self.result.watermark_present is not None
                    else 1.0
                )
            return self.result.watermark, confidence

        frames_count = len(self.result.frame_data)
        frame_size = len(self.result.frame_data[0])
        ones = [0] * frame_size
        zeros = [frames_count] * frame_size
        for fr_data in self.result.frame_data.values():
            ones = list(map(add, ones, fr_data.tolist()))
            zeros = list(map(sub, zeros, fr_data.tolist()))
        watermark = bitarray(map(gt, ones, zeros))
        confidence = mean(map(lambda a, b: max(a, b) / frames_count, ones, zeros))
        return watermark, confidence

    def ber(self, watermark: bitarray | None = None) -> float:
        """Return the bit error rate against the supplied reference watermark."""
        extracted, reference = self._comparison_bits(watermark)
        return (extracted ^ reference).count(1) / len(reference)

    def match(self) -> int:
        """Return 1 for an exact watermark match, otherwise 0."""
        return int(self.ber() == 0.0)

    def status_line(self, confidence: float) -> str:
        """Return the algorithm-specific detection status for CLI reporting."""
        if isinstance(self.result, NeuralExtractResult):
            return f"watermark_present: {self.result.watermark_present}"
        return f"confidence: {confidence * 100:.2f}%"

    def _comparison_bits(
        self, watermark: bitarray | None = None
    ) -> tuple[bitarray, bitarray]:
        if self.reference is None:
            raise ValueError("A reference watermark is required to calculate BER")
        if not self.reference:
            raise ValueError("The reference watermark must not be empty")

        if watermark is None:
            watermark, _ = self.watermark()
        if len(watermark) != len(self.reference):
            raise ValueError(
                f"Reference watermark has {len(self.reference)} bits, "
                f"but extracted watermark has {len(watermark)} bits"
            )
        return watermark, self.reference
