"""Extraction metric tests."""

import numpy as np
import pytest
from bitarray import bitarray

from dmaw.algorithms.neural.results import NeuralExtractResult
from dmaw.misc.metrics import ExtractMetrics


def _neural_result(watermark: str) -> NeuralExtractResult:
    return NeuralExtractResult(
        rate=22050,
        wm_audio=np.zeros(1, dtype=np.float32),
        watermark=bitarray(watermark),
    )


def test_extraction_metrics_report_zero_ber_and_match() -> None:
    metrics = ExtractMetrics(_neural_result("101100"), bitarray("101100"))

    assert metrics.ber() == 0.0
    assert metrics.match() == 1


def test_extraction_metrics_report_nonzero_ber_and_no_match() -> None:
    metrics = ExtractMetrics(_neural_result("101100"), bitarray("100100"))

    assert metrics.ber() == pytest.approx(1 / 6)
    assert metrics.match() == 0


def test_extraction_ber_requires_a_reference() -> None:
    metrics = ExtractMetrics(_neural_result("101100"))

    with pytest.raises(ValueError, match="reference watermark is required"):
        metrics.ber()


def test_extraction_ber_rejects_a_reference_with_different_length() -> None:
    metrics = ExtractMetrics(_neural_result("101100"), bitarray("101"))

    with pytest.raises(ValueError, match="but extracted watermark has 6 bits"):
        metrics.ber()
