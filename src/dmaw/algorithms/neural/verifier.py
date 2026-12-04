"""Mode-dependent watermark presence checks, independent of extraction."""

from typing import Any, Mapping

from dmaw.algorithms.neural.payload import MessageLayout


LOCALIZER_THRESHOLDS = {
    "loc64": 0.910330057144165,
    "loc256": 0.37410488724708557,
}


class WatermarkVerifier:
    """Check presence using statistics collected during extraction."""

    def __init__(self, layout: MessageLayout) -> None:
        self.layout = layout

    def verify(
        self,
        metadata: Mapping[str, Any],
        *,
        message_extracted: bool,
    ) -> bool | None:
        """Return True/False for supported checks, None otherwise."""
        if self.layout.sync_bits > 0:
            return message_extracted and self._verify_sync(metadata)

        threshold = LOCALIZER_THRESHOLDS.get(self.layout.mode)

        if threshold is None:
            return None

        return self._verify_localizer(metadata, threshold)

    @staticmethod
    def _verify_sync(metadata: Mapping[str, Any]) -> bool:
        """Require at least one exact sync match across the entire scan."""
        return int(metadata["sync_exact_window_count"]) > 0

    @staticmethod
    def _verify_localizer(
        metadata: Mapping[str, Any],
        threshold: float,
    ) -> bool | None:
        """Check the maximum localizer score across the entire scan."""
        if int(metadata["sync_scanned_windows"]) == 0:
            return False

        score = metadata.get("localizer_best_score")

        if score is None:
            return None

        return float(score) >= threshold
