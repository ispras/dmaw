"""FSVC embedding and extraction tasks."""

import numpy as np
from bitarray import bitarray

from dmaw.algorithms.base import BaseTask, Coder
from dmaw.algorithms.fsvc.coder import FSVC, FSVC_ECC
from dmaw.algorithms.fsvc.framer import SimpleFramer
from dmaw.algorithms.fsvc.results import FSVCEmbedResult, FSVCExtractResult
from dmaw.algorithms.fsvc.settings import FsvcSettings
from dmaw.settings import Settings


def _make_coder(settings: FsvcSettings) -> Coder[np.ndarray, bitarray]:
    if settings.mode == "fsvc":
        return FSVC(
            segment_size=settings.segment_size,
            g1_inx=settings.g1_inx,
            g2_inx=settings.g2_inx,
            alpha=settings.alpha,
        )
    if settings.mode == "fsvc+ecc":
        return FSVC_ECC(
            segment_size=settings.segment_size,
            g1_inx=settings.g1_inx,
            g2_inx=settings.g2_inx,
            g3_inx=settings.g3_inx,
            alpha=settings.alpha,
        )
    raise ValueError(f"FSVC task cannot use mode {settings.mode!r}")


class FSVCTask(BaseTask):
    """Shared FSVC coder and frame setup."""

    def __init__(self, settings: Settings | None = None):
        super().__init__(settings)
        fsvc_settings = self.settings.fsvc
        if fsvc_settings is None:
            raise ValueError("FSVC task requires FSVC settings")
        self.coder = _make_coder(fsvc_settings)
        self.framer = SimpleFramer(fsvc_settings.frame_length)


class FSVCEmbedTask(FSVCTask):
    """Embed a watermark independently into each FSVC frame."""

    def embed(
        self, input_audio: np.ndarray, data: bitarray, sr: int | None = 44100
    ) -> FSVCEmbedResult:
        sample_rate = sr if sr is not None else self.coder.sr
        self.coder.sr = sample_rate

        result = FSVCEmbedResult(raw_audio=input_audio, rate=sample_rate, data=data)
        frames, pad = self.framer.split(input_audio)
        for frame_num, frame_var in enumerate(frames):
            frame = frame_var[0].data
            result.raw_frames[frame_num] = frame
            result.frame_partitioning[frame_num] = (
                frame_var[0].first,
                frame_var[0].last,
            )
            result.wm_frames[frame_num] = self.coder.embed(frame, data)

        result.wm_audio = np.concatenate(list(result.wm_frames.values()) + [pad])
        return result


class FSVCExtractTask(FSVCTask):
    """Extract and aggregate watermark values from FSVC frames."""

    def extract(
        self, input_audio: np.ndarray, sr: int | None = 44100
    ) -> FSVCExtractResult:
        sample_rate = sr if sr is not None else self.coder.sr
        self.coder.sr = sample_rate

        result = FSVCExtractResult(wm_audio=input_audio, rate=sample_rate)
        frames, _ = self.framer.split(input_audio)
        for frame_num, frame_var in enumerate(frames):
            frame = frame_var[0].data
            result.wm_frames[frame_num] = frame
            result.frame_partitioning[frame_num] = (
                frame_var[0].first,
                frame_var[0].last,
            )
            watermark = self.coder.extract(frame)
            result.frame_data[frame_num] = watermark
            result.data[hex(int(watermark.to01(), base=2))] += 1
        return result
