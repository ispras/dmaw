from itertools import product
from pathlib import Path

import librosa
import numpy as np
import pytest
from bitarray import bitarray

from dmaw.algorithms.fsvc.coder import FSVC, FSVC_ECC


@pytest.mark.parametrize(
    "segment_size,data_size,coder_mode",
    list(product([32, 64, 128], [256, 512], ["fsvc", "fsvc+ecc"])),
)
def test_fsvc_closed_loop(segment_size: int, data_size: int, coder_mode: str):
    audio_path = Path(__file__).resolve().parents[3] / "test" / "original.wav"
    audio, sr = librosa.load(audio_path, sr=None, mono=True)
    assert len(audio) > 0

    audio_offset = int(np.flatnonzero(audio).min())
    frame_sz = segment_size * data_size * 2
    audio_frame = audio[audio_offset : audio_offset + frame_sz]

    coder: FSVC
    if coder_mode == "fsvc":
        coder = FSVC(segment_size, 5, 8, sr=sr)
    elif coder_mode == "fsvc+ecc":
        coder = FSVC_ECC(segment_size, 5, 8, 11, sr=sr)
    else:
        assert False
    assert coder.g1_frequency < coder.g2_frequency

    for data_in in [
        bitarray("0" * data_size),
        bitarray("1" * data_size),
        bitarray("10" * (data_size // 2)),
        bitarray("01" * (data_size // 2)),
    ]:
        wm_audio_frame = coder.embed(audio_frame, data_in)
        data_out = coder.extract(wm_audio_frame)
        assert data_in == data_out
