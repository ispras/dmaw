"""Small reusable helpers for mono audio, chunking and quality metrics."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF


def resolve_device(value: str | torch.device | None = None) -> torch.device:
    if value is not None:
        return torch.device(value)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def get_chunk_len(stft_config) -> int:
    if hasattr(stft_config, "chunk_len"):
        return int(stft_config.chunk_len)
    return int(
        (int(stft_config.n_frames) - 1) * int(stft_config.hop_length)
        + int(stft_config.win_length)
    )


def to_mono(waveform: torch.Tensor) -> torch.Tensor:
    """Convert ``T`` or ``C x T`` audio to contiguous float32 mono ``T``."""
    waveform = torch.as_tensor(waveform, dtype=torch.float32)
    if waveform.ndim == 1:
        return waveform.contiguous()
    if waveform.ndim == 2:
        return waveform.mean(dim=0).contiguous()
    raise ValueError(f"Expected T or C x T waveform, got {tuple(waveform.shape)}")


def resample_mono(
    waveform: torch.Tensor,
    source_sample_rate: int,
    target_sample_rate: int,
) -> torch.Tensor:
    waveform = to_mono(waveform)
    if int(source_sample_rate) == int(target_sample_rate):
        return waveform
    return (
        AF.resample(
            waveform.unsqueeze(0),
            int(source_sample_rate),
            int(target_sample_rate),
        )
        .squeeze(0)
        .contiguous()
    )


def load_audio_mono(
    path: str | Path,
    sample_rate: int,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    waveform, source_sample_rate = torchaudio.load(str(path))
    waveform = resample_mono(waveform, source_sample_rate, sample_rate)
    return waveform.to(device) if device is not None else waveform


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(
        str(path),
        waveform.detach().cpu().float().reshape(1, -1).clamp(-1.0, 1.0),
        int(sample_rate),
    )


def split_padded_chunks(
    waveform: torch.Tensor,
    chunk_len: int,
    min_last_ratio: float = 0.0,
) -> tuple[torch.Tensor, int]:
    """Split into chunks and keep a tail only when it reaches the threshold.

    The returned length is the number of original samples represented by the
    retained chunks. It can be smaller than the input when a short tail is
    deliberately discarded.
    """
    waveform = waveform.reshape(-1)
    chunk_len = int(chunk_len)
    if chunk_len < 1:
        raise ValueError("chunk_len must be positive")
    if not 0.0 <= float(min_last_ratio) <= 1.0:
        raise ValueError("min_last_ratio must be in [0, 1]")
    input_len = int(waveform.numel())
    if input_len == 0:
        return waveform.new_empty((0, chunk_len)), 0
    full_chunks, tail_len = divmod(input_len, chunk_len)
    keep_tail = tail_len > 0 and tail_len >= math.ceil(min_last_ratio * chunk_len)
    chunk_count = full_chunks + int(keep_tail)
    if chunk_count == 0:
        return waveform.new_empty((0, chunk_len)), 0
    represented_len = min(input_len, chunk_count * chunk_len)
    retained = waveform[:represented_len]
    padded_len = chunk_count * chunk_len
    if retained.numel() < padded_len:
        retained = F.pad(retained, (0, padded_len - retained.numel()))
    return retained.reshape(chunk_count, chunk_len), represented_len


def align_length(
    reference: torch.Tensor,
    degraded: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    reference = reference.reshape(-1)
    degraded = degraded.reshape(-1)
    length = min(reference.numel(), degraded.numel())
    return reference[:length], degraded[:length]
