import torch

from dmaw.algorithms.neural.network_config import STFTConfig


DEFAULT_STFT_CONFIG = STFTConfig()

N_FFT = DEFAULT_STFT_CONFIG.n_fft
WIN_LENGTH = DEFAULT_STFT_CONFIG.win_length
HOP_LENGTH = DEFAULT_STFT_CONFIG.hop_length
N_FREQ = DEFAULT_STFT_CONFIG.n_freq
N_FRAMES = DEFAULT_STFT_CONFIG.n_frames
CHUNK_LEN = DEFAULT_STFT_CONFIG.chunk_len
EPS = DEFAULT_STFT_CONFIG.eps

_WINDOW_CACHE: dict[tuple[int, str, int | None, torch.dtype], torch.Tensor] = {}


def _cfg(cfg: STFTConfig | None) -> STFTConfig:
    return cfg if cfg is not None else DEFAULT_STFT_CONFIG


def cached_hann_window(
    win_length: int,
    device,
    dtype,
) -> torch.Tensor:
    device = torch.device(device)
    key = (
        int(win_length),
        device.type,
        device.index,
        dtype,
    )

    window = _WINDOW_CACHE.get(key)
    if window is None:
        window = torch.hann_window(
            int(win_length),
            periodic=True,
            device=device,
            dtype=dtype,
        )
        _WINDOW_CACHE[key] = window

    return window


def make_window(
    device,
    dtype,
    cfg: STFTConfig | None = None,
) -> torch.Tensor:
    cfg = _cfg(cfg)
    return cached_hann_window(
        win_length=cfg.win_length,
        device=device,
        dtype=dtype,
    )


def waveform_to_stft_ri(
    waveform: torch.Tensor,
    cfg: STFTConfig | None = None,
) -> torch.Tensor:
    """
    waveform:
      T or B x T

    returns:
      B x 2 x F x Frames

    Variant:
      torch.stft(..., center=True, return_complex=True)
    """
    cfg = _cfg(cfg)

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    if waveform.ndim != 2:
        raise ValueError(
            f"Expected waveform shape T or BxT, got {tuple(waveform.shape)}"
        )

    waveform = waveform.float()

    window = make_window(
        device=waveform.device,
        dtype=waveform.dtype,
        cfg=cfg,
    )

    spec = torch.stft(
        waveform,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window=window,
        center=getattr(cfg, "center", True),
        pad_mode=getattr(cfg, "pad_mode", "reflect"),
        normalized=getattr(cfg, "normalized", False),
        onesided=getattr(cfg, "onesided", True),
        return_complex=True,
    )

    return torch.stack(
        [spec.real, spec.imag],
        dim=1,
    )


def stft_ri_to_waveform(
    stft_ri: torch.Tensor,
    length: int | None = None,
    cfg: STFTConfig | None = None,
) -> torch.Tensor:
    """
    stft_ri:
      B x 2 x F x Frames

    returns:
      B x T

    Variant:
      torch.istft(..., center=True, length=...)
    """
    cfg = _cfg(cfg)

    if stft_ri.ndim != 4:
        raise ValueError(
            f"Expected stft_ri shape Bx2xFxFrames, got {tuple(stft_ri.shape)}"
        )

    if stft_ri.shape[1] != 2:
        raise ValueError(
            f"Expected real/imag dim=2, got {tuple(stft_ri.shape)}"
        )

    if length is None:
        length = cfg.chunk_len

    spec = torch.complex(
        stft_ri[:, 0],
        stft_ri[:, 1],
    )

    window = make_window(
        device=stft_ri.device,
        dtype=stft_ri.dtype,
        cfg=cfg,
    )

    waveform = torch.istft(
        spec,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        win_length=cfg.win_length,
        window=window,
        center=getattr(cfg, "center", True),
        normalized=getattr(cfg, "normalized", False),
        onesided=getattr(cfg, "onesided", True),
        length=length,
        return_complex=False,
    )

    return waveform
