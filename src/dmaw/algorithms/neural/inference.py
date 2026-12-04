"""Model loading, embedding, static and sliding extraction."""


import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
from safetensors.torch import load_file

from dmaw.algorithms.neural.audio_utils import get_chunk_len, split_padded_chunks
from dmaw.algorithms.neural.config import (
    cfg_get,
    load_config,
    make_message_config,
    make_stft_config,
)
from dmaw.algorithms.neural.localizer import SyncLocalizer
from dmaw.algorithms.neural.models import WatermarkModel
from dmaw.algorithms.neural.network_config import MessageConfig, STFTConfig
from dmaw.algorithms.neural.payload import (
    MessageLayout,
    MessageMode,
    get_message_layout,
    sync_bits_tensor,
)
from dmaw.algorithms.neural.stft import stft_ri_to_waveform, waveform_to_stft_ri
from dmaw.algorithms.neural.verifier import WatermarkVerifier


def _load_checkpoint(checkpoint_path: str | Path) -> dict[str, Any]:
    """Read PyTorch or SafeTensors weights on CPU."""
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.suffix == ".safetensors":
        tensors = load_file(str(checkpoint_path), device="cpu")
        model_state = {
            key.removeprefix("model."): value
            for key, value in tensors.items()
            if key.startswith("model.")
        }
        localizer_state = {
            key.removeprefix("localizer."): value
            for key, value in tensors.items()
            if key.startswith("localizer.")
        }
        if model_state or localizer_state:
            checkpoint: dict[str, Any] = {"model": model_state}
            if localizer_state:
                checkpoint["localizer"] = localizer_state
            return checkpoint
        return tensors

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a checkpoint dictionary or model state dict")
    return checkpoint


def _build_model(
    cfg: dict[str, Any],
    stft_config: STFTConfig,
    message_config: MessageConfig,
    device: torch.device,
) -> WatermarkModel:
    """Build the network architecture described by the model configuration."""
    if cfg_get(cfg, "model.message_encoder", True) is False:
        raise ValueError("Only model.message_encoder=true is supported")
    detector_head = str(cfg_get(cfg, "model.detector_head", "flatten")).lower().strip()
    if detector_head != "flatten":
        raise ValueError("Only model.detector_head='flatten' is supported")
    return WatermarkModel(
        stft_config=stft_config,
        message_config=message_config,
        embedder_message_channels=int(cfg_get(cfg, "model.message_channels", 64)),
        embedder_message_hidden_dim=int(cfg_get(cfg, "model.message_hidden_dim", 512)),
        detector_hidden_dim=int(cfg_get(cfg, "model.detector_hidden_dim", 512)),
    ).to(device)


def _load_state_dict(model: WatermarkModel, checkpoint: dict[str, Any]) -> None:
    state_dict = checkpoint.get("model", checkpoint)
    # Ignore unrelated training attack tensors, but require all inference weights.
    state_dict = {key: value for key, value in state_dict.items()
                  if not key.startswith("attacks.")}
    model.load_state_dict(state_dict, strict=True)


def aggregate_logits(logits: torch.Tensor) -> torch.Tensor:
    """Majority decision based on the mean per-bit probability."""
    if logits.numel() == 0:
        raise ValueError("Cannot aggregate an empty logits tensor")
    return (torch.sigmoid(logits).mean(dim=0, keepdim=True) >= 0.5).float()


@dataclass(frozen=True)
class WatermarkInferenceConfig:
    """Complete configuration for loading a model and running inference.

    Attributes:
        checkpoint_path: Main model checkpoint. For Loc formats it may also
            contain the localizer weights.
        config_path: YAML or JSON file describing the model architecture.
        message_mode: Message format, defining the bit layout and strategy.
        device: PyTorch device for inference.
        sample_rate: Optional sample-rate override; otherwise read from config.
        step_seconds: Sliding window step in seconds.
        min_embed_tail_ratio: Minimum tail fraction required for embedding.
        min_audio_ratio: Minimum real-audio fraction of an extraction window.
        boundary_pad_ratio: Boundary padding relative to the window length.
        min_separation_ratio: Minimum distance between selected window starts,
            relative to the window length.
        batch_size: Maximum number of windows per network batch.
        localizer_checkpoint: Optional separate localizer checkpoint. Loc
            formats use checkpoint_path if this is omitted; Sync formats
            do not load a localizer.
    """

    checkpoint_path: str | Path
    config_path: str | Path
    message_mode: MessageMode

    device: str | torch.device = "cuda"
    sample_rate: int | None = None
    step_seconds: float = 0.025
    min_embed_tail_ratio: float = 0.8
    min_audio_ratio: float = 0.8
    boundary_pad_ratio: float = 0.2
    min_separation_ratio: float = 0.8
    batch_size: int = 128
    localizer_checkpoint: str | Path | None = None

    def __post_init__(self) -> None:
        get_message_layout(self.message_mode)
        if self.sample_rate is not None and self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not 0.0 <= self.min_embed_tail_ratio <= 1.0:
            raise ValueError("min_embed_tail_ratio must be in [0, 1]")
        if self.step_seconds <= 0.0:
            raise ValueError("step_seconds must be positive")
        if not 0.0 < self.min_audio_ratio <= 1.0:
            raise ValueError("min_audio_ratio must be in (0, 1]")
        if self.boundary_pad_ratio < 0.0:
            raise ValueError("boundary_pad_ratio must be non-negative")
        if self.min_separation_ratio < 0.0:
            raise ValueError("min_separation_ratio must be non-negative")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

    @property
    def message_layout(self) -> MessageLayout:
        return get_message_layout(self.message_mode)

    @property
    def selection_mode(self) -> Literal["sync", "localizer_weighted"]:
        return "sync" if self.message_layout.sync_bits > 0 else "localizer_weighted"

    @property
    def aggregation_mode(self) -> Literal["prob_mean", "weighted_logit_mean"]:
        return "prob_mean" if self.selection_mode == "sync" else "weighted_logit_mean"

    @property
    def localizer_path(self) -> str | Path | None:
        """Resolve the checkpoint containing localizer weights, if needed."""
        if self.selection_mode == "sync":
            return None
        if self.localizer_checkpoint is not None:
            return self.localizer_checkpoint
        return self.checkpoint_path


@dataclass
class WindowScan:
    """Detector results for all tested temporal windows, including rejected ones.

    Attributes:
        logits: Tensor of detector logits with shape (num_windows, total_bits).
            Empty when no windows can be scanned.
        starts_samples: Start sample of each window; may contain negative starts
            when boundary padding is used. Empty when no windows were scanned.
        sync_errors: Sync-bit mismatch counts per window for sync layouts; -1
            for layouts without synchronization bits. Empty when no windows exist.
        sync_confidence: Mean absolute detector logit for every window and bit,
            retained under its historical name. Empty when there are no windows.
        audio_num_samples: Number of samples in the input waveform.
        sample_rate: Input sampling rate in samples per second.
        chunk_len: Window size in samples.
        localizer_scores: Quality score for every window when a neural localizer
            was run; None for scans without a localizer.
    """

    logits: torch.Tensor
    starts_samples: list[int]
    sync_errors: torch.Tensor
    sync_confidence: torch.Tensor  # Mean absolute logit across all bits (legacy name).
    audio_num_samples: int
    sample_rate: int
    chunk_len: int
    localizer_scores: torch.Tensor | None = None

    @property
    def num_windows(self) -> int:
        return len(self.starts_samples)

    @property
    def starts_seconds(self) -> list[float]:
        return [start / self.sample_rate for start in self.starts_samples]

    def candidate_indices(self) -> torch.Tensor:
        return torch.nonzero(
            self.sync_errors == 0,
            as_tuple=False,
        ).flatten()


@dataclass
class ExtractedMessage:
    """Extracted message and its payload and optional synchronization fields."""

    full_message: torch.Tensor
    id_bits: torch.Tensor
    sync_bits: torch.Tensor | None = None

    @classmethod
    def from_bits(cls, bits: torch.Tensor, layout: MessageLayout) -> "ExtractedMessage":
        full = bits.detach().reshape(-1).clone()
        if full.numel() != layout.total_bits:
            raise ValueError(
                f"Expected {layout.total_bits} message bits, got {full.numel()}"
            )
        return cls(
            full, full[:layout.id_bits],
            full[layout.sync_slice] if layout.sync_bits else None,
        )


@dataclass
class DetectionResult:
    """Extracted message, complete scan, selected windows and presence result.

    `watermark_present` uses exact synchronization matches in Sync layouts.
    For Loc layouts it uses the calibrated maximum localizer score.
    Static Loc extraction has no presence score.
    """

    extracted: ExtractedMessage | None
    scan: WindowScan
    selected_indices: list[int] = field(default_factory=list)
    selected_starts_samples: list[int] = field(default_factory=list)
    selected_sync_errors: list[int] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    watermark_present: bool | None = None


def sliding_window_starts(
    total_samples: int,
    chunk_len: int,
    step_samples: int,
    min_audio_ratio: float,
    boundary_pad_ratio: float,
) -> list[int]:
    """Original padded-step grid plus exactly aligned *hypothetical* chunks.

    The normal grid is deliberately unchanged; extra starts at j*chunk_len
    preserve the aligned case even when the step does not divide chunk_len.
    """
    min_valid = math.ceil(float(min_audio_ratio) * chunk_len)
    if total_samples < min_valid:
        return []
    boundary_pad = int(round(float(boundary_pad_ratio) * chunk_len))
    max_padded_start = total_samples + 2 * boundary_pad - chunk_len
    if max_padded_start < 0:
        return []
    step_samples = max(1, int(step_samples))
    starts = set(range(0, max_padded_start + 1, step_samples))
    starts.update((0, boundary_pad, boundary_pad + total_samples - chunk_len, max_padded_start))
    # Hypothetical unmodified embedding boundaries, NOT known watermark positions.
    # After a desynchronizing attack the original sliding grid is still present.
    count = estimate_chunk_count(total_samples, chunk_len, min_audio_ratio)
    starts.update(boundary_pad + index * chunk_len for index in range(count))
    return [
        start - boundary_pad
        for start in sorted(starts)
        if 0 <= start <= max_padded_start
        and (min(start - boundary_pad + chunk_len, total_samples)
             - max(start - boundary_pad, 0)) >= min_valid
    ]


def make_sliding_windows(
    waveform: torch.Tensor,
    chunk_len: int,
    step_samples: int,
    min_audio_ratio: float,
    boundary_pad_ratio: float,
) -> tuple[torch.Tensor, list[int]]:
    """Materialize all windows for diagnostics; inference scans in small batches."""
    waveform = waveform.reshape(-1)
    starts = sliding_window_starts(
        waveform.numel(), chunk_len, step_samples, min_audio_ratio, boundary_pad_ratio
    )
    if not starts:
        return waveform.new_empty((0, chunk_len)), []
    boundary_pad = int(round(boundary_pad_ratio * chunk_len))
    padded = torch.nn.functional.pad(waveform, (boundary_pad, boundary_pad))
    windows = torch.stack([padded[start + boundary_pad:start + boundary_pad + chunk_len]
                           for start in starts], dim=0)
    return windows, starts


def estimate_chunk_count(
    num_samples: int,
    chunk_len: int,
    min_audio_ratio: float,
) -> int:
    if num_samples <= 0:
        return 0
    full_chunks, tail_len = divmod(int(num_samples), int(chunk_len))
    keep_tail = tail_len >= math.ceil(float(min_audio_ratio) * chunk_len)
    return full_chunks + int(keep_tail)


def select_temporally_diverse_candidates(
    candidate_indices: torch.Tensor,
    scores: torch.Tensor,
    starts_samples: list[int],
    estimated_chunks: int,
    chunk_len: int,
    config: WatermarkInferenceConfig,
) -> torch.Tensor:
    """Select strong candidates without filling all slots near one peak."""
    if candidate_indices.numel() == 0:
        return candidate_indices
    target_count = min(int(candidate_indices.numel()), max(1, int(estimated_chunks)))

    order = torch.argsort(scores[candidate_indices], descending=True).tolist()
    ranked = [int(candidate_indices[position].item()) for position in order]
    selected: list[int] = []
    min_separation = max(1, int(round(float(config.min_separation_ratio) * chunk_len)))
    for index in ranked:
        separated = all(
            abs(starts_samples[index] - starts_samples[other]) >= min_separation
            for other in selected
        )
        if separated:
            selected.append(index)
            if len(selected) >= target_count:
                break
    return torch.tensor(selected, dtype=torch.long, device=candidate_indices.device)


def select_weighted_peaks(scan: WindowScan, min_separation_ratio: float) -> tuple[torch.Tensor, int]:
    """Rank score peaks by score * confidence, then greedily separate in time."""

    if scan.num_windows == 0:
        return torch.empty(0, dtype=torch.long, device=scan.logits.device), 0
    if scan.localizer_scores is None:
        raise ValueError("Joint selection requires localizer scores")
    scores = scan.localizer_scores.detach().to(device="cpu", dtype=torch.float64)
    confidence = scan.sync_confidence.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(scores).all() and torch.isfinite(confidence).all()):
        raise ValueError("Non-finite localizer scores or detector confidence")
    if bool((scores < 0).any() or (confidence < 0).any()):
        raise ValueError("Localizer scores and confidence must be non-negative")
    values = scores.tolist()
    ranks = (scores * confidence).tolist()
    peaks = []
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[j] == values[i]:
            j += 1
        if (i == 0 or values[i] > values[i - 1]) and (
            j == len(values) or values[i] > values[j]
        ):
            peaks.append((i + j - 1) // 2)
        i = j

    ranked = sorted(peaks, key=lambda idx: (-ranks[idx], idx))
    separation = max(1, round(min_separation_ratio * scan.chunk_len))
    selected = []
    for idx in ranked:
        start = scan.starts_samples[idx]
        if all(abs(start - scan.starts_samples[k]) >= separation for k in selected):
            selected.append(idx)
    return torch.tensor(selected, dtype=torch.long, device=scan.logits.device), len(peaks)


def localizer_aggregation_weights(scan: WindowScan, selected: torch.Tensor) -> torch.Tensor:
    """Return unnormalized score * confidence**2 weights for selected windows."""
    if scan.localizer_scores is None:
        raise ValueError("Weighted aggregation requires localizer scores")
    scores = scan.localizer_scores[selected].to(torch.float64)
    confidence = scan.sync_confidence[selected].to(torch.float64)
    weights = scores * confidence.square()
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("Invalid localizer aggregation weights")
    return weights


def aggregate_weighted_logits(logits: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Average logits with non-negative weights.

    With zero total weight, return the first (highest-ranked) window's bits.
    Positive-weight normalization is shared across bits.
    """
    if logits.ndim != 2 or logits.numel() == 0 or weights.shape != (logits.shape[0],):
        raise ValueError("Expected non-empty (windows, bits) logits and one weight per window")
    if not bool(torch.isfinite(logits).all() and torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("Non-finite logits or invalid weights")
    weights = weights.to(device=logits.device, dtype=torch.float64)
    maximum = weights.max()
    if maximum.item() == 0:
        return (logits[:1] >= 0).float()
    # Scale before summation to avoid overflow in the sum of weights.
    normalized = weights / maximum
    normalized = normalized / normalized.sum()
    values = logits.to(torch.float64)
    averaged = (values * normalized[:, None]).sum(dim=0, keepdim=True)
    return (averaged >= 0).float()


class WatermarkInference:
    """Load a watermark model and run embedding or extraction."""

    def __init__(self, config: WatermarkInferenceConfig) -> None:
        self.inference_config = config
        self.message_layout = config.message_layout
        self.device = torch.device(config.device)
        self.batch_size = config.batch_size

        self.config_source = str(config.config_path)
        self.cfg: dict[str, Any] = load_config(config.config_path)
        self.stft_config: STFTConfig = make_stft_config(self.cfg)
        self.message_config: MessageConfig = make_message_config(self.cfg)
        self.sample_rate = int(
            config.sample_rate
            if config.sample_rate is not None
            else cfg_get(self.cfg, "data.sample_rate", 22050)
        )
        self.chunk_len = get_chunk_len(self.stft_config)
        self.num_bits = self.message_config.num_bits
        if self.num_bits != self.message_layout.total_bits:
            raise ValueError(
                f"Message mode {self.message_layout.mode!r} requires "
                f"{self.message_layout.total_bits} model bits, got {self.num_bits}"
            )

        checkpoint = _load_checkpoint(config.checkpoint_path)
        self.model: WatermarkModel = _build_model(
            self.cfg, self.stft_config, self.message_config, self.device
        )
        _load_state_dict(self.model, checkpoint)
        self.model.eval()

        self.localizer: SyncLocalizer | None = None
        localizer_path = config.localizer_path
        if localizer_path is not None:
            if Path(localizer_path).resolve() == Path(config.checkpoint_path).resolve():
                localizer_checkpoint = checkpoint
            else:
                localizer_checkpoint = _load_checkpoint(localizer_path)
            self.localizer = self._load_localizer(localizer_checkpoint)

        self.verifier = WatermarkVerifier(self.message_layout)

    def _load_localizer(self, checkpoint: dict[str, Any]) -> SyncLocalizer:
        """Construct the localizer directly from its saved weights."""
        state_dict = checkpoint.get("localizer")
        if not isinstance(state_dict, dict):
            raise ValueError("Localizer checkpoint must contain a 'localizer' state dict")
        # The first linear layer has shape (hidden_dim, input_features).
        # Its saved weights specify the architecture even without training config.
        head_weight = state_dict.get("head.1.weight")
        if not isinstance(head_weight, torch.Tensor) or head_weight.ndim != 2:
            raise ValueError("Localizer checkpoint has no valid 'head.1.weight'")
        localizer = SyncLocalizer(hidden_dim=int(head_weight.shape[0]))
        localizer.load_state_dict(state_dict, strict=True)
        localizer.to(self.device).eval()
        localizer.requires_grad_(False)
        return localizer

    @torch.no_grad()
    def embed_chunks(self, chunks: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        chunks = chunks.to(self.device)
        bits = bits.reshape(-1, self.num_bits).to(self.device)
        if bits.shape[0] not in (1, chunks.shape[0]):
            raise ValueError(
                "bits must contain one payload or one payload per audio chunk"
            )
        outputs = []
        for start in range(0, chunks.shape[0], self.batch_size):
            batch = chunks[start : start + self.batch_size]
            if bits.shape[0] == 1:
                batch_bits = bits.expand(batch.shape[0], -1).contiguous()
            else:
                batch_bits = bits[start : start + batch.shape[0]]
            stft = waveform_to_stft_ri(batch, cfg=self.stft_config)
            message = batch_bits
            embedded_stft = self.model.embedder(stft, message)
            outputs.append(
                stft_ri_to_waveform(
                    embedded_stft,
                    length=self.chunk_len,
                    cfg=self.stft_config,
                )
            )
        if not outputs:
            return chunks.new_empty((0, self.chunk_len))
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def embed_audio(
        self,
        waveform: torch.Tensor,
        bits: torch.Tensor,
        *,
        min_last_ratio: float = 0.0,
    ) -> torch.Tensor:
        waveform = waveform.reshape(-1).to(self.device)
        original_len = waveform.numel()

        chunks, represented_len = split_padded_chunks(
            waveform, self.chunk_len, min_last_ratio
        )

        if chunks.shape[0] == 0:
            raise ValueError(
                "Audio is shorter than the configured embedding minimum"
            )

        embedded = self.embed_chunks(chunks, bits).reshape(-1)[:represented_len]

        # A tail shorter than min_last_ratio is deliberately not watermarked,
        # but it must remain in the output unchanged.
        if represented_len < original_len:
            embedded = torch.cat(
                [embedded, waveform[represented_len:]],
                dim=0,
            )

        return embedded

    @torch.no_grad()
    def detector_logits(self, chunks: torch.Tensor) -> torch.Tensor:
        chunks = chunks.to(self.device)
        outputs = []
        for start in range(0, chunks.shape[0], self.batch_size):
            batch = chunks[start : start + self.batch_size]
            stft = waveform_to_stft_ri(batch, cfg=self.stft_config)
            outputs.append(self.model.detector(stft))
        if not outputs:
            return chunks.new_empty((0, self.num_bits))
        return torch.cat(outputs, dim=0)

    def embed(self, waveform: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
        """Mark full chunks; keep and zero-pad a tail only above its length threshold."""
        return self.embed_audio(
            waveform, bits, min_last_ratio=self.inference_config.min_embed_tail_ratio
        )

    def _make_scan(
        self,
        logits: torch.Tensor,
        starts: list[int],
        audio_num_samples: int,
        localizer_scores: torch.Tensor | None = None,
    ) -> WindowScan:
        """Attach sync-bit diagnostics and one consistent confidence score.

        Sync errors are calculated only for message layouts with sync bits.
        Detector confidence is the mean absolute logit over ALL bits.
        The historical `sync_confidence` field name is kept for compatibility.
        """
        if logits.shape[-1] != self.message_layout.total_bits:
            raise ValueError(
                f"Message mode {self.message_layout.mode!r} requires "
                f"{self.message_layout.total_bits} logits, got {logits.shape[-1]}"
            )
        if logits.shape[0] != len(starts):
            raise ValueError("Window starts and detector logits have different lengths")
        if localizer_scores is not None and localizer_scores.shape != (len(starts),):
            raise ValueError("Window starts and localizer scores have different lengths")

        if logits.shape[0] == 0:
            sync_errors = torch.empty(0, dtype=torch.long, device=logits.device)
            confidence = logits.new_empty((0,))
        else:
            if self.message_layout.sync_bits:
                expected_sync = sync_bits_tensor(
                    logits.device, mode=self.message_layout.mode
                )
                predicted_sync = (logits[:, self.message_layout.sync_slice] >= 0.0).float()
                sync_errors = (predicted_sync != expected_sync.unsqueeze(0)).sum(dim=1)
            else:
                # No synchronization field: -1 means 'not applicable', not 'zero errors'.
                sync_errors = torch.full(
                    (len(starts),), -1, dtype=torch.long, device=logits.device
                )
            confidence = logits.abs().mean(dim=1)

        return WindowScan(
            logits=logits,
            starts_samples=starts,
            sync_errors=sync_errors,
            sync_confidence=confidence,
            audio_num_samples=audio_num_samples,
            sample_rate=self.sample_rate,
            chunk_len=self.chunk_len,
            localizer_scores=localizer_scores,
        )

    @torch.no_grad()
    def scan_static(self, waveform: torch.Tensor) -> WindowScan:
        """Evaluate the aligned chunks only. No search or candidate filtering."""
        waveform = waveform.reshape(-1).to(self.device)
        windows, _ = split_padded_chunks(
            waveform, self.chunk_len, self.inference_config.min_audio_ratio
        )
        starts = [i * self.chunk_len for i in range(windows.shape[0])]
        logits = (
            self.detector_logits(windows)
            if windows.shape[0] else waveform.new_empty((0, self.num_bits))
        )
        return self._make_scan(logits, starts, int(waveform.numel()))

    @torch.no_grad()
    def scan_sliding(self, waveform: torch.Tensor) -> WindowScan:
        """Evaluate the search grid, materializing audio windows batch by batch."""
        waveform = waveform.reshape(-1).to(self.device)
        starts = sliding_window_starts(
            total_samples=int(waveform.numel()),
            chunk_len=self.chunk_len,
            step_samples=max(1, round(self.inference_config.step_seconds * self.sample_rate)),
            min_audio_ratio=self.inference_config.min_audio_ratio,
            boundary_pad_ratio=self.inference_config.boundary_pad_ratio,
        )
        if not starts:
            logits = waveform.new_empty((0, self.num_bits))
            return self._make_scan(logits, starts, int(waveform.numel()))

        pad = int(round(self.inference_config.boundary_pad_ratio * self.chunk_len))
        padded = torch.nn.functional.pad(waveform, (pad, pad))
        logits_batches = []
        localizer_batches = []
        for offset in range(0, len(starts), self.batch_size):
            batch_starts = starts[offset:offset + self.batch_size]
            windows = torch.stack([
                padded[start + pad:start + pad + self.chunk_len]
                for start in batch_starts
            ])
            if self.localizer is None:
                logits_batches.append(self.detector_logits(windows))
            else:
                # Both networks receive exactly the same STFT windows.
                stft = waveform_to_stft_ri(windows, cfg=self.stft_config)
                logits_batches.append(self.model.detector(stft))
                localizer_batches.append(
                    self.localizer(stft, detector=self.model.detector).sigmoid().reshape(-1)
                )
        logits = torch.cat(logits_batches, dim=0)
        localizer_scores = (
            torch.cat(localizer_batches, dim=0) if localizer_batches else None
        )
        return self._make_scan(
            logits, starts, int(waveform.numel()), localizer_scores=localizer_scores
        )

    def scan(self, waveform: torch.Tensor, mode: str = "sliding") -> WindowScan:
        """Compatibility entry point; the two scanning routes are separate."""
        if mode == "static":
            return self.scan_static(waveform)
        if mode == "sliding":
            return self.scan_sliding(waveform)
        raise ValueError("mode must be 'static' or 'sliding'")

    def _empty_metadata(self, scan: WindowScan) -> dict:
        estimated_chunks = estimate_chunk_count(
            scan.audio_num_samples,
            scan.chunk_len,
            self.inference_config.min_audio_ratio,
        )
        return {
            "sync_found": False,
            "sync_scanned_windows": scan.num_windows,
            "sync_candidate_windows": 0,
            "sync_selected_windows": 0,
            "sync_estimated_chunks": estimated_chunks,
            "sync_candidate_limit": 0,
            "sync_exact_window_count": int((scan.sync_errors == 0).sum().item()),
            "sync_best_errors": float("nan"),
            "sync_best_start_samples": float("nan"),
        }

    def _make_result(
        self,
        bits: torch.Tensor | None,
        scan: WindowScan,
        selected_indices: torch.Tensor | None,
        metadata: dict,
    ) -> DetectionResult:
        layout = self.message_layout
        extracted = ExtractedMessage.from_bits(bits, layout) if bits is not None else None
        selected = [] if selected_indices is None else [int(x) for x in selected_indices.tolist()]
        watermark_present = self.verifier.verify(metadata, message_extracted=extracted is not None)
        return DetectionResult(
            extracted=extracted,
            scan=scan,
            selected_indices=selected,
            selected_starts_samples=[scan.starts_samples[index] for index in selected],
            selected_sync_errors=(
                [int(scan.sync_errors[index].item()) for index in selected]
                if layout.sync_bits else []
            ),
            metadata=metadata,
            watermark_present=watermark_present,
        )

    def decode_scan(self, scan: WindowScan) -> DetectionResult:
        """Select sliding windows by sync confidence or localizer score.

        Sync retains probability averaging. localizer_weighted
        ranks score peaks jointly with confidence and uses weighted aggregation.
        """
        use_localizer = self.inference_config.selection_mode != "sync"
        has_sync = self.message_layout.sync_bits > 0
        if not use_localizer and not has_sync:
            raise ValueError(
                f"{self.message_layout.mode} has no sync bits: "
                "use selection_mode='localizer_weighted' for sliding extraction"
            )

        metadata = self._empty_metadata(scan)
        metadata["selection_mode"] = self.inference_config.selection_mode
        metadata["aggregation_mode"] = self.inference_config.aggregation_mode
        if scan.num_windows == 0:
            return self._make_result(None, scan, None, metadata)
        if use_localizer and scan.localizer_scores is None:
            raise ValueError("The sliding scan contains no localizer scores")

        # Sync can reject windows; localizer evaluates every scanned window.
        if has_sync:
            valid_sync = scan.candidate_indices()
            metadata["sync_found"] = bool(valid_sync.numel())
            metadata["sync_candidate_windows"] = int(valid_sync.numel())
        else:
            valid_sync = torch.empty(0, dtype=torch.long, device=scan.logits.device)

        if not use_localizer and valid_sync.numel() == 0:
            best = int(torch.argmin(scan.sync_errors).item())
            metadata["sync_best_errors"] = int(scan.sync_errors[best].item())
            metadata["sync_best_start_samples"] = scan.starts_samples[best]
            return self._make_result(None, scan, None, metadata)

        estimated_chunks = max(1, estimate_chunk_count(
            scan.audio_num_samples, scan.chunk_len, self.inference_config.min_audio_ratio
        ))
        metadata["sync_estimated_chunks"] = estimated_chunks
        metadata["sync_candidate_limit"] = estimated_chunks

        if use_localizer:
            scores = scan.localizer_scores
            candidates = torch.arange(scan.num_windows, device=scan.logits.device)
            metadata["localizer_found"] = True
            metadata["localizer_candidate_windows"] = scan.num_windows
        else:
            scores = scan.sync_confidence
            candidates = valid_sync

        if use_localizer:
            selected, peak_count = select_weighted_peaks(scan, self.inference_config.min_separation_ratio)
            metadata["localizer_candidate_windows"] = peak_count
            metadata["sync_candidate_limit"] = -1  # Unlimited in weighted mode.
            weights = localizer_aggregation_weights(scan, selected)
            bits = aggregate_weighted_logits(scan.logits[selected], weights)
        else:
            selected = select_temporally_diverse_candidates(
                candidate_indices=candidates,
                scores=scores,
                starts_samples=scan.starts_samples,
                estimated_chunks=estimated_chunks,
                chunk_len=scan.chunk_len,
                config=self.inference_config,
            )
            bits = aggregate_logits(scan.logits[selected])
        best = int(selected[0].item())
        metadata["sync_selected_windows"] = int(selected.numel())
        if use_localizer:
            max_score_index = int(torch.argmax(scores).item())
            metadata["localizer_best_start_samples"] = scan.starts_samples[max_score_index]
            metadata["localizer_best_score"] = float(scores[max_score_index].item())
        if has_sync:
            metadata["sync_best_errors"] = int(scan.sync_errors[best].item())
            metadata["sync_best_start_samples"] = scan.starts_samples[best]

        return self._make_result(bits, scan, selected, metadata)

    def decode_static(self, waveform: torch.Tensor) -> DetectionResult:
        """Aggregate every aligned segment, without search or sync filtering."""
        scan = self.scan_static(waveform)
        metadata = self._empty_metadata(scan)
        if scan.num_windows == 0:
            return self._make_result(None, scan, None, metadata)

        selected = torch.arange(scan.num_windows, device=scan.logits.device)
        bits = aggregate_logits(scan.logits)
        # Static always aggregates all aligned chunks. Sync diagnostics, when
        # present, are informational and never reject a window.
        if self.message_layout.sync_bits:
            best = int(torch.argmin(scan.sync_errors).item())
            matched = scan.sync_errors == 0
            metadata.update(
                sync_found=bool(matched.any().item()),
                sync_candidate_windows=int(matched.sum().item()),
                sync_best_errors=int(scan.sync_errors[best].item()),
                sync_best_start_samples=scan.starts_samples[best],
            )
        metadata.update(
            sync_selected_windows=scan.num_windows,
            sync_candidate_limit=scan.num_windows,
        )
        return self._make_result(bits, scan, selected, metadata)

    def decode_sliding(self, waveform: torch.Tensor) -> DetectionResult:
        """Search candidate windows, rank them, then aggregate/verify."""
        if self.inference_config.selection_mode == "sync" and self.message_layout.sync_bits == 0:
            raise ValueError(
                f"{self.message_layout.mode} has no sync bits: "
                "use selection_mode='localizer_weighted' for sliding extraction"
            )
        return self.decode_scan(self.scan_sliding(waveform))

    def decode(self, waveform: torch.Tensor, mode: str = "sliding") -> DetectionResult:
        """Dispatch explicitly to static or sliding extraction."""
        if mode == "static":
            return self.decode_static(waveform)
        if mode == "sliding":
            return self.decode_sliding(waveform)
        raise ValueError("mode must be 'static' or 'sliding'")
