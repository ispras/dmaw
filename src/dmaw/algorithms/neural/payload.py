"""Message layouts and deterministic example payload generation."""

from dataclasses import dataclass
from typing import Literal

import torch
from dmaw.algorithms.neural.settings import NEURAL_PROFILES


MessageMode = Literal["sync72", "loc64", "sync256", "loc256"]


@dataclass(frozen=True)
class MessageLayout:
    """Message consisting of payload bits followed by optional sync bits."""

    mode: MessageMode
    id_bits: int
    sync_bits: int = 0
    sync_word: int = 0

    def __post_init__(self):
        if self.id_bits <= 0 or self.sync_bits < 0:
            raise ValueError("Invalid message length")
        if not 0 <= self.sync_word < (1 << self.sync_bits):
            raise ValueError("Invalid synchronization word")
        if self.mode.startswith("sync") and not self.sync_bits:
            raise ValueError("Sync layouts require synchronization bits")
        if self.mode.startswith("loc") and self.sync_bits:
            raise ValueError("Localizer layouts must not contain synchronization bits")

    @property
    def payload_bits(self) -> int:
        return self.id_bits

    @property
    def total_bits(self) -> int:
        return self.payload_bits + self.sync_bits

    @property
    def sync_slice(self) -> slice:
        return slice(self.payload_bits, self.total_bits)


MESSAGE_LAYOUTS = {
    mode: MessageLayout(
        mode=mode,
        id_bits=profile.payload_bits,
        sync_bits=profile.sync_bits,
        sync_word=profile.sync_word,
    )
    for mode, profile in NEURAL_PROFILES.items()
}


def get_message_layout(mode: MessageMode = "sync256") -> MessageLayout:
    try:
        return MESSAGE_LAYOUTS[str(mode).lower().strip()]
    except KeyError:
        raise ValueError(f"Unknown message mode: {mode}") from None


def _int_to_bits(value: int, width: int) -> list[int]:
    return [(value >> shift) & 1 for shift in range(width - 1, -1, -1)]


def make_payload_bits(
    audio_idx: int,
    seed: int,
    device: str | torch.device,
    mode: MessageMode = "sync256",
) -> torch.Tensor:
    """Generate one reproducible example message, including optional sync bits."""
    layout = get_message_layout(mode)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + int(audio_idx))
    payload = torch.randint(0, 2, (layout.id_bits,), generator=generator).tolist()
    sync = _int_to_bits(layout.sync_word, layout.sync_bits)
    return torch.tensor([payload + sync], dtype=torch.float32, device=device)


def sync_bits_tensor(
    device: str | torch.device, mode: MessageMode = "sync256"
) -> torch.Tensor:
    layout = get_message_layout(mode)
    if not layout.sync_bits:
        raise ValueError(f"Message mode {layout.mode!r} has no synchronization bits")
    return torch.tensor(
        _int_to_bits(layout.sync_word, layout.sync_bits),
        dtype=torch.float32, device=device,
    )
