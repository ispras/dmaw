from dataclasses import dataclass

@dataclass
class STFTConfig:
    n_fft: int = 1023
    win_length: int = 1023
    hop_length: int = 511
    n_frames: int = 64
    eps: float = 1.0e-8

    center: bool = True
    pad_mode: str = "reflect"
    normalized: bool = False
    onesided: bool = True

    @property
    def n_freq(self) -> int:
        if self.onesided:
            return self.n_fft // 2 + 1
        return self.n_fft

    @property
    def chunk_len(self) -> int:
        if self.center:
            if self.n_fft % 2 == 1:
                return (self.n_frames - 1) * self.hop_length + 1

            return (self.n_frames - 1) * self.hop_length

        return self.win_length + (self.n_frames - 1) * self.hop_length


@dataclass(frozen=True)
class MessageConfig:
    num_bits: int = 512
    latent_h: int = 16
    latent_w: int = 2
