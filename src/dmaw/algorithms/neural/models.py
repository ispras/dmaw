import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from dmaw.algorithms.neural.network_config import MessageConfig, STFTConfig


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int | tuple[int, int] = 2,
        padding: int = 2,
    ):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        skip_channels: int,
        use_dropout: bool,
    ):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=5,
            stride=2,
            padding=2,
            output_padding=1,
        )

        self.norm = nn.BatchNorm2d(out_channels + skip_channels)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5) if use_dropout else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.norm(x)
        x = self.act(x)
        x = self.dropout(x)
        return x


class MessageEncoder(nn.Module):
    def __init__(
        self,
        num_bits: int,
        out_channels: int,
        latent_h: int,
        latent_w: int,
        hidden_dim: int = 512,
    ):
        super().__init__()

        self.num_bits = num_bits
        self.out_channels = out_channels
        self.latent_h = latent_h
        self.latent_w = latent_w

        self.bit_embedding = nn.Embedding(2 * num_bits, hidden_dim)

        self.to_map = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_channels * latent_h * latent_w),
        )

        self.scale = 1.0 / math.sqrt(float(num_bits))

    def forward(self, message: torch.Tensor) -> torch.Tensor:
        if message.ndim == 4:
            bits = message[:, :, 0, 0]
        elif message.ndim == 2:
            bits = message
        else:
            raise ValueError(
                f"Expected message with shape Bx{self.num_bits} "
                f"or Bx{self.num_bits}xHxW, got {tuple(message.shape)}"
            )

        if bits.shape[1] != self.num_bits:
            raise ValueError(f"Expected {self.num_bits} bits, got {bits.shape[1]}")

        bits = bits.round().long()

        base = 2 * torch.arange(self.num_bits, device=bits.device)
        indices = base[None, :] + bits

        x = self.bit_embedding(indices)      # B x num_bits x hidden_dim
        x = x.sum(dim=1) * self.scale        # B x hidden_dim

        x = self.to_map(x)
        x = x.view(
            bits.shape[0],
            self.out_channels,
            self.latent_h,
            self.latent_w,
        )

        return x


class Embedder(nn.Module):
    def __init__(
        self,
        num_bits: int = 512,
        latent_h: int = 16,
        latent_w: int = 2,
        message_channels: int = 64,
        message_hidden_dim: int = 512,
        eps: float = 1.0e-8,
    ):
        super().__init__()

        self.num_bits = num_bits
        self.eps = eps

        self.conv0 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=5, stride=1, padding=2),
            nn.LeakyReLU(negative_slope=0.2),
        )

        self.down1 = ConvBlock(8, 16, stride=2)
        self.down2 = ConvBlock(16, 32, stride=2)
        self.down3 = ConvBlock(32, 64, stride=2)
        self.down4 = ConvBlock(64, 128, stride=2)
        self.down5 = ConvBlock(128, 256, stride=2)

        self.message_encoder = MessageEncoder(
            num_bits=num_bits,
            out_channels=message_channels,
            latent_h=latent_h,
            latent_w=latent_w,
            hidden_dim=message_hidden_dim,
        )
        mix_in_channels = 256 + message_channels

        self.mix = nn.Sequential(
            nn.Conv2d(mix_in_channels, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
        )

        self.up1 = UpBlock(256, 128, skip_channels=128, use_dropout=True)
        self.up2 = UpBlock(256, 64, skip_channels=64, use_dropout=True)
        self.up3 = UpBlock(128, 32, skip_channels=32, use_dropout=True)
        self.up4 = UpBlock(64, 16, skip_channels=16, use_dropout=False)
        self.up5 = UpBlock(32, 8, skip_channels=8, use_dropout=False)

        self.out = nn.Conv2d(
            in_channels=16,
            out_channels=1,
            kernel_size=5,
            stride=1,
            padding=2,
        )

    def forward(
        self,
        stft: torch.Tensor,
        message: torch.Tensor,
    ) -> torch.Tensor:
        real = stft[:, 0:1]
        imag = stft[:, 1:2]

        squared = real * real + imag * imag
        zero_eps = torch.ones_like(squared) * (squared == 0).float() * 1.0e-24
        magnitude = torch.sqrt(squared + zero_eps) - torch.sqrt(zero_eps)

        phase = torch.atan2(imag.detach(), real.detach())

        c0 = self.conv0(magnitude)
        c1 = self.down1(c0)
        c2 = self.down2(c1)
        c3 = self.down3(c2)
        c4 = self.down4(c3)
        c5 = self.down5(c4)

        message_features = self.message_encoder(message)

        if message_features.shape[-2:] != c5.shape[-2:]:
            raise ValueError(
                f"Message latent shape {tuple(message_features.shape[-2:])} "
                f"does not match embedder bottleneck {tuple(c5.shape[-2:])}"
            )

        x = torch.cat([c5, message_features], dim=1)
        x = self.mix(x)

        x = self.up1(x, c4)
        x = self.up2(x, c3)
        x = self.up3(x, c2)
        x = self.up4(x, c1)
        x = self.up5(x, c0)

        w = F.softplus(self.out(x), beta=1.0)

        embedded_magnitude = torch.relu(magnitude - w)

        embedded_real = embedded_magnitude * torch.cos(phase)
        embedded_imag = embedded_magnitude * torch.sin(phase)

        embedded = torch.cat([embedded_real, embedded_imag], dim=1)
        return embedded


class Detector(nn.Module):
    """Flatten detector."""

    def __init__(
        self,
        num_bits: int = 512,
        n_freq: int = 512,
        n_frames: int = 64,
        hidden_dim: int = 512,
        eps: float = 1.0e-8,
    ):
        super().__init__()

        self.num_bits = num_bits
        self.eps = eps

        self.features = nn.Sequential(
            ConvBlock(1, 32, stride=2),
            ConvBlock(32, 32, stride=2),
            ConvBlock(32, 64, stride=(1, 2)),
            ConvBlock(64, 64, stride=(1, 2)),
            ConvBlock(64, 128, stride=(1, 2)),
            ConvBlock(128, 128, stride=(1, 2)),
        )

        feature_shape = self._infer_feature_shape(
            n_freq=n_freq,
            n_frames=n_frames,
        )
        flat_dim = int(feature_shape[1] * feature_shape[2] * feature_shape[3])

        # Keep the original name for 256bv7 checkpoint compatibility.
        self.classifier = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(hidden_dim, num_bits),
        )

    def _to_magnitude(self, stft: torch.Tensor) -> torch.Tensor:
        real = stft[:, 0:1]
        imag = stft[:, 1:2]
        return torch.sqrt(real * real + imag * imag + self.eps)

    def _infer_feature_shape(
        self,
        n_freq: int,
        n_frames: int,
    ) -> tuple[int, int, int, int]:
        with torch.no_grad():
            dummy = torch.zeros(1, 2, n_freq, n_frames)
            mag = self._to_magnitude(dummy)
            out = self.features(mag)
            return tuple(out.shape)

    def forward(self, stft: torch.Tensor) -> torch.Tensor:
        x = self._to_magnitude(stft)
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


class WatermarkModel(nn.Module):
    def __init__(
        self,
        stft_config: STFTConfig | None = None,
        message_config: MessageConfig | None = None,
        embedder_message_channels: int = 64,
        embedder_message_hidden_dim: int = 512,
        detector_hidden_dim: int = 512,
    ):
        super().__init__()

        self.stft_config = stft_config if stft_config is not None else STFTConfig()
        self.message_config = (
            message_config if message_config is not None else MessageConfig()
        )

        self.embedder = Embedder(
            num_bits=self.message_config.num_bits,
            latent_h=self.message_config.latent_h,
            latent_w=self.message_config.latent_w,
            message_channels=embedder_message_channels,
            message_hidden_dim=embedder_message_hidden_dim,
        )

        self.detector = Detector(
            num_bits=self.message_config.num_bits,
            n_freq=self.stft_config.n_freq,
            n_frames=self.stft_config.n_frames,
            hidden_dim=detector_hidden_dim,
        )

    def forward(self, stft: torch.Tensor, message: torch.Tensor):
        """Embed a message and return the marked STFT and detector logits."""
        embedded = self.embedder(stft, message)
        return embedded, self.detector(embedded)
