import torch
from torch import nn


class SyncLocalizer(nn.Module):
    def __init__(self, hidden_dim: int = 128):
        super().__init__()
        channels = [1, 16, 32, 64, 64]
        layers = []
        for i in range(4):
            layers.extend([
                nn.Conv2d(channels[i], channels[i + 1], 5, stride=2, padding=2),
                nn.GroupNorm(4 if channels[i + 1] <= 16 else 8, channels[i + 1]),
                nn.SiLU(),
            ])
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4 + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, stft: torch.Tensor, detector: nn.Module) -> torch.Tensor:
        real, imag = stft[:, 0:1], stft[:, 1:2]
        magnitude = torch.sqrt(real.square() + imag.square() + 1e-8)
        x = torch.log1p(magnitude)
        x = (x - x.mean(dim=(-2, -1), keepdim=True)) / (
            x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        )
        pooled = self.pool(self.features(x)).flatten(1)

        was_training = detector.training
        if was_training:
            detector.eval()
        try:
            with torch.no_grad():
                confidence = torch.log1p(detector(stft).abs().mean(dim=1, keepdim=True))
        finally:
            if was_training:
                detector.train()
        return self.head(torch.cat([pooled, confidence], dim=1)).squeeze(-1)
