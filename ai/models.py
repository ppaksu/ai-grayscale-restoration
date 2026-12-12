from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class DiagnosisNet(nn.Module):
    """Predict independent probabilities of low light and noise."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(33, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The fixed diagonal high-pass statistic retains noise evidence that
        # average pooling would otherwise discard.
        kernel = x.new_tensor([[[[.5, -.5], [-.5, .5]]]])
        hh = F.conv2d(x, kernel, stride=2).abs().flatten(1).median(dim=1).values
        features = torch.cat([self.features(x).flatten(1), 10*hh[:,None]], dim=1)
        return self.head(features)

class FusionNet(nn.Module):
    """Per-pixel softmax weights for three aligned candidate images."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
            nn.Conv2d(24, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 3, 1),
        )

    def forward(self, degraded: torch.Tensor, candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if degraded.shape[1] != 1 or candidates.shape[1] != 3 or degraded.shape[-2:] != candidates.shape[-2:]:
            raise ValueError("expected degraded [N,1,H,W] and candidates [N,3,H,W]")
        weights = F.softmax(self.net(torch.cat([degraded, candidates], dim=1)), dim=1)
        fused = (weights * candidates).sum(dim=1, keepdim=True)
        return fused, weights

class AdaptiveFusionNet(nn.Module):
    """Candidate gating plus bounded learned correction.

    A convex mixture cannot repair an error shared by every candidate. The
    correction branch can, while the softmax map still shows candidate use.
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        )
        self.gate = nn.Conv2d(32, 3, 1)
        self.correction = nn.Conv2d(32, 1, 1)

    def forward(self, degraded: torch.Tensor, candidates: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if degraded.shape[1] != 1 or candidates.shape[1] != 3 or degraded.shape[-2:] != candidates.shape[-2:]:
            raise ValueError("expected degraded [N,1,H,W] and candidates [N,3,H,W]")
        features = self.features(torch.cat([degraded,candidates],dim=1))
        weights = F.softmax(self.gate(features), dim=1)
        base = (weights*candidates).sum(dim=1,keepdim=True)
        residual = .20*torch.tanh(self.correction(features))
        return (base+residual).clamp(0,1), weights, residual

class DnCNNBlind(nn.Module):
    """KAIR blind grayscale DnCNN layout: 20 conv layers, ReLU between."""
    def __init__(self):
        super().__init__()
        layers = []
        for i in range(20):
            layers.append(nn.Conv2d(1 if i == 0 else 64, 1 if i == 19 else 64, 3, padding=1))
            if i < 19: layers.append(nn.ReLU(inplace=True))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.model(x)

class ZeroDCE(nn.Module):
    """Original Zero-DCE seven-convolution curve architecture for inference."""
    def __init__(self):
        super().__init__()
        self.e_conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.e_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.e_conv3 = nn.Conv2d(32, 32, 3, padding=1)
        self.e_conv4 = nn.Conv2d(32, 32, 3, padding=1)
        self.e_conv5 = nn.Conv2d(64, 32, 3, padding=1)
        self.e_conv6 = nn.Conv2d(64, 32, 3, padding=1)
        self.e_conv7 = nn.Conv2d(64, 24, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = F.relu(self.e_conv1(x))
        x2 = F.relu(self.e_conv2(x1))
        x3 = F.relu(self.e_conv3(x2))
        x4 = F.relu(self.e_conv4(x3))
        x5 = F.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = F.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        curves = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        for r in curves.split(3, dim=1):
            x = x + r * (x.square() - x)
        return x


class PreservationNet(nn.Module):
    """Small grayscale joint restorer with an explicit identity path.

    The illumination and high-frequency maps are observations, not oracle
    labels. A learned gate controls the residual. Strength zero gives an
    exact identity path; automatic dark-scene recognition remains empirical.
    """

    def __init__(self, width: int = 24):
        super().__init__()
        def block(inp: int, out: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(inp, out, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(out, out, 3, padding=1), nn.ReLU(inplace=True))
        self.encoder1 = block(5, width)
        self.encoder2 = block(width, width * 2)
        self.middle = block(width * 2, width * 2)
        self.decoder = block(width * 3, width)
        self.residual = nn.Conv2d(width, 1, 1)
        self.gate = nn.Conv2d(width, 1, 1)

    @staticmethod
    def guides(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        illumination = F.avg_pool2d(x, 15, stride=1, padding=7)
        high = (x - F.avg_pool2d(x, 3, stride=1, padding=1)).abs()
        noise = F.avg_pool2d(high, 7, stride=1, padding=3)
        return illumination, noise

    def forward(self, x: torch.Tensor, strength: float = 1.0,
                global_stats: tuple[float, float] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("expected [N,1,H,W] grayscale tensor")
        illumination, noise = self.guides(x)
        if global_stats is None:
            mean = x.mean(dim=(2, 3), keepdim=True).expand_as(x)
            spread = x.std(dim=(2, 3), keepdim=True, unbiased=False).expand_as(x)
        else:
            mean = x.new_full(x.shape, global_stats[0])
            spread = x.new_full(x.shape, global_stats[1])
        a = self.encoder1(torch.cat([x, illumination, noise, mean, spread], dim=1))
        b = self.encoder2(F.avg_pool2d(a, 2))
        b = self.middle(b)
        b = F.interpolate(b, size=x.shape[-2:], mode="bilinear", align_corners=False)
        features = self.decoder(torch.cat([a, b], dim=1))
        gate = torch.sigmoid(self.gate(features))
        output = (x + float(strength) * gate * torch.tanh(self.residual(features))).clamp(0, 1)
        return output, gate
