"""Triple-path CNN steganalyzer + Q-head (Bohang et al., Sci Rep 2025)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from spatial_srm import SRM_NUM_FILTERS, SRMLayer


class HighPassResidual(nn.Module):
    """Fixed steganalysis-style residual filters so the CNN sees noise, not image content."""

    def __init__(self) -> None:
        super().__init__()
        kernels = torch.tensor(
            [
                [[0, 0, 0], [0, 1, -1], [0, 0, 0]],      # horizontal difference
                [[0, 0, 0], [0, 1, 0], [0, -1, 0]],      # vertical difference
                [[0, 0, 0], [-1, 2, -1], [0, 0, 0]],     # horizontal second order
                [[0, -1, 0], [0, 2, 0], [0, -1, 0]],     # vertical second order
                [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],   # laplacian
            ],
            dtype=torch.float32,
        ).unsqueeze(1)
        self.register_buffer("weight", kernels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = F.conv2d(x, self.weight, padding=1)
        mean = r.mean(dim=(2, 3), keepdim=True)
        std = r.std(dim=(2, 3), keepdim=True).clamp_min(1e-3)
        return (r - mean) / std


class SinglePathCNN(nn.Module):
    """Five conv blocks. Pooling performs downsampling; stride-1 conv preserves weak residual signal."""

    def __init__(self, in_channels: int = 5) -> None:
        super().__init__()
        channels = [in_channels, 128, 64, 32, 16, 8]
        blocks = []
        for i in range(5):
            c_in, c_out = channels[i], channels[i + 1]
            blocks += [
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class TriplePathStegNet(nn.Module):
    """Uses lazy norms/linears so 256×512 or other PGM sizes work without hard-coded dim.

    front_end:
      - "srm": 30-filter Spatial Rich Model bank + TLU (standard steganalysis preprocessing).
      - "legacy": original 5 high-pass residuals (small ablation / old checkpoints).
    """

    def __init__(
        self,
        dropout: float = 0.45,
        *,
        front_end: str = "srm",
        srm_tlu: float = 3.0,
    ) -> None:
        super().__init__()
        fe = front_end.lower()
        if fe == "srm":
            self.residual = SRMLayer(tlu_threshold=srm_tlu)
            in_ch = SRM_NUM_FILTERS
        elif fe == "legacy":
            self.residual = HighPassResidual()
            in_ch = 5
        else:
            raise ValueError('front_end must be "srm" or "legacy"')
        self.path_a = SinglePathCNN(in_channels=in_ch)
        self.path_b = SinglePathCNN(in_channels=in_ch)
        self.path_c = SinglePathCNN(in_channels=in_ch)
        self.dropout = nn.Dropout(dropout)
        self.bn = nn.LazyBatchNorm1d()
        self.classifier = nn.Sequential(
            nn.LazyLinear(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )
        self.q_head = nn.Sequential(
            nn.LazyLinear(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.residual(x)
        fa = self.path_a(x).flatten(1)
        fb = self.path_b(x).flatten(1)
        fc = self.path_c(x).flatten(1)
        return torch.cat([fa, fb, fc], dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.forward_features(x)
        feat_n = self.bn(feat)
        feat_d = self.dropout(feat_n)
        logits = self.classifier(feat_d)
        q_logits = self.q_head(feat_d)
        return logits, q_logits, feat
