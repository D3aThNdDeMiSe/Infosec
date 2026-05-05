from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from spatial_srm import SRMLayer


class EfficientStegNet(nn.Module):
    """EfficientNet-B0 with optional SRM front-end and 1x1 mapping to 3 RGB planes (ImageNet norm)."""

    def __init__(
        self,
        dropout: float = 0.3,
        *,
        use_srm: bool = True,
        srm_tlu: float = 3.0,
    ) -> None:
        super().__init__()
        self.use_srm = use_srm
        if use_srm:
            self.srm = SRMLayer(tlu_threshold=srm_tlu)
            self.rgb = nn.Conv2d(30, 3, kernel_size=1, bias=True)
        else:
            self.srm = None
            self.rgb = None
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.drop = nn.Dropout(dropout)
        in_fc = backbone.classifier[1].in_features
        self.head = nn.Linear(in_fc, 2)
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_srm:
            if x.size(1) != 1:
                raise ValueError("EfficientStegNet with SRM expects 1-channel grayscale input.")
            x = self.srm(x)
            x = self.rgb(x)
        elif x.size(1) == 1:
            x = x.expand(-1, 3, -1, -1)
        x = (x - self.imagenet_mean) / self.imagenet_std
        feat = self.features(x)
        feat = self.avgpool(feat)
        feat = torch.flatten(feat, 1)
        feat = self.drop(feat)
        return self.head(feat)
