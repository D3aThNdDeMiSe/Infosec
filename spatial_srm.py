"""30-filter Spatial Rich Model (SRM) bank as a fixed conv front-end.

Kernels follow the normalized set used in PENet / YeNet-style steganalysis code:
https://github.com/revere7/PENet_Steganalysis/blob/main/srm_filter_kernel.py
All filters are embedded in 5x5 (3x3 kernels centered) for a single conv2d(padding=2).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

filter_class_1 = [
    np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 1, 0], [0, -1, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 1], [0, -1, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [1, -1, 0], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, -1, 1], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, -1, 0], [1, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, -1, 0], [0, 1, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32),
]

filter_class_2 = [
    np.array([[1, 0, 0], [0, -2, 0], [0, 0, 1]], dtype=np.float32),
    np.array([[0, 1, 0], [0, -2, 0], [0, 1, 0]], dtype=np.float32),
    np.array([[0, 0, 1], [0, -2, 0], [1, 0, 0]], dtype=np.float32),
    np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=np.float32),
]

filter_class_3 = [
    np.array(
        [
            [-1, 0, 0, 0, 0],
            [0, 3, 0, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, -1, 0, 0],
            [0, 0, 3, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, -1],
            [0, 0, 0, 3, 0],
            [0, 0, -3, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -3, 3, -1],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 0, 3, 0],
            [0, 0, 0, 0, -1],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, -3, 0, 0],
            [0, 0, 3, 0, 0],
            [0, 0, -1, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, -3, 0, 0],
            [0, 3, 0, 0, 0],
            [-1, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [-1, 3, -3, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
]

filter_edge_3x3 = [
    np.array([[-1, 2, -1], [2, -4, 2], [0, 0, 0]], dtype=np.float32),
    np.array([[0, 2, -1], [0, -4, 2], [0, 2, -1]], dtype=np.float32),
    np.array([[0, 0, 0], [2, -4, 2], [-1, 2, -1]], dtype=np.float32),
    np.array([[-1, 2, 0], [2, -4, 0], [-1, 2, 0]], dtype=np.float32),
]

filter_edge_5x5 = [
    np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, -2, 2, -1],
            [0, 0, 8, -6, 2],
            [0, 0, -12, 8, -2],
            [0, 0, 8, -6, 2],
            [0, 0, -2, 2, -1],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    ),
    np.array(
        [
            [-1, 2, -2, 0, 0],
            [2, -6, 8, 0, 0],
            [-2, 8, -12, 0, 0],
            [2, -6, 8, 0, 0],
            [-1, 2, -2, 0, 0],
        ],
        dtype=np.float32,
    ),
]

square_3x3 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float32)

square_5x5 = np.array(
    [
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ],
    dtype=np.float32,
)

normalized_filter_class_2 = [hpf / 2.0 for hpf in filter_class_2]
normalized_filter_class_3 = [hpf / 3.0 for hpf in filter_class_3]
normalized_filter_edge_3x3 = [hpf / 4.0 for hpf in filter_edge_3x3]
normalized_square_3x3 = square_3x3 / 4.0
normalized_filter_edge_5x5 = [hpf / 12.0 for hpf in filter_edge_5x5]
normalized_square_5x5 = square_5x5 / 12.0

ALL_NORMALIZED_HPF_LIST = (
    filter_class_1
    + normalized_filter_class_2
    + normalized_filter_class_3
    + normalized_filter_edge_3x3
    + normalized_filter_edge_5x5
    + [normalized_square_3x3, normalized_square_5x5]
)

SRM_NUM_FILTERS = len(ALL_NORMALIZED_HPF_LIST)


def _pad_kernel_to_5(k: np.ndarray) -> np.ndarray:
    h, w = k.shape
    out = np.zeros((5, 5), dtype=np.float32)
    if h == 5 and w == 5:
        out[:, :] = k
    elif h == 3 and w == 3:
        out[1:4, 1:4] = k
    else:
        raise ValueError(f"unexpected kernel shape {k.shape}")
    return out


def srm_conv_weights() -> torch.Tensor:
    """Shape [30, 1, 5, 5] for conv2d(..., padding=2)."""
    mats = [_pad_kernel_to_5(k) for k in ALL_NORMALIZED_HPF_LIST]
    stacked = np.stack(mats, axis=0)[:, np.newaxis, :, :]
    return torch.tensor(stacked, dtype=torch.float32)


SRM_NUM_FILTERS = len(ALL_NORMALIZED_HPF_LIST)


class SRMLayer(nn.Module):
    """Fixed SRM conv + optional TLU + per-map instance normalization (spatial)."""

    def __init__(self, tlu_threshold: float = 3.0, instance_norm: bool = True) -> None:
        super().__init__()
        self.register_buffer("weight", srm_conv_weights())
        self.tlu_threshold = float(tlu_threshold)
        self.instance_norm = instance_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) != 1:
            raise ValueError("SRMLayer expects 1 input channel (grayscale)")
        y = F.conv2d(x, self.weight, padding=2)
        t = self.tlu_threshold
        if t > 0:
            y = torch.clamp(y, -t, t)
        if self.instance_norm:
            mean = y.mean(dim=(2, 3), keepdim=True)
            std = y.std(dim=(2, 3), keepdim=True).clamp_min(1e-3)
            y = (y - mean) / std
        return y
