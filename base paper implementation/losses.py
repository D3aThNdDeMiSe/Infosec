import torch
import torch.nn.functional as F


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, gamma: float, alpha: float = 0.5) -> torch.Tensor:
    """Binary focal loss (class 0 / 1)."""
    ce = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce)
    at = torch.where(targets == 1, alpha, 1.0 - alpha)
    return (at * (1 - pt).pow(gamma) * ce).mean()
