"""BOSSbase / BOWS-2 loaders: paper split (60/40 cover, 70/30 stego)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset


def _list_basenames(cover_dir: Path) -> list[str]:
    paths = sorted(cover_dir.glob("*.pgm"), key=lambda p: int(p.stem))
    return [p.stem for p in paths]


class CoverStegoDataset(Dataset):
    def __init__(
        self,
        cover_stems: list[str],
        stego_stems: list[str],
        cover_dir: Path,
        stego_dir: Path,
        *,
        img_size: int | None = None,
    ) -> None:
        self.samples: list[tuple[Path, int]] = []
        for stem in cover_stems:
            self.samples.append((cover_dir / f"{stem}.pgm", 0))
        for stem in stego_stems:
            self.samples.append((stego_dir / f"{stem}.pgm", 1))
        self.n_cover = len(cover_stems)
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, y = self.samples[idx]
        with Image.open(path) as im:
            im = im.convert("L")
            if self.img_size is not None:
                im = im.resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
        x = torch.from_numpy(arr).unsqueeze(0)
        return x, torch.tensor(y, dtype=torch.long)


def paper_splits(
    cover_dir: Path,
    cover_train_ratio: float = 0.6,
    stego_train_ratio: float = 0.7,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Create pair-consistent train/test splits by stem.

    Historically this code used independent permutations for cover and stego,
    which can leak image sources across train/test (same stem in train cover and
    test stego, and vice versa). For steganalysis, keep cover/stego membership
    tied to the same stem in each split.

    We keep the old arguments for compatibility; stego_train_ratio drives the
    shared split ratio (default 0.7) because training steganalyzers typically
    use a larger train split.
    """
    stems = np.array(_list_basenames(cover_dir))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(stems))
    pair_train_ratio = float(stego_train_ratio)
    cut = int(len(stems) * pair_train_ratio)
    train_cover = stems[perm[:cut]].tolist()
    test_cover = stems[perm[cut:]].tolist()
    train_stego = train_cover
    test_stego = test_cover
    return train_cover, test_cover, train_stego, test_stego


def build_train_test(
    cover_dir: Path,
    stego_dir: Path,
    seed: int = 42,
    img_size: int | None = None,
) -> tuple[CoverStegoDataset, CoverStegoDataset]:
    tc, vc, ts, vs = paper_splits(cover_dir, seed=seed)
    kw = {"img_size": img_size}
    train_ds = CoverStegoDataset(tc, ts, cover_dir, stego_dir, **kw)
    test_ds = CoverStegoDataset(vc, vs, cover_dir, stego_dir, **kw)
    return train_ds, test_ds


def subset_from_indices(ds: Dataset, indices: list[int]) -> Subset:
    return Subset(ds, indices)


def predictive_entropy(logits: torch.Tensor) -> torch.Tensor:
    p = torch.softmax(logits, dim=-1)
    logp = torch.log(p + 1e-10)
    return -(p * logp).sum(dim=-1)
