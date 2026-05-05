from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

import config


def list_cover_stems(cover_dir: Path) -> list[str]:
    return sorted([p.stem for p in cover_dir.glob("*.pgm")], key=lambda s: int(s))


def paper_splits(stems: list[str], seed: int = 42):
    """Create pair-consistent stem splits for cover and stego.

    Using different permutations for cover vs stego can leak the same stem
    across train/test with opposite labels. Keep split membership shared by stem.
    """
    rng = np.random.default_rng(seed)
    stems = np.array(stems)
    perm = rng.permutation(len(stems))
    cut = int(len(stems) * 0.7)
    train_cover = stems[perm[:cut]].tolist()
    test_cover = stems[perm[cut:]].tolist()
    train_stego = train_cover
    test_stego = test_cover
    return train_cover, test_cover, train_stego, test_stego


def bpp_to_dirname(bpp: float) -> str:
    """Folder names like 0.2bpp, 0.4bpp."""
    return f"{bpp:g}bpp"


def collect_stego_paths(
    stem: str,
    algorithms: tuple[str, ...],
    bpps: tuple[str, ...],
) -> list[Path]:
    paths = []
    for alg in algorithms:
        for bpp in bpps:
            p = config.BOSS_STEGO_ROOT / alg / bpp / "stego" / f"{stem}.pgm"
            if p.is_file():
                paths.append(p)
    return paths


class MultiAlgoBossDataset(Dataset):
    """Cover (0) + stego (1); algorithms and bpp folders configurable for fair baseline comparison."""

    def __init__(
        self,
        cover_stems: list[str],
        stego_stems: list[str],
        cover_dir: Path,
        algorithms: tuple[str, ...] | None = None,
        bpps: tuple[str, ...] | None = None,
        *,
        img_size: int | None = None,
    ) -> None:
        algs = algorithms if algorithms is not None else config.ALGORITHMS
        bpp_dirs = bpps if bpps is not None else config.BPPS
        self.samples: list[tuple[Path, int]] = []
        for s in cover_stems:
            self.samples.append((cover_dir / f"{s}.pgm", 0))
        for s in stego_stems:
            for p in collect_stego_paths(s, algs, bpp_dirs):
                self.samples.append((p, 1))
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
