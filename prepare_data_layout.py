"""Normalize cover layout and optionally import stego trees.

Usage examples (run from project root):
  python prepare_data_layout.py --normalize-covers --validate-only
  python prepare_data_layout.py --normalize-covers --stego-source "E:\\datasets\\bossbase-bows2-kaggle"
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _move_all_pgm(src: Path, dst: Path) -> int:
    if not src.is_dir():
        return 0
    _ensure_dir(dst)
    n = 0
    for f in src.glob("*.pgm"):
        target = dst / f.name
        if target.exists():
            continue
        shutil.move(str(f), str(target))
        n += 1
    return n


def _count_pgm(d: Path) -> int:
    if not d.is_dir():
        return 0
    return sum(1 for _ in d.glob("*.pgm"))


def _copy_tree(src: Path, dst: Path) -> int:
    if not src.is_dir():
        return 0
    _ensure_dir(dst)
    copied = 0
    for p in src.rglob("*.pgm"):
        rel = p.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            continue
        shutil.copy2(p, out)
        copied += 1
    return copied


def normalize_covers(data: Path) -> None:
    boss_dst = data / "BOSSbase-1.01" / "cover"
    bows_dst = data / "BOWS2" / "cover"

    moved_boss = _move_all_pgm(data / "BOSSbase_1.01" / "BOSSbase_1.01", boss_dst)
    moved_bows = _move_all_pgm(data / "BOWS2" / "BOWS2" / "cover", bows_dst)

    print(f"normalized covers: moved boss={moved_boss}, bows={moved_bows}")


def import_stego(data: Path, stego_source: Path) -> None:
    """Import stego trees if source has known layouts.

    Expected useful trees under source:
      BOSSbase-1.01/stego/...
      BOWS2/stego/...
    """
    copied_total = 0
    pairs = [
        (stego_source / "BOSSbase-1.01" / "stego", data / "BOSSbase-1.01" / "stego"),
        (stego_source / "BOWS2" / "stego", data / "BOWS2" / "stego"),
    ]
    for src, dst in pairs:
        copied = _copy_tree(src, dst)
        copied_total += copied
        if copied:
            print(f"imported {copied} files: {src} -> {dst}")
    if copied_total == 0:
        print("no stego files imported (source layout missing or empty).")


def print_summary(data: Path) -> None:
    boss_cover = _count_pgm(data / "BOSSbase-1.01" / "cover")
    bows_cover = _count_pgm(data / "BOWS2" / "cover")
    boss_su04 = _count_pgm(data / "BOSSbase-1.01" / "stego" / "S-UNIWARD" / "0.4bpp" / "stego")
    bows_su04 = _count_pgm(data / "BOWS2" / "stego" / "S-UNIWARD" / "0.4bpp" / "stego")
    boss_su02 = _count_pgm(data / "BOSSbase-1.01" / "stego" / "S-UNIWARD" / "0.2bpp" / "stego")
    bows_su02 = _count_pgm(data / "BOWS2" / "stego" / "S-UNIWARD" / "0.2bpp" / "stego")
    print("summary:")
    print(f"  boss cover: {boss_cover}")
    print(f"  bows cover: {bows_cover}")
    print(f"  boss S-UNIWARD 0.4bpp stego: {boss_su04}")
    print(f"  bows S-UNIWARD 0.4bpp stego: {bows_su04}")
    print(f"  boss S-UNIWARD 0.2bpp stego: {boss_su02}")
    print(f"  bows S-UNIWARD 0.2bpp stego: {bows_su02}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--normalize-covers", action="store_true")
    ap.add_argument("--stego-source", type=Path, default=None, help="Directory containing BOSSbase-1.01/stego and BOWS2/stego trees.")
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    data = args.data_root.resolve()
    if not data.is_dir():
        raise SystemExit(f"data root not found: {data}")

    if not args.validate_only:
        if args.normalize_covers:
            normalize_covers(data)
        if args.stego_source is not None:
            import_stego(data, args.stego_source.resolve())

    print_summary(data)


if __name__ == "__main__":
    main()

