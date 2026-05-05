"""
Run base-paper training then our-paper training on matched data (BOSSbase 1.01,
same train/test split seed, same S-UNIWARD bpp) and print a small comparison.

No DE / RL / extra dependencies. Tune --base-* and --ours-* if you have more budget.

Usage (from project root):
  python compare_relative.py
  python compare_relative.py --bpp 0.4 --ours-epochs 12 --base-al-rounds 8
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "base paper implementation"
OURS_DIR = ROOT / "our paper implementation"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bpp", type=float, default=0.4, help="S-UNIWARD folder on BOSSbase, e.g. 0.4")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    ap.add_argument("--base-al-rounds", type=int, default=6)
    ap.add_argument("--base-epochs-per-round", type=int, default=6)
    ap.add_argument("--base-query", type=int, default=500)
    ap.add_argument("--batch-base", type=int, default=8)
    ap.add_argument("--ours-epochs", type=int, default=10)
    ap.add_argument("--batch-ours", type=int, default=8)
    args = ap.parse_args()

    if not BASE_DIR.is_dir() or not OURS_DIR.is_dir():
        raise SystemExit(f"Expected folders:\n  {BASE_DIR}\n  {OURS_DIR}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_json = args.out_dir / "baseline_boss_suniward.json"
    ours_json = args.out_dir / "ours_boss_suniward.json"
    base_run_dir = ROOT / "runs" / f"base_rel_seed{args.seed}_bpp{args.bpp:g}"
    ours_run_dir = ROOT / "runs" / f"ours_rel_seed{args.seed}_bpp{args.bpp:g}"

    base_cmd = [
        sys.executable,
        "train.py",
        "--dataset",
        "boss",
        "--bpp",
        str(args.bpp),
        "--seed",
        str(args.seed),
        "--al-rounds",
        str(args.base_al_rounds),
        "--epochs-per-round",
        str(args.base_epochs_per_round),
        "--query-per-round",
        str(args.base_query),
        "--batch-size",
        str(args.batch_base),
        "--run-dir",
        str(base_run_dir),
        "--save-metrics",
        str(base_json),
    ]
    ours_cmd = [
        sys.executable,
        "train_larsteg.py",
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.ours_epochs),
        "--batch-size",
        str(args.batch_ours),
        "--algorithms",
        "S-UNIWARD",
        "--stego-bpp",
        str(args.bpp),
        "--adv-eps",
        "0",
        "--run-dir",
        str(ours_run_dir),
        "--save-metrics",
        str(ours_json),
    ]

    print("Running baseline (triple-path CNN + AL)...")
    subprocess.run(base_cmd, cwd=str(BASE_DIR), check=True)
    print("Running ours (EfficientNet-B0, matched stego)...")
    subprocess.run(ours_cmd, cwd=str(OURS_DIR), check=True)

    b = json.loads(base_json.read_text(encoding="utf-8"))
    o = json.loads(ours_json.read_text(encoding="utf-8"))
    print()
    print(f"=== Relative comparison: BOSSbase 1.01, S-UNIWARD, {args.bpp} bpp, seed={args.seed} ===")
    for key in ("accuracy", "f1", "g_mean", "auc"):
        bv = b["metrics"][key]
        ov = o["metrics"][key]
        if isinstance(bv, (int, float)) and isinstance(ov, (int, float)):
            print(f"  {key:12} baseline={float(bv):.4f}  ours={float(ov):.4f}  Δ={float(ov) - float(bv):+.4f}")
        else:
            print(f"  {key:12} baseline={bv}  ours={ov}")
    print()
    print(f"JSON: {base_json.resolve()}")
    print(f"JSON: {ours_json.resolve()}")
    print()
    print("Use these numbers in your paper table; cite the same split seed and bpp.")


if __name__ == "__main__":
    main()
