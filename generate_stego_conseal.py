"""Generate spatial stego images (S-UNIWARD/WOW/HILL/HUGO) from cover PGM files.

This script is resumable: existing output files are skipped.

Examples:
  python generate_stego_conseal.py --dataset boss --algorithm S-UNIWARD --bpp 0.4 --workers 8
  python generate_stego_conseal.py --dataset bows --algorithm S-UNIWARD --bpp 0.4 --workers 8
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def _embed_one(
    in_path: str,
    out_path: str,
    algorithm: str,
    alpha: float,
    seed: int,
) -> tuple[str, bool, str]:
    try:
        import conseal as cl

        ip = Path(in_path)
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        if op.exists():
            return str(ip), True, "exists"

        with Image.open(ip) as im:
            x0 = np.asarray(im.convert("L"), dtype=np.uint8)

        alg = algorithm.upper()
        if alg == "S-UNIWARD":
            x1 = cl.suniward.simulate_single_channel(x0=x0, alpha=alpha, seed=seed)
        elif alg == "WOW":
            x1 = cl.wow.simulate_single_channel(x0=x0, alpha=alpha, seed=seed)
        elif alg == "HILL":
            x1 = cl.hill.simulate_single_channel(x0=x0, alpha=alpha, seed=seed)
        elif alg == "HUGO":
            x1 = cl.hugo.simulate_single_channel(x0=x0, alpha=alpha, seed=seed)
        else:
            return str(ip), False, f"unsupported algorithm: {algorithm}"

        x1 = np.asarray(x1, dtype=np.uint8)
        Image.fromarray(x1, mode="L").save(op)
        return str(ip), True, "ok"
    except Exception as e:  # pragma: no cover
        return in_path, False, repr(e)


def _cover_dir(data_root: Path, dataset: str) -> Path:
    if dataset == "boss":
        return data_root / "BOSSbase-1.01" / "cover"
    if dataset == "bows":
        return data_root / "BOWS2" / "cover"
    raise ValueError(dataset)


def _stego_dir(data_root: Path, dataset: str, algorithm: str, bpp: float) -> Path:
    ds = "BOSSbase-1.01" if dataset == "boss" else "BOWS2"
    return data_root / ds / "stego" / algorithm / f"{bpp:g}bpp" / "stego"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--dataset", choices=("boss", "bows"), required=True)
    ap.add_argument("--algorithm", type=str, default="S-UNIWARD")
    ap.add_argument("--bpp", type=float, default=0.4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Generate only first N covers for smoke tests")
    args = ap.parse_args()

    data_root = args.data_root.resolve()
    cover = _cover_dir(data_root, args.dataset)
    out_dir = _stego_dir(data_root, args.dataset, args.algorithm, args.bpp)
    out_dir.mkdir(parents=True, exist_ok=True)

    covers = sorted(cover.glob("*.pgm"), key=lambda p: int(p.stem))
    if args.limit > 0:
        covers = covers[: args.limit]
    if not covers:
        raise SystemExit(f"no cover images found in {cover}")

    pending: list[tuple[Path, Path, int]] = []
    for p in covers:
        op = out_dir / p.name
        if not op.exists():
            per_file_seed = args.seed + int(p.stem)
            pending.append((p, op, per_file_seed))

    print(f"cover_dir={cover}")
    print(f"out_dir={out_dir}")
    print(f"total_covers={len(covers)} pending={len(pending)} workers={args.workers}")
    if not pending:
        print("nothing to do")
        return

    ok = 0
    fail = 0
    first_err = None
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [
            ex.submit(
                _embed_one,
                str(ip),
                str(op),
                args.algorithm,
                float(args.bpp),
                int(sd),
            )
            for ip, op, sd in pending
        ]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{args.dataset}:{args.algorithm}:{args.bpp:g}"):
            _, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail += 1
                if first_err is None:
                    first_err = msg

    print(f"done ok={ok} fail={fail} out_dir={out_dir}")
    if first_err:
        print(f"first_error={first_err}")


if __name__ == "__main__":
    main()

