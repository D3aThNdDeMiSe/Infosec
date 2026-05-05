"""
Load saved checkpoints for base + our implementations, run on the same official test split
(rebuilt from args stored in checkpoints), save comparison table + bar chart.

Usage (from project root):
  python compare_checkpoints.py \\
    --base-ckpt runs/base_boss_bpp0.4_seed42/checkpoints/checkpoint_latest.pt \\
    --ours-ckpt runs/ours_seed42/checkpoints/checkpoint_latest.pt \\
    --out-dir results/compare_run1
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
BASE_IMPL = _ROOT / "base paper implementation"
OURS_IMPL = _ROOT / "our paper implementation"


def _load_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collate(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    return xs, ys


def _a(d: dict, key: str, cast=None, default=None):
    v = d.get(key, default)
    if v is None or v == "":
        return default
    if cast is not None:
        try:
            return cast(v)
        except (TypeError, ValueError):
            return default
    return v


@torch.no_grad()
def _eval_binary_loader(model, loader, device, forward, threshold: float):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        logits = forward(model, x)
        prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        ps.append(prob)
        ys.append(y.numpy())
    y_true = np.concatenate(ys)
    probs = np.concatenate(ps)
    metrics_mod = _load_module("metrics_base", _ROOT / "base paper implementation" / "metrics.py")
    return metrics_mod.eval_with_threshold(y_true, probs, threshold)


def _forward_base(model, x):
    logits, _, _ = model(x)
    return logits


def _forward_ours(model, x):
    return model(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--ours-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=_ROOT / "results" / "checkpoint_compare")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from shared_train_utils import bar_compare, ensure_dirs, save_json

    base_ckpt = torch.load(args.base_ckpt, map_location=device, weights_only=False)
    ours_ckpt = torch.load(args.ours_ckpt, map_location=device, weights_only=False)
    if base_ckpt.get("kind") != "base":
        raise SystemExit("--base-ckpt must be a base-paper checkpoint (kind='base')")
    if ours_ckpt.get("kind") != "ours":
        raise SystemExit("--ours-ckpt must be an our-paper checkpoint (kind='ours')")

    ba = base_ckpt["args"]
    oa = ours_ckpt["args"]

    if str(BASE_IMPL) not in sys.path:
        sys.path.insert(0, str(BASE_IMPL))
    base_cfg = _load_module("bcfg", BASE_IMPL / "config.py")
    dataset = _a(ba, "dataset", str, "boss")
    bpp = _a(ba, "bpp", float, 0.4)
    seed = _a(ba, "seed", int, 42)
    bs = min(_a(ba, "batch_size", int, _a(ba, "batch-size", int, 8)), 8)

    if dataset == "boss":
        cover_dir = base_cfg.BOSS_COVER
        stego_dir = base_cfg.BOSS_STEGO_SUNI / f"{bpp}bpp" / "stego"
    else:
        cover_dir = base_cfg.BOWS_COVER
        stego_dir = base_cfg.BOWS_STEGO_SUNI / f"{bpp}bpp" / "stego"

    ds_mod = _load_module("ds_base", BASE_IMPL / "dataset.py")
    img_size_b = ba.get("img_size")
    if img_size_b is None:
        img_size_b = ba.get("img-size")
    if img_size_b in (None, "", 0, "0"):
        img_size_b = None
    else:
        img_size_b = int(img_size_b)
    full_train, test_ds = ds_mod.build_train_test(
        cover_dir, stego_dir, seed=seed, img_size=img_size_b
    )
    test_loader = DataLoader(
        test_ds, batch_size=bs, shuffle=False, num_workers=0, collate_fn=_collate
    )

    model_mod = _load_module("model_base", BASE_IMPL / "model.py")
    bsd = base_ckpt["model"]
    cin0 = int(bsd["path_a.blocks.0.0.weight"].shape[1])
    if cin0 == 30:
        fe = "srm"
    elif cin0 == 5:
        fe = "legacy"
    else:
        fe = str(ba.get("front_end") or ba.get("front-end") or "srm")
        if fe not in ("legacy", "srm"):
            fe = "srm"
    srm_tlu_b = float(_a(ba, "srm_tlu", float, _a(ba, "srm-tlu", float, 3.0)))
    base_model = model_mod.TriplePathStegNet(
        dropout=_a(ba, "dropout", float, 0.45), front_end=fe, srm_tlu=srm_tlu_b
    ).to(device)
    base_model.eval()
    sample_x, _ = test_ds[0]
    with torch.no_grad():
        base_model(torch.zeros((2, *sample_x.shape), device=device))
    base_model.load_state_dict(base_ckpt["model"])
    base_threshold = float(base_ckpt.get("threshold", 0.5))
    base_metrics = _eval_binary_loader(base_model, test_loader, device, _forward_base, base_threshold)

    if str(OURS_IMPL) not in sys.path:
        sys.path.insert(0, str(OURS_IMPL))
    sys.modules.pop("config", None)
    our_cfg = _load_module("ocfg", OURS_IMPL / "config.py")
    sys.modules["config"] = our_cfg
    dm = _load_module("dm", OURS_IMPL / "dataset_multi.py")
    em = _load_module("em", OURS_IMPL / "model_efficient.py")

    oseed = _a(oa, "seed", int, 42)
    algs_s = _a(oa, "algorithms", str, "S-UNIWARD,WOW,HILL")
    algorithms = tuple(p.strip() for p in algs_s.split(",") if p.strip())
    stego_bpp = oa.get("stego_bpp") or oa.get("stego-bpp")
    bpps_arg = oa.get("bpps")
    if bpps_arg:
        bpp_dirs = []
        for p in str(bpps_arg).split(","):
            p = p.strip()
            if not p.endswith("bpp"):
                p = f"{float(p):g}bpp"
            bpp_dirs.append(p)
        bpp_dirs = tuple(bpp_dirs)
    elif stego_bpp not in (None, ""):
        bpp_dirs = (dm.bpp_to_dirname(float(stego_bpp)),)
    else:
        bpp_dirs = our_cfg.BPPS

    stems = dm.list_cover_stems(our_cfg.BOSS_COVER)
    tc, vc, ts, vs = dm.paper_splits(stems, seed=oseed)
    img_size_o = oa.get("img_size")
    if img_size_o is None:
        img_size_o = oa.get("img-size")
    if img_size_o in (None, "", 0, "0"):
        img_size_o = None
    else:
        img_size_o = int(img_size_o)
    our_test = dm.MultiAlgoBossDataset(
        vc, vs, our_cfg.BOSS_COVER, algorithms, bpp_dirs, img_size=img_size_o
    )
    our_test_loader = DataLoader(
        our_test, batch_size=min(_a(oa, "batch_size", int, _a(oa, "batch-size", int, 8)), 8), shuffle=False, num_workers=0, collate_fn=_collate
    )

    use_srm = "srm.weight" in ours_ckpt["model"]
    srm_tlu_o = float(_a(oa, "srm_tlu", float, _a(oa, "srm-tlu", float, 3.0)))
    ours_model = em.EfficientStegNet(
        dropout=_a(oa, "dropout", float, 0.35), use_srm=use_srm, srm_tlu=srm_tlu_o
    ).to(device)
    ours_model.load_state_dict(ours_ckpt["model"])
    ours_threshold = float(ours_ckpt.get("threshold", 0.5))
    ours_metrics = _eval_binary_loader(ours_model, our_test_loader, device, _forward_ours, ours_threshold)

    out = ensure_dirs(Path(args.out_dir))
    cmp = {
        "base_checkpoint": str(args.base_ckpt.resolve()),
        "ours_checkpoint": str(args.ours_ckpt.resolve()),
        "base_test_metrics": base_metrics,
        "ours_test_metrics": ours_metrics,
        "note_base_test_split": f"dataset={dataset} bpp={bpp} seed={seed} (base paper split)",
        "note_ours_test_split": f"BOSSbase algorithms={algorithms} bpps={bpp_dirs} seed={oseed}",
    }
    save_json(out["root"] / "comparison.json", cmp)

    lines = [
        "Checkpoint comparison (test sets rebuilt from each checkpoint's args)",
        f"Base ckpt:  {args.base_ckpt}",
        f"Ours ckpt:  {args.ours_ckpt}",
        "",
    ]
    keys = ("accuracy", "f1", "g_mean", "auc")
    for k in keys:
        b, o = base_metrics[k], ours_metrics[k]
        lines.append(f"  {k:12}  base={b:.6f}  ours={o:.6f}  delta={float(o) - float(b):+.6f}")
    text = "\n".join(lines) + "\n"
    (out["root"] / "comparison.txt").write_text(text, encoding="utf-8")
    print(text)

    plot_keys = []
    bar_vals = {}
    for k in keys:
        try:
            b, o = float(base_metrics[k]), float(ours_metrics[k])
            if np.isfinite(b) and np.isfinite(o):
                plot_keys.append(k)
                bar_vals[k] = [b, o]
        except (TypeError, ValueError):
            continue
    if plot_keys:
        bar_compare(
            ["base", "ours"],
            bar_vals,
            out["figures"] / "test_metrics_bar.png",
            title="Test metrics (from checkpoints)",
        )
    print(f"Wrote {out['root'] / 'comparison.json'} and figures/")


if __name__ == "__main__":
    main()
