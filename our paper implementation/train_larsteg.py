"""LA-RSteg-style training: EfficientNet-B0, checkpoints, val logging, figures."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config
from dataset_multi import MultiAlgoBossDataset, bpp_to_dirname, list_cover_stems, paper_splits
from losses import focal_loss


def classification_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    loss_type: str,
    focal_gamma: float,
    focal_alpha: float,
) -> torch.Tensor:
    if loss_type == "ce":
        return F.cross_entropy(logits, y)
    return focal_loss(logits, y, focal_gamma, alpha=focal_alpha)
from metrics import best_gmean_threshold, eval_binary, eval_with_threshold
from model_efficient import EfficientStegNet
from shared_train_utils import (
    CsvHistory,
    append_text_log,
    ensure_dirs,
    load_checkpoint,
    plot_ours_history,
    resolve_from_root,
    save_checkpoint,
    save_json,
)


def collate(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    return xs, ys


def make_balanced_loader(ds: MultiAlgoBossDataset, indices: list[int], batch_size: int, balanced: bool) -> DataLoader:
    subset = Subset(ds, indices)
    if not balanced:
        return DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    labels = np.array([ds.samples[i][1] for i in indices], dtype=np.int64)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = torch.as_tensor(1.0 / counts[labels], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return DataLoader(subset, batch_size=batch_size, sampler=sampler, num_workers=0, collate_fn=collate)


def pgd_noise(x: torch.Tensor, eps: float) -> torch.Tensor:
    if eps <= 0:
        return x
    return torch.clamp(x + eps * torch.sign(torch.randn_like(x)), 0.0, 1.0)


def parse_algorithms(s: str) -> tuple[str, ...]:
    parts = tuple(p.strip() for p in s.split(",") if p.strip())
    return parts if parts else config.ALGORITHMS


def parse_bpps(s: str | None, single_bpp: float | None) -> tuple[str, ...]:
    if s:
        dirs = []
        for p in s.split(","):
            p = p.strip()
            if not p.endswith("bpp"):
                p = f"{float(p):g}bpp"
            dirs.append(p)
        return tuple(dirs)
    if single_bpp is not None:
        return (bpp_to_dirname(single_bpp),)
    return config.BPPS


@torch.no_grad()
def eval_loss_and_metrics(
    model,
    loader,
    device,
    focal_gamma: float,
    focal_alpha: float,
    loss_type: str,
) -> tuple[float, dict]:
    if len(loader.dataset) == 0:
        return 0.0, {"accuracy": 0.0, "f1": 0.0, "g_mean": 0.0, "auc": float("nan")}
    model.eval()
    tot, n = 0.0, 0
    all_logits, all_y = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = classification_loss(logits, y, loss_type, focal_gamma, focal_alpha)
        tot += loss.item() * len(y)
        n += len(y)
        all_logits.append(logits.cpu())
        all_y.append(y.cpu())
    logits = torch.cat(all_logits, dim=0)
    y_true = torch.cat(all_y, dim=0).numpy()
    probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
    threshold, _ = best_gmean_threshold(y_true, probs)
    y_pred = (probs >= threshold).astype(np.int64)
    metrics = eval_with_threshold(y_true, probs, threshold)
    metrics["pred_pos_rate"] = float(y_pred.mean())
    metrics["prob_mean"] = float(probs.mean())
    return tot / max(1, n), metrics


def train_one_epoch(
    model,
    loader,
    opt,
    device,
    focal_gamma: float,
    focal_alpha: float,
    adv_eps: float,
    loss_type: str,
) -> float:
    model.train()
    tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if adv_eps > 0:
            x = pgd_noise(x, adv_eps)
        logits = model(x)
        loss = classification_loss(logits, y, loss_type, focal_gamma, focal_alpha)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += loss.item() * len(y)
        n += len(y)
    return tot / max(1, n)


def _efficientnet_srm_settings(args: argparse.Namespace, resume_ckpt: dict | None) -> tuple[bool, float]:
    """Rebuild architecture to match checkpoint (old ckpts have no SRM keys)."""
    if resume_ckpt is not None:
        sd = resume_ckpt["model"]
        if "srm.weight" in sd:
            oa = resume_ckpt.get("args") or {}
            tlu = float(oa.get("srm_tlu", oa.get("srm-tlu", 3.0)) or 3.0)
            return True, tlu
        return False, 3.0
    return (not args.no_srm), float(args.srm_tlu)


def stratified_train_val_idx(n_cover: int, n_total: int, val_frac: float, rng: np.random.Generator):
    cover_idx = np.arange(0, n_cover)
    stego_idx = np.arange(n_cover, n_total)
    rng.shuffle(cover_idx)
    rng.shuffle(stego_idx)
    nv_c = max(1, int(len(cover_idx) * val_frac)) if len(cover_idx) else 0
    nv_s = max(1, int(len(stego_idx) * val_frac)) if len(stego_idx) else 0
    val = np.concatenate([cover_idx[:nv_c], stego_idx[:nv_s]])
    train = np.concatenate([cover_idx[nv_c:], stego_idx[nv_s:]])
    return train.tolist(), val.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=config.SAFE_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--focal-gamma", type=float, default=0.08)
    ap.add_argument("--focal-alpha", type=float, default=0.5, help="Positive-class focal alpha. 0.5 is neutral.")
    ap.add_argument(
        "--loss-type",
        choices=("focal", "ce"),
        default="ce",
        help="Classifier loss; cross-entropy matches common pretrained CNN practice.",
    )
    ap.add_argument(
        "--no-srm",
        action="store_true",
        help="Disable SRM front-end (grayscale replicated to 3 channels only).",
    )
    ap.add_argument("--srm-tlu", type=float, default=3.0, help="TLU after SRM (0 = off).")
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--adv-eps", type=float, default=0.0)
    ap.add_argument("--limit-samples", type=int, default=0)
    ap.add_argument("--limit-val-samples", type=int, default=0)
    ap.add_argument("--algorithms", type=str, default="S-UNIWARD,WOW,HILL")
    ap.add_argument("--stego-bpp", type=float, default=None)
    ap.add_argument("--bpps", type=str, default=None)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Resize to H=W before the model (224 matches ImageNet-pretrained backbones). Use 0 for native PGM size.",
    )
    ap.add_argument("--no-balanced-batches", action="store_true", help="Disable weighted balanced training sampler.")
    ap.add_argument("--save-metrics", type=str, default="")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    if args.run_dir is None:
        args.run_dir = _ROOT / "runs" / f"ours_seed{args.seed}"
    else:
        args.run_dir = resolve_from_root(_ROOT, args.run_dir)
    args.resume = resolve_from_root(_ROOT, args.resume)
    if args.save_metrics:
        args.save_metrics = str(resolve_from_root(_ROOT, args.save_metrics))

    dirs = ensure_dirs(Path(args.run_dir))
    text_log = dirs["logs"] / "training_log.txt"
    csv_path = dirs["logs"] / "history_train_val.csv"
    fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_accuracy",
        "val_f1",
        "val_g_mean",
        "val_auc",
        "val_threshold",
        "val_pred_pos_rate",
        "val_prob_mean",
        "lr",
    ]
    history = CsvHistory(csv_path, fields)

    algorithms = parse_algorithms(args.algorithms)
    bpp_dirs = parse_bpps(args.bpps, args.stego_bpp)
    img_size = None if args.img_size == 0 else args.img_size

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resume_ckpt = None
    if args.resume and Path(args.resume).is_file():
        resume_ckpt = load_checkpoint(Path(args.resume), map_location=device)
        if resume_ckpt.get("kind") != "ours":
            raise SystemExit("Checkpoint kind must be 'ours'")
        torch.set_rng_state(resume_ckpt["torch_rng"])
        np.random.set_state(resume_ckpt["numpy_rng"])
    else:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    rng = np.random.default_rng(args.seed)
    stems = list_cover_stems(config.BOSS_COVER)
    tc, vc, ts, vs = paper_splits(stems, seed=args.seed)
    ds_kw = {"img_size": img_size}
    full_train = MultiAlgoBossDataset(tc, ts, config.BOSS_COVER, algorithms, bpp_dirs, **ds_kw)
    test_ds = MultiAlgoBossDataset(vc, vs, config.BOSS_COVER, algorithms, bpp_dirs, **ds_kw)

    start_epoch = 0
    train_idx: list[int] = []
    val_idx: list[int] = []

    if resume_ckpt is not None:
        train_idx = list(resume_ckpt["train_idx"])
        val_idx = list(resume_ckpt["val_idx"])
        start_epoch = int(
            resume_ckpt.get("completed_epochs", resume_ckpt.get("epoch", 0))
        )
        append_text_log(text_log, f"resume {args.resume} completed_epochs={start_epoch}")
    else:
        train_idx, val_idx = stratified_train_val_idx(
            full_train.n_cover, len(full_train), args.val_frac, rng
        )
        if args.limit_samples > 0 and args.limit_samples < len(train_idx):
            pick = rng.choice(len(train_idx), size=args.limit_samples, replace=False)
            train_idx = sorted(train_idx[int(i)] for i in pick)
        if args.limit_val_samples > 0 and args.limit_val_samples < len(val_idx):
            pick_v = rng.choice(len(val_idx), size=args.limit_val_samples, replace=False)
            val_idx = sorted(val_idx[int(i)] for i in pick_v)
        append_text_log(
            text_log,
            f"start algorithms={algorithms} bpps={bpp_dirs} train_n={len(train_idx)} val_n={len(val_idx)} device={device} "
            f"img_size={img_size} srm={not args.no_srm} loss_type={args.loss_type}",
        )

    train_loader = make_balanced_loader(
        full_train, train_idx, args.batch_size, balanced=not args.no_balanced_batches
    )
    val_loader = DataLoader(
        Subset(full_train, val_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    use_srm, srm_tlu = _efficientnet_srm_settings(args, resume_ckpt)
    model = EfficientStegNet(dropout=args.dropout, use_srm=use_srm, srm_tlu=srm_tlu).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.epochs), eta_min=1e-6
    )

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        opt.load_state_dict(resume_ckpt["optimizer"])
        if resume_ckpt.get("scheduler"):
            sched.load_state_dict(resume_ckpt["scheduler"])

    for ep in range(start_epoch, args.epochs):
        train_loss = train_one_epoch(
            model,
            train_loader,
            opt,
            device,
            args.focal_gamma,
            args.focal_alpha,
            args.adv_eps,
            args.loss_type,
        )
        sched.step()
        lr = sched.get_last_lr()[0]
        val_loss, vm = eval_loss_and_metrics(
            model, val_loader, device, args.focal_gamma, args.focal_alpha, args.loss_type
        )
        history.log(
            {
                "epoch": ep + 1,
                "train_loss": f"{train_loss:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "val_accuracy": f"{vm['accuracy']:.6f}",
                "val_f1": f"{vm['f1']:.6f}",
                "val_g_mean": f"{vm['g_mean']:.6f}",
                "val_auc": f"{vm['auc']:.6f}",
                "val_threshold": f"{vm['threshold']:.6f}",
                "val_pred_pos_rate": f"{vm['pred_pos_rate']:.6f}",
                "val_prob_mean": f"{vm['prob_mean']:.6f}",
                "lr": f"{lr:.8f}",
            }
        )
        append_text_log(
            text_log,
            f"epoch {ep+1}/{args.epochs} train={train_loss:.4f} val={val_loss:.4f} val_f1={vm['f1']:.4f} val_auc={vm['auc']:.4f} thr={vm['threshold']:.3f} pred_pos={vm['pred_pos_rate']:.3f} prob_mean={vm['prob_mean']:.3f}",
        )
        payload = {
            "kind": "ours",
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "completed_epochs": ep + 1,
            "threshold": float(vm["threshold"]),
            "train_idx": train_idx,
            "val_idx": val_idx,
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": np.random.get_state(),
        }
        save_checkpoint(dirs["checkpoints"] / f"checkpoint_epoch_{ep+1}.pt", payload)
        save_checkpoint(dirs["checkpoints"] / "checkpoint_latest.pt", payload)

    plot_ours_history(csv_path, dirs["figures"])
    append_text_log(text_log, f"figures -> {dirs['figures']}")

    _, final_val_metrics = eval_loss_and_metrics(
        model, val_loader, device, args.focal_gamma, args.focal_alpha, args.loss_type
    )

    @torch.no_grad()
    def evaluate_test(threshold: float):
        model.eval()
        ys, ps = [], []
        for x, y in test_loader:
            x = x.to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            ps.append(prob)
            ys.append(y.numpy())
        y_true = np.concatenate(ys)
        probs = np.concatenate(ps)
        return eval_with_threshold(y_true, probs, threshold)

    metrics = evaluate_test(final_val_metrics["threshold"])
    print(f"device={device} algorithms={algorithms} bpps={bpp_dirs}")
    print(metrics)

    save_json(
        dirs["logs"] / "test_metrics_final.json",
        {"metrics": metrics, "run_dir": str(dirs["root"].resolve())},
    )
    if args.save_metrics:
        save_json(
            Path(args.save_metrics),
            {
                "implementation": "our_paper_efficientnet_bossbase",
                "metrics": metrics,
                "algorithms": algorithms,
                "bpp_folders": bpp_dirs,
                "run_dir": str(dirs["root"].resolve()),
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            },
        )
        print(f"Wrote {Path(args.save_metrics).resolve()}")


if __name__ == "__main__":
    main()
