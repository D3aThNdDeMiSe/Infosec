"""
Train triple-path CNN with focal loss + active learning (Bohang et al., Sci Rep 2025).

Checkpoint / resume, CSV + text logs, figures under --run-dir.
"""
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
from dataset import CoverStegoDataset, build_train_test, predictive_entropy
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
from model import TriplePathStegNet
from shared_train_utils import (
    CsvHistory,
    append_text_log,
    ensure_dirs,
    load_checkpoint,
    plot_base_history,
    resolve_from_root,
    save_checkpoint,
    save_json,
)


def _collate(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    return xs, ys


def make_balanced_loader(
    ds: CoverStegoDataset,
    indices: list[int],
    batch_size: int,
    *,
    shuffle: bool,
    balanced: bool,
) -> DataLoader:
    subset = Subset(ds, indices)
    if not balanced:
        return DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            collate_fn=_collate,
        )

    labels = np.array([ds.samples[i][1] for i in indices], dtype=np.int64)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = torch.as_tensor(1.0 / counts[labels], dtype=torch.double)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return DataLoader(
        subset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        collate_fn=_collate,
    )


def warmup_lazy_model(model: nn.Module, device: torch.device, sample_shape: tuple[int, int, int]) -> None:
    """Initialize Lazy* modules. BatchNorm rejects batch_size==1 in training mode."""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros((2, *sample_shape), device=device))
    model.train(was_training)


@torch.no_grad()
def predict_logits(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_p, all_y = [], []
    for x, y in loader:
        x = x.to(device)
        logits, _, _ = model(x)
        prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        all_p.append(prob)
        all_y.append(y.numpy())
    return np.concatenate(all_y), np.concatenate(all_p)


@torch.no_grad()
def eval_loss_and_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    focal_gamma: float,
    focal_alpha: float,
    q_weight: float,
    loss_type: str,
) -> tuple[float, dict]:
    if len(loader.dataset) == 0:
        return 0.0, {"accuracy": 0.0, "f1": 0.0, "g_mean": 0.0, "auc": float("nan")}
    model.eval()
    tot = 0.0
    n = 0
    all_logits, all_y = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, q_logits, _ = model(x)
        loss_c = classification_loss(logits, y, loss_type, focal_gamma, focal_alpha)
        q_tgt = torch.zeros_like(q_logits)
        q_tgt[range(len(y)), y] = 1.0
        loss_q = nn.functional.mse_loss(torch.softmax(q_logits, dim=-1), q_tgt)
        loss = loss_c + q_weight * loss_q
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
    model: nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    focal_gamma: float,
    focal_alpha: float,
    q_weight: float,
    grad_clip: float,
    loss_type: str,
) -> float:
    model.train()
    tot = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, q_logits, _ = model(x)
        loss_c = classification_loss(logits, y, loss_type, focal_gamma, focal_alpha)
        q_tgt = torch.zeros_like(q_logits)
        q_tgt[range(len(y)), y] = 1.0
        loss_q = nn.functional.mse_loss(torch.softmax(q_logits, dim=-1), q_tgt)
        loss = loss_c + q_weight * loss_q
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        tot += loss.item() * len(y)
        n += len(y)
    return tot / max(1, n)


def stratified_val_holdout(
    pool: list[int],
    n_cover: int,
    val_frac: float,
    rng: np.random.Generator,
) -> tuple[list[int], list[int]]:
    pool_cover = [i for i in pool if i < n_cover]
    pool_stego = [i for i in pool if i >= n_cover]
    nv_c = max(1, int(len(pool_cover) * val_frac)) if pool_cover else 0
    nv_s = max(1, int(len(pool_stego) * val_frac)) if pool_stego else 0
    pc, ps = list(pool_cover), list(pool_stego)
    rng.shuffle(pc)
    rng.shuffle(ps)
    val = pc[:nv_c] + ps[:nv_s]
    vs = set(val)
    active = [i for i in pool if i not in vs]
    return val, active


def stratified_initial_labeled(
    active_pool: list[int],
    n_cover: int,
    fraction: float,
    rng: np.random.Generator,
) -> set[int]:
    cover = [i for i in active_pool if i < n_cover]
    stego = [i for i in active_pool if i >= n_cover]
    rng.shuffle(cover)
    rng.shuffle(stego)
    n_total = max(2, int(len(active_pool) * fraction))
    n_cover_pick = min(len(cover), max(1, n_total // 2))
    n_stego_pick = min(len(stego), max(1, n_total - n_cover_pick))
    labeled = set(cover[:n_cover_pick] + stego[:n_stego_pick])
    if len(labeled) < n_total:
        remaining = [i for i in active_pool if i not in labeled]
        rng.shuffle(remaining)
        labeled.update(remaining[: n_total - len(labeled)])
    return labeled


def resolve_front_end(args: argparse.Namespace, resume_ckpt: dict | None) -> tuple[str, float]:
    """Match architecture to checkpoint when resuming; old checkpoints = legacy 5-filter HPF."""
    if resume_ckpt is not None:
        ra = resume_ckpt.get("args") or {}
        if ra.get("legacy_hpf") in (True, "True", "true", 1, "1"):
            tlu = float(ra.get("srm_tlu", ra.get("srm-tlu", 3.0)) or 3.0)
            return "legacy", tlu
        fe = ra.get("front_end") or ra.get("front-end")
        if fe == "legacy":
            tlu = float(ra.get("srm_tlu", ra.get("srm-tlu", 3.0)) or 3.0)
            return "legacy", tlu
        if fe == "srm":
            tlu = float(ra.get("srm_tlu", ra.get("srm-tlu", 3.0)) or 3.0)
            return "srm", tlu
        return "legacy", float(ra.get("srm_tlu", 3.0) or 3.0)
    tlu = float(getattr(args, "srm_tlu", 3.0))
    return ("legacy" if getattr(args, "legacy_hpf", False) else "srm"), tlu


def build_payload(
    model,
    optimizer,
    scheduler,
    args_ns,
    *,
    al_round: int,
    epoch_in_round: int,
    labeled: set[int],
    unlabeled: set[int],
    pool: list[int],
    val_holdout: list[int],
    global_step: int,
    threshold: float,
) -> dict:
    return {
        "kind": "base",
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args_ns).items()},
        "al_round": al_round,
        "epoch_in_round": epoch_in_round,
        "labeled": sorted(labeled),
        "unlabeled": sorted(unlabeled),
        "pool": list(pool),
        "val_holdout": sorted(val_holdout),
        "global_step": global_step,
        "threshold": float(threshold),
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["boss", "bows"], default="boss")
    ap.add_argument("--bpp", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--al-rounds", type=int, default=8)
    ap.add_argument("--epochs-per-round", type=int, default=8)
    ap.add_argument("--initial-label-frac", type=float, default=0.10)
    ap.add_argument("--query-per-round", type=int, default=800)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=config.SAFE_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=config.ADAM_LR)
    ap.add_argument("--focal-gamma", type=float, default=config.PAPER_FOCAL_GAMMA)
    ap.add_argument("--focal-alpha", type=float, default=0.5, help="Positive-class focal alpha. 0.5 is neutral.")
    ap.add_argument(
        "--loss-type",
        choices=("focal", "ce"),
        default="ce",
        help="Classifier loss. Cross-entropy often trains more easily than focal on hard stego.",
    )
    ap.add_argument(
        "--legacy-hpf",
        action="store_true",
        help="Use original 5 high-pass filters instead of 30 SRM filters (old checkpoints).",
    )
    ap.add_argument("--srm-tlu", type=float, default=3.0, help="TLU threshold after SRM (0 = off).")
    ap.add_argument("--dropout", type=float, default=config.PAPER_DROPOUT)
    ap.add_argument("--q-weight", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Resize inputs to H=W (e.g. 224 like many Kaggle/ImageNet notebooks). Default: native PGM size.",
    )
    ap.add_argument("--no-balanced-batches", action="store_true", help="Disable weighted balanced training sampler.")
    ap.add_argument("--eval-each-round", action="store_true")
    ap.add_argument("--save-metrics", type=str, default="")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    if args.run_dir is None:
        args.run_dir = _ROOT / "runs" / f"base_{args.dataset}_bpp{args.bpp}_seed{args.seed}"
    else:
        args.run_dir = resolve_from_root(_ROOT, args.run_dir)
    args.resume = resolve_from_root(_ROOT, args.resume)
    if args.save_metrics:
        args.save_metrics = str(resolve_from_root(_ROOT, args.save_metrics))
    dirs = ensure_dirs(Path(args.run_dir))
    text_log = dirs["logs"] / "training_log.txt"
    csv_path = dirs["logs"] / "history_train_val.csv"
    fields = [
        "global_step",
        "al_round",
        "epoch_in_round",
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
        "n_labeled",
    ]
    history = CsvHistory(csv_path, fields)

    if args.dataset == "boss":
        cover_dir = config.BOSS_COVER
        stego_dir = config.BOSS_STEGO_SUNI / f"{args.bpp}bpp" / "stego"
    else:
        cover_dir = config.BOWS_COVER
        stego_dir = config.BOWS_STEGO_SUNI / f"{args.bpp}bpp" / "stego"

    if not stego_dir.is_dir():
        raise SystemExit(f"Stego directory not found: {stego_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resume_ckpt: dict | None = None
    if args.resume and Path(args.resume).is_file():
        resume_ckpt = load_checkpoint(Path(args.resume), map_location=device)
        if resume_ckpt.get("kind") != "base":
            raise SystemExit("Checkpoint kind must be 'base'")
        torch.set_rng_state(resume_ckpt["torch_rng"])
        np.random.set_state(resume_ckpt["numpy_rng"])
    else:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    rng = np.random.default_rng(args.seed)
    full_train, test_ds = build_train_test(
        cover_dir, stego_dir, seed=args.seed, img_size=args.img_size
    )
    n_all = len(full_train)

    global_step = 0
    start_round = 0
    epoch_in_round_start = 0

    if resume_ckpt is not None:
        pool = list(resume_ckpt["pool"])
        val_holdout = list(resume_ckpt["val_holdout"])
        labeled = set(resume_ckpt["labeled"])
        unlabeled = set(resume_ckpt["unlabeled"])
        start_round = int(resume_ckpt["al_round"])
        epoch_in_round_start = int(resume_ckpt["epoch_in_round"])
        global_step = int(resume_ckpt.get("global_step", 0))
        append_text_log(
            text_log,
            f"resume {args.resume} round={start_round} epoch_in_round={epoch_in_round_start} step={global_step}",
        )
    else:
        if args.limit_train > 0 and args.limit_train < n_all:
            pool: list[int] = sorted(rng.choice(n_all, size=args.limit_train, replace=False).tolist())
        else:
            pool = list(range(n_all))
        val_holdout, active_pool = stratified_val_holdout(pool, full_train.n_cover, args.val_frac, rng)
        labeled = stratified_initial_labeled(active_pool, full_train.n_cover, args.initial_label_frac, rng)
        unlabeled = set(active_pool) - labeled
        append_text_log(
            text_log,
            f"start dataset={args.dataset} bpp={args.bpp} pool={len(pool)} active={len(active_pool)} val={len(val_holdout)} device={device} "
            f"front_end={'legacy' if args.legacy_hpf else 'srm'} loss_type={args.loss_type}",
        )

    fe, tlu = resolve_front_end(args, resume_ckpt)
    args.front_end = fe
    args.srm_tlu = tlu
    model = TriplePathStegNet(dropout=args.dropout, front_end=fe, srm_tlu=tlu).to(device)
    sample_x, _ = full_train[0]
    warmup_lazy_model(model, device, tuple(sample_x.shape))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        opt.load_state_dict(resume_ckpt["optimizer"])

    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        Subset(full_train, sorted(val_holdout)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate,
    )

    rnd = start_round
    while rnd < args.al_rounds:
        # Start each AL round from the configured base LR.
        # Without this reset, later rounds can inherit an almost-zero LR.
        resumed_mid_round = resume_ckpt is not None and rnd == start_round and epoch_in_round_start > 0
        if not resumed_mid_round:
            for g in opt.param_groups:
                g["lr"] = args.lr
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.epochs_per_round), eta_min=args.min_lr
        )
        if resume_ckpt is not None and rnd == start_round and epoch_in_round_start > 0:
            if resume_ckpt.get("scheduler") is not None:
                sched.load_state_dict(resume_ckpt["scheduler"])
            resume_ckpt = None

        e0 = epoch_in_round_start if rnd == start_round else 0
        ep_bar = tqdm(
            range(e0, args.epochs_per_round),
            desc=f"AL round {rnd+1}/{args.al_rounds}",
            leave=True,
        )
        for e in ep_bar:
            loader = make_balanced_loader(
                full_train,
                sorted(labeled),
                args.batch_size,
                shuffle=True,
                balanced=not args.no_balanced_batches,
            )
            train_loss = train_one_epoch(
                model,
                loader,
                opt,
                device,
                args.focal_gamma,
                args.focal_alpha,
                args.q_weight,
                args.grad_clip,
                args.loss_type,
            )
            sched.step()
            lr = sched.get_last_lr()[0]
            val_loss, vm = eval_loss_and_metrics(
                model,
                val_loader,
                device,
                args.focal_gamma,
                args.focal_alpha,
                args.q_weight,
                args.loss_type,
            )
            global_step += 1
            history.log(
                {
                    "global_step": global_step,
                    "al_round": rnd + 1,
                    "epoch_in_round": e + 1,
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
                    "n_labeled": len(labeled),
                }
            )
            append_text_log(
                text_log,
                f"r{rnd+1} e{e+1} train={train_loss:.4f} val={val_loss:.4f} val_f1={vm['f1']:.4f} val_auc={vm['auc']:.4f} thr={vm['threshold']:.3f} pred_pos={vm['pred_pos_rate']:.3f} prob_mean={vm['prob_mean']:.3f} n_lab={len(labeled)}",
            )
            payload = build_payload(
                model,
                opt,
                sched,
                args,
                al_round=rnd,
                epoch_in_round=e + 1,
                labeled=labeled,
                unlabeled=unlabeled,
                pool=pool,
                val_holdout=val_holdout,
                global_step=global_step,
                threshold=vm["threshold"],
            )
            save_checkpoint(dirs["checkpoints"] / f"checkpoint_r{rnd+1}_e{e+1}.pt", payload)
            save_checkpoint(dirs["checkpoints"] / "checkpoint_latest.pt", payload)
            ep_bar.set_postfix(train=f"{train_loss:.3f}", vf1=f"{vm['f1']:.3f}", vauc=f"{vm['auc']:.3f}", vpos=f"{vm['pred_pos_rate']:.2f}")

        epoch_in_round_start = 0

        if args.eval_each_round:
            y_true, probs = predict_logits(model, test_loader, device)
            y_pred = (probs >= 0.5).astype(np.int64)
            m = eval_binary(y_true, y_pred, probs)
            append_text_log(
                text_log,
                f"end round {rnd+1} TEST f1={m['f1']:.4f} acc={m['accuracy']:.4f}",
            )

        if not unlabeled:
            append_text_log(text_log, "unlabeled exhausted; stop AL")
            break

        u_sorted = sorted(unlabeled)
        chunk = Subset(full_train, u_sorted)
        loader_u = DataLoader(
            chunk, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=_collate
        )
        model.eval()
        scores: list[float] = []
        with torch.no_grad():
            for x, _ in loader_u:
                x = x.to(device)
                logits, _, _ = model(x)
                scores.extend(predictive_entropy(logits).cpu().numpy().tolist())
        scores = np.array(scores)
        k = min(args.query_per_round, len(scores))
        pick_local = np.argsort(-scores)[:k]
        for j in pick_local:
            labeled.add(u_sorted[int(j)])
            unlabeled.discard(u_sorted[int(j)])
        append_text_log(text_log, f"AL +{k} labeled (total {len(labeled)})")

        rnd += 1

    plot_base_history(csv_path, dirs["figures"])
    append_text_log(text_log, f"figures -> {dirs['figures']}")

    _, final_val_metrics = eval_loss_and_metrics(
        model,
        val_loader,
        device,
        args.focal_gamma,
        args.focal_alpha,
        args.q_weight,
        args.loss_type,
    )
    y_true, probs = predict_logits(model, test_loader, device)
    metrics = eval_with_threshold(y_true, probs, final_val_metrics["threshold"])
    print(f"dataset={args.dataset} bpp={args.bpp} device={device}")
    print(metrics)

    save_json(dirs["logs"] / "test_metrics_final.json", {"metrics": metrics, "run_dir": str(dirs["root"].resolve())})
    if args.save_metrics:
        out = Path(args.save_metrics)
        save_json(
            out,
            {
                "implementation": "base_paper_triple_cnn_al",
                "metrics": metrics,
                "train_labeled_final": len(labeled),
                "run_dir": str(dirs["root"].resolve()),
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            },
        )
        print(f"Wrote {out.resolve()}")


if __name__ == "__main__":
    main()
