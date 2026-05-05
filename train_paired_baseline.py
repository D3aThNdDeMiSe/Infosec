"""SRNet-style paired-batch baseline (fast external-inspired pivot).

Key idea from external SRNet reproductions: each mini-batch contains cover/stego
pairs with the same stem, which stabilizes optimization for weak stego signals.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from shared_train_utils import CsvHistory, append_text_log, ensure_dirs, save_json


class PairedStemDataset(Dataset):
    def __init__(
        self,
        cover_dir: Path,
        stego_dir: Path,
        stems: list[str],
        img_size: int = 224,
    ) -> None:
        self.cover_dir = Path(cover_dir)
        self.stego_dir = Path(stego_dir)
        self.stems = stems
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.stems)

    def _load(self, path: Path) -> torch.Tensor:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("L")
            if self.img_size > 0:
                im = im.resize((self.img_size, self.img_size), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.stems[idx]
        c = self._load(self.cover_dir / f"{s}.pgm")
        t = self._load(self.stego_dir / f"{s}.pgm")
        return c, t


def paired_collate(batch):
    covers = torch.stack([b[0] for b in batch], dim=0)
    stegos = torch.stack([b[1] for b in batch], dim=0)
    x = torch.cat([covers, stegos], dim=0)
    y = torch.cat(
        [
            torch.zeros(covers.size(0), dtype=torch.long),
            torch.ones(stegos.size(0), dtype=torch.long),
        ],
        dim=0,
    )
    return x, y


def stem_split(stems: list[str], seed: int, train: float = 0.7, val: float = 0.15):
    rng = np.random.default_rng(seed)
    arr = np.array(stems)
    p = rng.permutation(len(arr))
    n_tr = int(len(arr) * train)
    n_va = int(len(arr) * val)
    tr = arr[p[:n_tr]].tolist()
    va = arr[p[n_tr : n_tr + n_va]].tolist()
    te = arr[p[n_tr + n_va :]].tolist()
    return tr, va, te


@torch.no_grad()
def eval_auc(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    ce = nn.CrossEntropyLoss()
    tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = ce(logits, y)
        tot += loss.item() * len(y)
        n += len(y)
        p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        ys.append(y.cpu().numpy())
        ps.append(p)
    y_true = np.concatenate(ys)
    probs = np.concatenate(ps)
    try:
        auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auc = float("nan")
    return tot / max(1, n), auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8, help="pair-batch size (effective x2 images)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--limit-stems", type=int, default=0)
    ap.add_argument("--run-dir", type=Path, default=Path("runs/paired_baseline"))
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    data = root / "data"
    cover = data / "BOSSbase-1.01" / "cover"
    stego = data / "BOSSbase-1.01" / "stego" / "S-UNIWARD" / "0.4bpp" / "stego"
    if not cover.is_dir() or not stego.is_dir():
        raise SystemExit("Expected BOSS cover and S-UNIWARD 0.4 stego folders.")

    cstems = {p.stem for p in cover.glob("*.pgm")}
    sstems = {p.stem for p in stego.glob("*.pgm")}
    stems = sorted(cstems & sstems, key=lambda s: int(s))
    if args.limit_stems > 0:
        stems = stems[: args.limit_stems]
    tr, va, te = stem_split(stems, args.seed)

    dirs = ensure_dirs((root / args.run_dir).resolve())
    log = dirs["logs"] / "training_log.txt"
    csv = dirs["logs"] / "history_train_val.csv"
    history = CsvHistory(csv, ["epoch", "train_loss", "val_loss", "val_auc", "lr"])
    append_text_log(log, f"start stems={len(stems)} train={len(tr)} val={len(va)} test={len(te)}")

    tr_ds = PairedStemDataset(cover, stego, tr, img_size=args.img_size)
    va_ds = PairedStemDataset(cover, stego, va, img_size=args.img_size)
    te_ds = PairedStemDataset(cover, stego, te, img_size=args.img_size)
    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=paired_collate)
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=paired_collate)
    te_ld = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=paired_collate)

    # reuse existing model class
    import sys

    sys.path.insert(0, str((root / "our paper implementation").resolve()))
    from model_efficient import EfficientStegNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = EfficientStegNet(dropout=0.3, use_srm=True, srm_tlu=3.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=1e-6)
    ce = nn.CrossEntropyLoss()

    best_val = -1.0
    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in tqdm(tr_ld, desc=f"ep {ep+1}/{args.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = ce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        tr_loss = tot / max(1, n)
        va_loss, va_auc = eval_auc(model, va_ld, device)
        history.log(
            {
                "epoch": ep + 1,
                "train_loss": f"{tr_loss:.6f}",
                "val_loss": f"{va_loss:.6f}",
                "val_auc": f"{va_auc:.6f}",
                "lr": f"{sched.get_last_lr()[0]:.8f}",
            }
        )
        append_text_log(log, f"epoch {ep+1}/{args.epochs} train={tr_loss:.4f} val={va_loss:.4f} val_auc={va_auc:.4f}")
        if va_auc > best_val:
            best_val = va_auc
            torch.save({"model": model.state_dict(), "best_val_auc": best_val}, dirs["checkpoints"] / "best.pt")

    ck = torch.load(dirs["checkpoints"] / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    te_loss, te_auc = eval_auc(model, te_ld, device)
    append_text_log(log, f"test loss={te_loss:.4f} auc={te_auc:.4f}")
    save_json(dirs["logs"] / "test_metrics_final.json", {"metrics": {"loss": te_loss, "auc": te_auc}})
    print({"test_loss": te_loss, "test_auc": te_auc, "best_val_auc": best_val})


if __name__ == "__main__":
    main()

