"""Train cloned external SRNet with robust stem pairing."""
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


class BinaryStemDataset(Dataset):
    def __init__(self, cover_dir: Path, stego_dir: Path, stems: list[str], img_size: int = 256):
        self.samples: list[tuple[Path, int]] = []
        for s in stems:
            self.samples.append((cover_dir / f"{s}.pgm", 0))
            self.samples.append((stego_dir / f"{s}.pgm", 1))
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        from PIL import Image

        p, y = self.samples[idx]
        with Image.open(p) as im:
            im = im.convert("L")
            if self.img_size > 0:
                im = im.resize((self.img_size, self.img_size), Image.BILINEAR)
            x = np.asarray(im, dtype=np.float32) / 255.0
        x = torch.from_numpy(x).unsqueeze(0)
        return x, torch.tensor(y, dtype=torch.long)


def split_stems(stems: list[str], seed: int):
    rng = np.random.default_rng(seed)
    arr = np.array(stems)
    p = rng.permutation(len(arr))
    n_tr = int(0.7 * len(arr))
    n_va = int(0.15 * len(arr))
    return (
        arr[p[:n_tr]].tolist(),
        arr[p[n_tr : n_tr + n_va]].tolist(),
        arr[p[n_tr + n_va :]].tolist(),
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    ys, ps = [], []
    loss_fn = nn.NLLLoss()
    tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = loss_fn(out, y)
        tot += loss.item() * len(y)
        n += len(y)
        probs = torch.exp(out[:, 1]).cpu().numpy()
        ys.append(y.cpu().numpy())
        ps.append(probs)
    y_true = np.concatenate(ys)
    prob = np.concatenate(ps)
    auc = float(roc_auc_score(y_true, prob))
    return tot / max(1, n), auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--limit-stems", type=int, default=0)
    ap.add_argument("--run-dir", type=Path, default=Path("runs/external_srnet"))
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    cover = root / "data" / "BOSSbase-1.01" / "cover"
    stego = root / "data" / "BOSSbase-1.01" / "stego" / "S-UNIWARD" / "0.4bpp" / "stego"
    stems = sorted({p.stem for p in cover.glob("*.pgm")} & {p.stem for p in stego.glob("*.pgm")}, key=lambda s: int(s))
    if args.limit_stems > 0:
        stems = stems[: args.limit_stems]
    tr, va, te = split_stems(stems, args.seed)

    out = ensure_dirs((root / args.run_dir).resolve())
    log = out["logs"] / "training_log.txt"
    hist = CsvHistory(out["logs"] / "history_train_val.csv", ["epoch", "train_loss", "val_loss", "val_auc", "lr"])
    append_text_log(log, f"start stems={len(stems)} train={len(tr)} val={len(va)} test={len(te)}")

    tr_ld = DataLoader(BinaryStemDataset(cover, stego, tr, args.img_size), batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_ld = DataLoader(BinaryStemDataset(cover, stego, va, args.img_size), batch_size=args.batch_size, shuffle=False, num_workers=0)
    te_ld = DataLoader(BinaryStemDataset(cover, stego, te, args.img_size), batch_size=args.batch_size, shuffle=False, num_workers=0)

    import sys

    sys.path.insert(0, str((root / "external_srnet").resolve()))
    from model.model import Srnet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = Srnet().to(device)
    opt = torch.optim.Adamax(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=0.0)
    loss_fn = nn.NLLLoss()
    best_auc = -1.0

    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in tqdm(tr_ld, desc=f"ep {ep+1}/{args.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            outp = model(x)
            loss = loss_fn(outp, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        tr_loss = tot / max(1, n)
        va_loss, va_auc = evaluate(model, va_ld, device)
        lr = opt.param_groups[0]["lr"]
        hist.log(
            {
                "epoch": ep + 1,
                "train_loss": f"{tr_loss:.6f}",
                "val_loss": f"{va_loss:.6f}",
                "val_auc": f"{va_auc:.6f}",
                "lr": f"{lr:.8f}",
            }
        )
        append_text_log(log, f"epoch {ep+1}/{args.epochs} train={tr_loss:.4f} val={va_loss:.4f} val_auc={va_auc:.4f}")
        if va_auc > best_auc:
            best_auc = va_auc
            torch.save({"model": model.state_dict(), "best_val_auc": best_auc}, out["checkpoints"] / "best.pt")

    best = torch.load(out["checkpoints"] / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    te_loss, te_auc = evaluate(model, te_ld, device)
    append_text_log(log, f"test loss={te_loss:.4f} auc={te_auc:.4f}")
    save_json(out["logs"] / "test_metrics_final.json", {"metrics": {"loss": te_loss, "auc": te_auc}})
    print({"test_loss": te_loss, "test_auc": te_auc, "best_val_auc": best_auc})


if __name__ == "__main__":
    main()

