"""Shared checkpointing, CSV/text history, and plotting for base + our trainers."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def ensure_dirs(run_dir: Path) -> dict[str, Path]:
    run_dir = Path(run_dir)
    sub = {
        "root": run_dir,
        "checkpoints": run_dir / "checkpoints",
        "figures": run_dir / "figures",
        "logs": run_dir / "logs",
    }
    for p in sub.values():
        p.mkdir(parents=True, exist_ok=True)
    return sub


def resolve_from_root(project_root: Path, p: Path | str | None) -> Path | None:
    """Resolve user-provided paths relative to project root, not cwd."""
    if p is None:
        return None
    path = Path(p)
    if path.is_absolute():
        return path
    return Path(project_root) / path


def append_text_log(log_path: Path, line: str) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"[{ts}] {line}\n")


class CsvHistory:
    def __init__(self, csv_path: Path, fieldnames: list[str]) -> None:
        self.path = Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        self._write_header = not self.path.is_file()

    def log(self, row: dict[str, Any]) -> None:
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
            if self._write_header:
                w.writeheader()
                self._write_header = False
            w.writerow(row)


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: Path, map_location=None) -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def plot_base_history(csv_path: Path, out_dir: Path) -> None:
    """Expect columns including al_round, epoch_in_round, train_loss, val_loss, val_f1, val_accuracy."""
    csv_path, out_dir = Path(csv_path), Path(out_dir)
    if not csv_path.is_file():
        return
    rows = []
    with csv_path.open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    if not rows:
        return

    def gf(key, default=0.0):
        out = []
        for row in rows:
            try:
                v = row.get(key, "")
                out.append(float(v) if v not in ("", None) else default)
            except (TypeError, ValueError):
                out.append(default)
        return out

    steps = list(range(1, len(rows) + 1))
    train_loss = gf("train_loss")
    val_loss = gf("val_loss")
    val_f1 = gf("val_f1")
    val_acc = gf("val_accuracy")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, train_loss, label="train_loss")
    ax.plot(steps, val_loss, label="val_loss")
    ax.set_xlabel("step (epoch within full AL schedule)")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "loss_train_val.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, val_f1, label="val_f1")
    ax.plot(steps, val_acc, label="val_accuracy")
    ax.set_xlabel("step")
    ax.set_ylabel("metric")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "val_metrics.png", dpi=150)
    plt.close(fig)


def plot_ours_history(csv_path: Path, out_dir: Path) -> None:
    plot_base_history(csv_path, out_dir)


def bar_compare(
    names: list[str],
    metrics: dict[str, list[float]],
    out_path: Path,
    title: str = "Test metrics (from checkpoints)",
) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(metrics.keys())
    x = np.arange(len(keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, name in enumerate(names):
        vals = [metrics[k][i] for k in keys]
        ax.bar(x + (i - 0.5 * (len(names) - 1)) * width, vals, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.legend()
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
