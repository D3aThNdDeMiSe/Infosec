# Training, logs, checkpoints, comparison

Install deps in **both** code folders (`pip install -r requirements.txt`).  
Shared helpers live in `shared_train_utils.py` (project root).

Both trainers default to **batch size 8** for consumer GPUs. If CUDA still reports OOM, add `--batch-size 4` to the same command. The base paper's reported batch size (68) is kept in config for reference but is not the safe default.

## Base paper (`base paper implementation/`)

**Fresh run** (outputs under `runs/base_boss_bpp0.4_seed42/` by default):

```powershell
cd "d:\Assignments & Projects\Infosec\Project"
python "base paper implementation\train.py" --dataset boss --bpp 0.4 --seed 42 --run-dir "runs\base_boss_s42"
```

**Resume** (continues AL round / epoch from `checkpoint_latest.pt`):

```powershell
python "base paper implementation\train.py" --dataset boss --bpp 0.4 --seed 42 --run-dir "runs\base_boss_s42" --resume "runs\base_boss_s42\checkpoints\checkpoint_latest.pt"
```

Use the **same** `--run-dir` and data flags as the original run.

### What gets saved (`--run-dir`)

| Path | Content |
|------|--------|
| `logs/history_train_val.csv` | Every epoch: train/val loss, val accuracy, F1, G-mean, AUC, LR, `n_labeled` |
| `logs/training_log.txt` | Timestamped lines (append-only) |
| `logs/test_metrics_final.json` | Final **test** metrics after training |
| `checkpoints/checkpoint_latest.pt` | Model + optimizer + scheduler + AL state for resume |
| `checkpoints/checkpoint_r{R}_e{E}.pt` | Snapshot after each epoch |
| `figures/loss_train_val.png`, `val_metrics.png` | Plots from CSV (regenerated at end) |

Validation = stratified holdout from the train **pool** (not the official test set). Test metrics = held-out **test** split from the paper’s 60/40 · 70/30 protocol.

---

## Our paper (`our paper implementation/`)

**Fresh run** (matched S-UNIWARD + bpp for fair tables):

```powershell
python "our paper implementation\train_larsteg.py" --seed 42 --epochs 12 --algorithms S-UNIWARD --stego-bpp 0.4 --adv-eps 0 --run-dir "runs\ours_s42_suni_04"
```

**Resume**:

```powershell
python "our paper implementation\train_larsteg.py" --seed 42 --epochs 12 --algorithms S-UNIWARD --stego-bpp 0.4 --run-dir "runs\ours_s42_suni_04" --resume "runs\ours_s42_suni_04\checkpoints\checkpoint_latest.pt"
```

### What gets saved

| Path | Content |
|------|--------|
| `logs/history_train_val.csv` | Per epoch: train/val loss, val metrics, LR |
| `logs/training_log.txt` | Timestamped lines |
| `logs/test_metrics_final.json` | Final test metrics |
| `checkpoints/checkpoint_latest.pt` | Full resume state (`completed_epochs`, train/val indices, RNG) |
| `checkpoints/checkpoint_epoch_{N}.pt` | Per-epoch snapshots |
| `figures/loss_train_val.png`, `val_metrics.png` | From CSV |

---

## Compare checkpoints (project root)

Rebuilds the **test** loader from args stored in each checkpoint, evaluates both models, writes text + JSON + bar chart.

```powershell
cd "d:\Assignments & Projects\Infosec\Project"
python compare_checkpoints.py --base-ckpt "runs\base_boss_s42\checkpoints\checkpoint_latest.pt" --ours-ckpt "runs\ours_s42_suni_04\checkpoints\checkpoint_latest.pt" --out-dir "results\compare_1"
```

For a **direct** test-set comparison, use the **same `--seed`**, and for ours use **`--algorithms S-UNIWARD --stego-bpp`** matching the base **`--bpp`**.
