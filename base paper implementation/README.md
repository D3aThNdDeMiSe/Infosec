# Base paper implementation (Bohang et al., *Scientific Reports* 2025)

This folder implements the **triple-path CNN**, **focal loss**, **paper train/test split** (60/40 cover, 70/30 stego), and **entropy-based active learning** on your local BOSSbase 1.01 / BOWS-2 PGM data.

## Not in this codebase (full paper complexity)

- Full **off-policy PPO** for the Q-network (paper uses `stable-baselines` + custom surrogate).
- **Differential evolution** over 100 hyperparameter trials per generation (use `config.py` defaults / Table 2 instead).
- **324 epochs** per configuration — use more `--epochs-per-round` and `--al-rounds` if you have a GPU.

See `DATASET_VERIFICATION.md` for Kaggle vs. paper payload coverage.

## Setup

```bash
cd "base paper implementation"
pip install -r requirements.txt
```

All relative output paths (e.g. `--run-dir runs/...`) are resolved from the
**project root** (parent of this folder), not from the current shell directory.

## Train

BOSSbase (S-UNIWARD **0.4 bpp** in your tree):

```bash
python train.py --dataset boss --bpp 0.4
```

BOWS-2 (S-UNIWARD **0.2 bpp** in your tree):

```bash
python train.py --dataset bows --bpp 0.2
```

Quick debug (small pool):

```bash
python train.py --dataset boss --bpp 0.4 --limit-train 2000 --al-rounds 3 --epochs-per-round 2 --query-per-round 200
```

Training uses **AdamW**, **gradient clipping**, and a **cosine LR schedule restarted every active-learning round** so each time the labeled pool grows you get a new decay curve instead of one long flat phase.

- `--eval-each-round` — print test F1/accuracy after each round to confirm metrics move (not for model selection).
- `--min-lr`, `--weight-decay`, `--grad-clip` — tune if loss plateaus early.

## Outputs

The script prints **accuracy, F1, G-mean, AUC** on the held-out test split. Compare F1 to the paper’s ~93% / ~92% only after long training and with the full RL + DE stack; this repo is a faithful **core** implementation for coursework and extension.

Add **`--save-metrics path.json`** to export numbers for your article.

## Relative comparison vs your paper

From the **project root** (parent of this folder):

```bash
python compare_relative.py
```

Trains this baseline then the EfficientNet run on **matched** BOSSbase S-UNIWARD (same bpp, same split seed) and saves JSON under `results/`.
