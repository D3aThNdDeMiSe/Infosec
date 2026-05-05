# LA-RSteg (Our Paper) — lightweight multi-algorithm steganalysis

Implements a **reduced** version of *Enhancing Image Steganalysis through Lightweight Active Learning with Adversarial Robustness and Cross-Domain Generalization*:

- **Backbone**: EfficientNet-B0 (ImageNet weights), grayscale input repeated to 3 channels.
- **Training data**: BOSSbase 1.01 **covers** + **stego** from multiple algorithms (S-UNIWARD, WOW, HILL) at available bpp folders (`0.2bpp`, `0.4bpp`).
- **Optional defense**: one-step PGD-style noise during training (`--adv-eps`).
- **Metrics**: accuracy, F1, G-mean, AUC (same as base pipeline).

This is **not** the full LA-RSteg spec (pruned backbone, SE blocks, SRM-init first layer, curriculum 30→50%, multi-objective DE, ALASKA v2). It is a working **course implementation** you can extend and cite as a simplified system.

## Setup

```bash
pip install -r requirements.txt
```

All relative output paths (e.g. `--run-dir runs/...`) are resolved from the
**project root** (parent of this folder), not from the current shell directory.

## Run (BOSSbase, multi-algorithm)

```bash
python train_larsteg.py --epochs 15 --batch-size 8 --adv-eps 0.0
```

**Match the baseline paper setting** (S-UNIWARD only, one bpp — for fair tables vs `base paper implementation`):

```bash
python train_larsteg.py --epochs 12 --algorithms S-UNIWARD --stego-bpp 0.4 --adv-eps 0 --save-metrics ../results/ours_boss_suniward.json
```

## One-shot relative results (project root)

```bash
cd ..
python compare_relative.py
```

Writes JSON metrics under `results/` and prints baseline vs ours. Increase `--ours-epochs` / `--base-al-rounds` if you have more GPU time.
