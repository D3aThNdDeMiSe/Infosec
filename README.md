# Steganalysis Benchmark and Reproduction Suite

This repository is a reproducible image steganalysis framework focused on
cover-vs-stego detection under realistic training constraints. It contains:

- A baseline reproduction of a prior paper pipeline (active-learning style).
- An improved EfficientNet/SRM-based implementation inspired by LA-RSteg.
- Additional SRNet-style external baselines for stronger comparisons.
- End-to-end tooling for dataset layout checks, training, resume-safe checkpoints,
  metrics logging, and run-to-run checkpoint comparisons.

The project is organized for research-grade iteration: you can rerun experiments
with consistent splits, export artifacts for reports, and compare model families
on matched test settings.

## Project Highlights

- **Reproducible Training Pipelines**: deterministic seeding, structured run dirs,
  per-epoch CSV logging, and checkpoint resume support.
- **Multiple Model Families**: baseline paper model, EfficientNet-based model,
  paired-batch baseline, and external SRNet wrapper.
- **Stego Algorithm Flexibility**: S-UNIWARD default, plus multi-algorithm support
  (`S-UNIWARD`, `WOW`, `HILL`) in the improved pipeline.
- **Evaluation Utilities**: unified test metrics export (`json/txt`) and visual
  comparisons through generated plots and confusion matrices.

## Repository Layout

- `base paper implementation/`: baseline architecture, losses, datasets, and trainer.
- `our paper implementation/`: improved architecture and LA-RSteg-style trainer.
- `external_srnet/`: external SRNet model code used by wrapper training script.
- `train_paired_baseline.py`: paired cover/stego batch training baseline.
- `train_external_srnet.py`: runner for external SRNet with matched dataset splits.
- `compare_checkpoints.py`: evaluates two checkpoints and exports delta artifacts.
- `prepare_data_layout.py`: dataset normalization/validation and stego import helper.
- `reports/`: generated figures and report artifacts.
- `TRAINING.md`: detailed logging/checkpoint conventions and resume behavior.

## Quick Start

### 1) Install dependencies

```powershell
cd "d:\Assignments & Projects\Infosec\Project\base paper implementation"
pip install -r requirements.txt
cd "..\our paper implementation"
pip install -r requirements.txt
```

### 2) Validate dataset layout

```powershell
cd "d:\Assignments & Projects\Infosec\Project"
python prepare_data_layout.py --normalize-covers --validate-only
```

If stego images are stored in a separate source tree:

```powershell
python prepare_data_layout.py --normalize-covers --stego-source "D:\path\to\stego_source"
```

### 3) Train baseline model

```powershell
python "base paper implementation\train.py" --dataset boss --bpp 0.4 --seed 42 --run-dir "runs\base_boss_s42"
```

### 4) Train improved model

```powershell
python "our paper implementation\train_larsteg.py" --seed 42 --epochs 12 --algorithms S-UNIWARD --stego-bpp 0.4 --adv-eps 0 --run-dir "runs\ours_s42_suni_04"
```

### 5) Compare checkpoints

```powershell
python compare_checkpoints.py --base-ckpt "runs\base_boss_s42\checkpoints\checkpoint_latest.pt" --ours-ckpt "runs\ours_s42_suni_04\checkpoints\checkpoint_latest.pt" --out-dir "results\checkpoint_compare_1"
```

Outputs are written under `runs/` and `results/` with logs, figures, and summary
metrics ready for analysis and reporting.

## Engineering Notes

- Default batch sizes are tuned for consumer GPUs; reduce with `--batch-size 4`
  if you hit CUDA OOM.
- Resume training by passing `--resume` with the latest checkpoint path.
- For fair comparisons, keep seeds aligned and match `--bpp`/`--stego-bpp`
  across baseline and improved runs.

## Documentation

- `TRAINING.md`: complete run lifecycle (fresh run, resume, metrics schema).
- `base paper implementation/DATASET_VERIFICATION.md`: dataset provenance and checks.
- `reports/`: figures and report-ready outputs from completed runs.
