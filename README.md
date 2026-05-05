# Infosec project — steganalysis (base paper + your paper)

End-to-end command order to reproduce experiments, save logs, checkpoints, figures, and a final checkpoint comparison.

**Prerequisites:** Python 3.10+ recommended, `pip`, optional CUDA. Data is expected under `data/` (BOSSbase 1.01 and BOWS-2 layouts as in `base paper implementation/DATASET_VERIFICATION.md`). Training defaults use **batch size 8** to avoid consumer-GPU OOM; if you still run out of memory, add `--batch-size 4`.

---

## 1. Install dependencies

Run in **both** training folders (each has its own `requirements.txt`; both include PyTorch and matplotlib).

```powershell
cd "d:\Assignments & Projects\Infosec\Project\base paper implementation"
pip install -r requirements.txt
```

```powershell
cd "d:\Assignments & Projects\Infosec\Project\our paper implementation"
pip install -r requirements.txt
```

---

## 1.5 Prepare dataset layout (covers + optional stego import)

After dropping dataset archives/extracted folders into `data/`, normalize and validate with:

```powershell
cd "d:\Assignments & Projects\Infosec\Project"
python prepare_data_layout.py --normalize-covers --validate-only
```

If you already have extracted stego trees from another source folder containing
`BOSSbase-1.01\stego\...` and `BOWS2\stego\...`, import them with:

```powershell
python prepare_data_layout.py --normalize-covers --stego-source "D:\path\to\stego_source"
```

Training requires `data\...\stego\S-UNIWARD\<bpp>\stego\*.pgm` to exist.

---

## 2. Train the base paper model

Triple-path CNN, active learning, logs, checkpoints, and figures under a single run directory. Adjust `--al-rounds`, `--epochs-per-round`, or `--run-dir` if you want.

```powershell
cd "d:\Assignments & Projects\Infosec\Project"
python "base paper implementation\train.py" --dataset boss --bpp 0.4 --seed 42 --run-dir "runs\base_boss_s42"
```

For BOWS-2 (use the bpp folder you actually have, often `0.2`):

```powershell
python "base paper implementation\train.py" --dataset bows --bpp 0.2 --seed 42 --run-dir "runs\base_bows_s42"
```

**Resume** after an interrupt (same flags + `--resume`):

```powershell
python "base paper implementation\train.py" --dataset boss --bpp 0.4 --seed 42 --run-dir "runs\base_boss_s42" --resume "runs\base_boss_s42\checkpoints\checkpoint_latest.pt"
```

---

## 3. Train your paper model (LA-RSteg-style)

EfficientNet-B0 on BOSSbase. Use **S-UNIWARD + the same bpp as the base run** so the official test split matches for comparison.

```powershell
python "our paper implementation\train_larsteg.py" --seed 42 --epochs 12 --algorithms S-UNIWARD --stego-bpp 0.4 --adv-eps 0 --run-dir "runs\ours_s42_suni_04"
```

**Resume:**

```powershell
python "our paper implementation\train_larsteg.py" --seed 42 --epochs 12 --algorithms S-UNIWARD --stego-bpp 0.4 --run-dir "runs\ours_s42_suni_04" --resume "runs\ours_s42_suni_04\checkpoints\checkpoint_latest.pt"
```

Optional second experiment (multi-algorithm, for an extra table row in your article):

```powershell
python "our paper implementation\train_larsteg.py" --seed 42 --epochs 12 --run-dir "runs\ours_s42_multi"
```

---

## 4. Compare checkpoints (final numbers for the paper)

Loads both saved models, evaluates on each checkpoint’s test definition, writes text + JSON + a bar chart.

```powershell
python compare_checkpoints.py --base-ckpt "runs\base_boss_s42\checkpoints\checkpoint_latest.pt" --ours-ckpt "runs\ours_s42_suni_04\checkpoints\checkpoint_latest.pt" --out-dir "results\checkpoint_compare_1"
```

Open `results\checkpoint_compare_1\comparison.txt` and `comparison.json` for values to paste into your paper; use `results\checkpoint_compare_1\figures\test_metrics_bar.png` as a figure.

---

## 5. (Optional) One-shot baseline + ours without managing two runs yourself

Runs a shorter default schedule and prints a delta table (see script help for knobs):

```powershell
python compare_relative.py --out-dir "results\from_compare_relative"
```

This is optional if you already completed steps 2–4 with full `train.py` / `train_larsteg.py` runs.

---

## Where outputs go

| Step | Location |
|------|-----------|
| Base run | `runs\<your_base_run_dir>\` → `logs\`, `checkpoints\`, `figures\` |
| Your run | `runs\<your_ours_run_dir>\` → same layout |
| Checkpoint compare | `results\<your_compare_dir>\` |

More detail on CSV columns, resume behavior, and validation vs test: **`TRAINING.md`**.

---

## Reference material in this repo

- `Context\` — extracted paper text (base + yours).
- `Task\` — course submission notes.
- `base paper implementation\DATASET_VERIFICATION.md` — Kaggle data vs paper claims.
