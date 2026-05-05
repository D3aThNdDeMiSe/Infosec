# Dataset verification (Kaggle BOSSbase + BOWS-2 vs. base paper)

## Base paper source

The extracted base text in `Context/Base_Paper_Text.txt` is **Li Bohang et al., *Scientific Reports* 2025** (DOI `10.1038/s41598-025-92082-w`), titled *Image steganalysis using active learning and hyperparameter optimization*. If your course cited [IEEE Xplore 9328287](https://ieeexplore.ieee.org/document/9328287), confirm it is the same work; the repository’s “base paper” text is the *Scientific Reports* version.

## What the base paper requires

- **BOSSbase 1.01**: 10,000 covers, 10,000 stego, **512×512**, **8-bit grayscale**, **S-UNIWARD**, payloads **0.1–0.5 bpp**.
- **BOWS-2**: same counts and format, **S-UNIWARD**, **0.1–0.5 bpp**.
- **Train/test split (paper)**: cover class **60% / 40%** train/test; stego class **70% / 30%** train/test.
- **Target metrics (paper abstract)**: F-measure **≈93.15%** on BOSSbase 1.01 and **≈91.83%** on BOWS-2 (full pipeline: active learning, off-policy PPO, DE, long training).

## What is in `data/` (current local state)

| Check | Status |
|--------|--------|
| BOSSbase 1.01 `cover/` | **10,000** PGM images (normalized to `data/BOSSbase-1.01/cover`) |
| BOWS-2 `cover/` | **10,000** PGM images (normalized to `data/BOWS2/cover`) |
| BOSSbase 1.01 `stego/S-UNIWARD/` | **Missing** in current local data |
| BOWS-2 `stego/S-UNIWARD/` | **Missing** in current local data |
| Full **0.1, 0.2, 0.3, 0.4, 0.5 bpp** for S-UNIWARD | **Not present** yet |
| Extra algorithms (WOW, HILL, …) | **Not present** yet |

## Image size in this download

Your PGM files may be **256×256** (common in repacked Kaggle bundles) rather than **512×512**. The training code uses **lazy** linear layers so both work; note the resolution in your report if it differs from the base paper.

## Conclusion

- **Same benchmark corpora (covers)**: Yes — BOSSbase 1.01 and BOWS-2 covers are present with expected counts.
- **Ready for training now**: **No** — stego trees are missing; trainers require `data/.../stego/S-UNIWARD/<bpp>/stego`.
- **Strict identity with paper payload sweep**: currently **not available** (no S-UNIWARD bpp folders yet). For paper-style runs, obtain/generate at least the target bpps you plan to report (e.g., 0.4 first).
- **Sufficient once stego is added**: Yes for coursework-grade relative comparisons; clearly report data provenance and any missing payload levels.

## GBRAS-Net folder on Kaggle

Selecting the **GBRASNET** subfolder usually refers to a **preprocessed or model-specific** layout. This project uses the **raw PGM `cover/` and `stego/` trees** above, which match the paper’s dataset **content** (images + embedding method) more directly than a network-specific tensor dump.
