"""Paths and defaults aligned with Bohang et al. (Sci Rep 2025) extracted text."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"

BOSS_COVER = DATA_ROOT / "BOSSbase-1.01" / "cover"
BOSS_STEGO_SUNI = DATA_ROOT / "BOSSbase-1.01" / "stego" / "S-UNIWARD"

BOWS_COVER = DATA_ROOT / "BOWS2" / "cover"
BOWS_STEGO_SUNI = DATA_ROOT / "BOWS2" / "stego" / "S-UNIWARD"

# Table 2 best values (paper); learning rate is scaled for Adam in this code.
PAPER_FOCAL_GAMMA = 0.08
PAPER_DROPOUT = 0.45
PAPER_ALPHA_THRESHOLD = 0.2
PAPER_NUM_CNNS = 3
PAPER_BATCH_SIZE = 68
PAPER_EPOCHS = 324

# The paper batch size can exceed consumer-GPU memory because the model has three
# parallel CNN paths. Training scripts default to this safe value; raise it if
# your GPU has enough VRAM.
SAFE_BATCH_SIZE = 8

# Effective Adam LR (paper reports [0,1] random-key encoding; use stable default).
ADAM_LR = 3e-4
