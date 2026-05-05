from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
BOSS_COVER = DATA / "BOSSbase-1.01" / "cover"
BOSS_STEGO_ROOT = DATA / "BOSSbase-1.01" / "stego"

ALGORITHMS = ("S-UNIWARD", "WOW", "HILL")
BPPS = ("0.2bpp", "0.4bpp")
SAFE_BATCH_SIZE = 8
