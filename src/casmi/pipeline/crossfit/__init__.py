from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
OUT = ROOT / "data/tmp/crossfit_20261212"
FOLDS = 5
