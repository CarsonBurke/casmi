"""Cross-fit protocol: every judged molecule is scored by components fitted without its structural family.

`folds`   one family closure over every measured molecule of the corpus, and its fold assignment
`roster`  the judged molecules with their real cells (catalogue presence under the metric key, NP-likeness, instrument)
`judge`   the headline: out-of-fold reciprocal rank by cell, mixed by stated weights, with family-bootstrap intervals
"""

from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())  # wherever the package sits
OUT = ROOT / "data/tmp/crossfit_20261212"
FOLDS = 5
