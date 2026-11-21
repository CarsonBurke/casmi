"""lab.py's family folds: one stratum is the plain assignment; strata spread each stratum's trained queries evenly
without splitting a family.

lab.py imports omni-full's casmi, which no longer has the metric-key cache the shared conftest patches; these tests touch
no cache, so run them without it:
    uv run pytest --noconftest tests/test_ranker_folds.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ranker"))
lab = pytest.importorskip("lab")


def synthetic(seed: int = 0, n: int = 3000):
    rng = np.random.default_rng(seed)
    fam = rng.zipf(1.6, n) % 900  # heavy-tailed family sizes, as chemistry's series
    # a minority stratum concentrated in its own families (as e180 is), a few families mixed
    strata = np.where(fam % 7 == 0, 2, rng.integers(0, 2, n))
    trained = rng.random(n) < 0.8
    return fam, trained, strata


@pytest.mark.parametrize("seed", [0, 7])
def test_one_stratum_is_the_plain_assignment(seed):
    fam, trained, _ = synthetic()
    plain = lab.family_folds(fam, trained, seed)
    assert (plain == lab.family_folds(fam, trained, seed, strata=np.zeros(len(fam), int))).all()


def test_strata_balance_without_splitting_families():
    fam, trained, strata = synthetic()
    folds = lab.family_folds(fam, trained, 0, strata=strata)
    for f in np.unique(fam):
        assert len(np.unique(folds[fam == f])) == 1
    largest = np.bincount(fam[trained]).max()
    for s in np.unique(strata):
        load = np.bincount(folds[trained & (strata == s)], minlength=lab.FOLDS)
        assert load.max() - load.min() <= largest, (s, load)
    plain = lab.family_folds(fam, trained, 0)
    minority = np.bincount(plain[trained & (strata == 2)], minlength=lab.FOLDS)
    stratified = np.bincount(folds[trained & (strata == 2)], minlength=lab.FOLDS)
    assert np.ptp(stratified) <= np.ptp(minority)
