"""lab.py's release-train variants: an empty spec reproduces the base (`inc`'s) matrices bit for bit.

An integration check of the ranker lab's scratch, not a unit test, so it runs only when asked (CASMI_LAB=1): it needs
the lab's base prep (data/tmp/ranker_20261121, `lab.py prep`) and takes about a minute, 3 GB of disk and up to 10 GB
of memory:
    CASMI_LAB=1 scripts/host/cpujob --mem 10G -- .venv/bin/python -m pytest tests/test_ranker_variant.py
"""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

NAME = "_test_empty"
pytestmark = pytest.mark.skipif(os.environ.get("CASMI_LAB") != "1",
                                reason="reads and writes the ranker lab's scratch: opt in with CASMI_LAB=1")


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/ranker"))
    lab = pytest.importorskip("lab")
    if not (lab.LAB / "prep.json").exists():
        pytest.skip("the lab's base prep is absent")
    return lab


@pytest.mark.slow(reason="builds a variant of the lab's full matrices")
def test_empty_variant_reproduces_the_base_matrices(lab):
    out = lab.VARIANTS / NAME
    try:
        lab.prep(NAME)
        base = json.loads((lab.LAB / "prep.json").read_text())["names"]
        assert json.loads((out / "prep.json").read_text())["names"] == base
        for m in ("X_full", "X_train", "X_aug"):
            a = np.load(lab.LAB / f"{m}.npy", mmap_mode="r")
            b = np.load(out / f"{m}.npy", mmap_mode="r")
            assert a.shape == b.shape and a.dtype == b.dtype, m
            for s in range(0, a.shape[0], 1 << 18):
                x, y = np.asarray(a[s:s + (1 << 18)]), np.asarray(b[s:s + (1 << 18)])
                assert np.array_equal(x.view(np.uint32), y.view(np.uint32)), m  # bit for bit, NaN payloads included
    finally:
        shutil.rmtree(out, ignore_errors=True)
