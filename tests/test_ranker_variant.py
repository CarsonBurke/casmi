"""lab.py's release-train variants: an empty spec reproduces the base (`inc`'s) matrices bit for bit.

Needs the lab's base prep (data/tmp/ranker_20261121, `lab.py prep`); about a minute, 3 GB of disk and up to 10 GB of
memory, so run it under the host's slice:
    systemd-run --user --scope --slice=agents.slice -p MemoryMax=10G nice -n 10 uv run pytest tests/test_ranker_variant.py
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/ranker"))
lab = pytest.importorskip("lab")

NAME = "_test_empty"


@pytest.mark.skipif(not (lab.LAB / "prep.json").exists(), reason="the lab's base prep is absent")
def test_empty_variant_reproduces_the_base_matrices():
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
