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


INVERSE = ["inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max"]


def test_replaced_overwrites_only_the_named_native_scores(tmp_path):
    import polars as pl

    cands = pl.DataFrame({"qid": pl.Series([0, 0, 1], dtype=pl.UInt32), "ik14": ["A", "B", "A"],
                          "inv_mean": [1.0, 2.0, 3.0], "fwd_ll": [5.0, 6.0, 7.0]})
    pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "ik14": ["B", "A"], "inv_mean": [-2.0, -3.0]}).write_parquet(
        tmp_path / "c.parquet")
    got = lab.replaced(cands, tmp_path / "c.parquet", None, ["inv_mean", "fwd_ll"])
    assert got.columns == cands.columns and got["fwd_ll"].to_list() == [5.0, 6.0, 7.0]
    assert got["inv_mean"].to_list() == [None, -2.0, -3.0]  # a row the component lacks is missing
    with pytest.raises(ValueError):
        lab.replaced(cands, tmp_path / "c.parquet", None, ["fwd_ll"])  # not a stage-2 score


@pytest.mark.skipif(not (lab.LAB / "prep.json").exists(), reason="the lab's base prep is absent")
def test_a_replace_variant_of_the_native_inverse_reproduces_the_base_matrices(tmp_path):
    native = tmp_path / "native.parquet"
    lab.R.candidates(lab.NET, ["qid", "ik14", *INVERSE]).write_parquet(native)
    out = lab.VARIANTS / "_test_replace"
    try:
        lab.prep("_test_replace", extra=native, replace_native=True)
        rec = json.loads((out / "prep.json").read_text())
        assert rec["names"] == json.loads((lab.LAB / "prep.json").read_text())["names"]
        assert rec["replaced_columns"] == INVERSE and rec["extra_columns"] == []
        for m in ("X_full", "X_train", "X_aug"):
            a = np.load(lab.LAB / f"{m}.npy", mmap_mode="r")
            b = np.load(out / f"{m}.npy", mmap_mode="r")
            assert a.shape == b.shape, m
            for s in range(0, a.shape[0], 1 << 18):
                x, y = np.asarray(a[s:s + (1 << 18)]), np.asarray(b[s:s + (1 << 18)])
                assert np.array_equal(x.view(np.uint32), y.view(np.uint32)), m
    finally:
        shutil.rmtree(out, ignore_errors=True)
