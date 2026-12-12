"""lab.py's release-train variants: an empty spec reproduces the base (`inc`'s) matrices bit for bit.

The tests on a lab of their own (tmp_path) always run. Those on the lab's real scratch (LAB_SCRATCH: its base prep,
data/tmp/ranker_20261121, `lab.py prep`) are integration checks that write variants into it, take about a minute,
3 GB of disk and up to 10 GB of memory, so they run only when asked, through the host's admission:
    CASMI_LAB=1 scripts/host/cpujob --mem 10G --threads 4 --name ranker-test-variant -- uv run pytest tests/scripts/test_ranker_variant.py
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ranker"))
lab = pytest.importorskip("lab")

NAME = "_test_empty"
LAB_SCRATCH = pytest.mark.skipif(os.environ.get("CASMI_LAB") != "1" or not (lab.LAB / "prep.json").exists(),
                                 reason="on the lab's scratch: opt in with CASMI_LAB=1, after `lab.py prep`")


@LAB_SCRATCH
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


@LAB_SCRATCH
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


def test_stacked_reads_parent_and_own_columns_as_one_matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "VARIANTS", tmp_path / "variants")
    rng = np.random.default_rng(0)
    base = {m: rng.standard_normal((7, 3)).astype(np.float32) for m in lab.MATRICES}
    own = {m: rng.standard_normal((7, 2)).astype(np.float32) for m in lab.MATRICES}
    v = tmp_path / "variants/v"
    v.mkdir(parents=True)
    for m in lab.MATRICES:
        np.save(tmp_path / f"{m}.npy", base[m])
        np.save(v / f"{m}.npy", np.hstack([base[m], own[m]]))
    (tmp_path / "prep.json").write_text(json.dumps({"names": ["a", "b", "c"]}))
    (v / "prep.json").write_text(json.dumps({"names": ["a", "b", "c", "v.x", "v.x_gap"]}))
    before = (v / "prep.json").read_bytes()
    lab.restack("v", chunk=3)  # chunks that do not divide the rows
    assert (v / "prep.json").read_bytes() == before  # the binned sets' key is unchanged
    for m in lab.MATRICES:
        assert np.load(v / f"{m}.npy").shape == (7, 2)
        x = lab.matrix(v, m)
        assert x.shape == (7, 5) and len(x) == 7
        full = np.hstack([base[m], own[m]])
        idx = np.array([5, 0, 3])
        assert np.array_equal(x[idx], full[idx]) and np.array_equal(x[2:6], full[2:6])
    with pytest.raises(ValueError):
        lab.restack("v")  # already stacked


def test_restack_refuses_a_variant_whose_leading_columns_are_not_the_parents(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "VARIANTS", tmp_path / "variants")
    v = tmp_path / "variants/v"
    v.mkdir(parents=True)
    for m in lab.MATRICES:
        x = np.ones((4, 3), np.float32)
        np.save(tmp_path / f"{m}.npy", x[:, :2])
        x[3, 1] = 2.0
        np.save(v / f"{m}.npy", x)
    (tmp_path / "prep.json").write_text(json.dumps({"names": ["a", "b"]}))
    (v / "prep.json").write_text(json.dumps({"names": ["a", "b", "v.x"]}))
    with pytest.raises(ValueError, match="differ"):
        lab.restack("v")
    assert np.load(v / "X_full.npy").shape == (4, 3) and not list(v.glob("*.own.npy")) and not (v / lab.LAYOUT).exists()


# Additive variants first written by the full-matrix path (`prep`), since restacked to their own columns after a bitwise
# check against their parents: the column path must give those columns. Extra and extra_train; extra with an exact null;
# a component on a neighbour variant (mk).
FULL_ADDITIVE = ["qlib", "covnull", "mk-lr"]


@LAB_SCRATCH
@pytest.mark.slow(reason="computes a variant's contexts over the 1.37M shortlist rows; run under cpujob")
@pytest.mark.parametrize("name", FULL_ADDITIVE)
def test_the_column_path_reproduces_a_variants_own_columns(name):
    src = lab.VARIANTS / name
    if not (src / "prep.json").exists():
        pytest.skip(f"{name}: absent")
    rec = json.loads((src / "prep.json").read_text())
    stacked = (src / lab.LAYOUT).exists()
    parent = json.loads((src / lab.LAYOUT).read_text())["parent"] if stacked else ("mk" if name.startswith("mk-") else "")
    k = 0 if stacked else len(json.loads((lab.tree(parent) / "prep.json").read_text())["names"])
    inputs = rec["inputs"]
    out = f"_test_cols_{name}"
    try:
        got = lab.prep_columns(out, Path(inputs["extra"]["path"]),
                               Path(inputs["extra_train"]["path"]) if "extra_train" in inputs else None,
                               [c.removeprefix(f"{name}.") for c in rec["extra_columns"]], parent)
        n_own = len(rec["names"]) - len(json.loads((lab.tree(parent) / "prep.json").read_text())["names"])
        assert len(got["names"]) == len(rec["names"])
        assert got["names"][-n_own:] == [n.replace(f"{name}.", f"{out}.", 1) for n in rec["names"][-n_own:]]
        for m in lab.MATRICES:
            a = np.load(src / f"{m}.npy", mmap_mode="r")
            b = np.load(lab.VARIANTS / out / f"{m}.npy", mmap_mode="r")
            assert b.shape == (a.shape[0], a.shape[1] - k), m
            for s in range(0, a.shape[0], 1 << 18):
                x, y = np.asarray(a[s:s + (1 << 18), k:]), np.asarray(b[s:s + (1 << 18)])
                assert np.array_equal(x.view(np.uint32), y.view(np.uint32)), m
    finally:
        shutil.rmtree(lab.VARIANTS / out, ignore_errors=True)


def test_a_stacked_variant_refuses_a_reprepped_parent_and_a_stale_width(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "VARIANTS", tmp_path / "variants")
    v = tmp_path / "variants/v"
    v.mkdir(parents=True)
    for m in lab.MATRICES:
        np.save(tmp_path / f"{m}.npy", np.zeros((4, 2), np.float32))
        np.save(v / f"{m}.npy", np.zeros((4, 3), np.float32))
    (tmp_path / "prep.json").write_text(json.dumps({"names": ["a", "b"]}))
    (v / "prep.json").write_text(json.dumps({"names": ["a", "b", "v.x"]}))
    lab.restack("v")
    assert lab.matrix(v, "X_full").shape == (4, 3)
    w = tmp_path / "variants/w"
    w.mkdir()
    (w / lab.LAYOUT).write_text(lab.layout("v"))
    with pytest.raises(ValueError, match="parent"):
        lab.restack("v")  # v is already stacked
    (tmp_path / "prep.json").write_text(json.dumps({"names": ["a", "b"], "re": 1}))  # the base re-prepped
    with pytest.raises(ValueError, match="re-prepped"):
        lab.matrix(v, "X_full")
    (tmp_path / "prep.json").write_text(json.dumps({"names": ["a", "b"]}))
    (v / "prep.json").write_text(json.dumps({"names": ["a", "b", "v.x", "v.y"]}))  # a record that is not the files'
    with pytest.raises(AssertionError, match="columns for"):
        lab.matrix(v, "X_full")


def test_restack_refuses_the_parent_of_a_stacked_variant(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB", tmp_path)
    monkeypatch.setattr(lab, "VARIANTS", tmp_path / "variants")
    for name in ("mk", "child"):
        (tmp_path / "variants" / name).mkdir(parents=True)
    (tmp_path / "prep.json").write_text(json.dumps({"names": ["a"]}))
    (tmp_path / "variants/mk/prep.json").write_text(json.dumps({"names": ["a", "mk.x"]}))
    (tmp_path / "variants/child/layout.json").write_text(json.dumps({"parent": "mk", "parent_prep_sha256": ""}))
    with pytest.raises(ValueError, match="parent of"):
        lab.restack("mk")
