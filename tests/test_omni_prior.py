"""`casmi.omni.prior`: the scalar prior's fit (`ScalarPrior.fit`) recovers the rule it is fitted to, holds the
classes it is told to hold at their offset from natural, and `molecule_classes` reads the structure database's
classes."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import torch

from casmi.omni.contracts import PRIOR_CLASSES
from casmi.omni.prior import ScalarPrior, molecule_classes


def test_fit_recovers_the_rule_its_truths_are_drawn_from():
    rng = np.random.default_rng(0)
    nq, per = 20_000, 24
    q = np.repeat(np.arange(nq), per)
    cls_ = rng.choice([0, 1, 2, 3], size=len(q), p=[0.2, 0.2, 0.4, 0.2]).astype(np.uint8)
    lit = np.where(cls_ == 1, rng.integers(1, 500, len(q)), 0).astype(np.float32)
    u = rng.normal(0, 2, len(q))
    beta = {"natural": 1.0, "pubchem_lit": 0.0, "pubchem": -0.5}
    tau, gamma = 0.7, 0.3
    fit0 = {"tau": 1.0, "gamma": gamma, "cap": 8.0,
            "beta": beta | {"generated_one": -1.0, "generated_deep": -1.0}}
    s = tau * u + ScalarPrior.score(fit0, cls_, lit)
    p = np.exp(s.reshape(nq, per) - s.reshape(nq, per).max(1, keepdims=True))
    pick = np.array([rng.choice(per, p=r / r.sum()) for r in p])
    true = np.zeros(len(q), bool)
    true[np.arange(nq) * per + pick] = True
    held = {"generated_one": -2.5, "generated_deep": -2.5}  # no rows of either class: held where they are told
    f = ScalarPrior.fit(cls_, lit, u, q, true, np.ones(nq), ridge=0.0, held=held)
    assert f["queries"] == nq and f["ce"] < f["ce_start"] and f["held"] == held
    assert f["tau"] == pytest.approx(tau, rel=0.1) and f["gamma"] == pytest.approx(gamma, abs=0.1)
    nat = f["beta"]["natural"]
    assert nat == f["beta_start"]["natural"]  # the shift
    for c, off in held.items():
        assert f["beta"][c] == pytest.approx(nat + off)
    for c, b in beta.items():  # identified relative to natural
        assert f["beta"][c] - nat == pytest.approx(b - beta["natural"], abs=0.15), c
    m = ScalarPrior()
    m.load_fit(f)
    np.testing.assert_allclose(m(torch.from_numpy(cls_), torch.from_numpy(lit)).detach().numpy() / f["tau"],
                               ScalarPrior.score(f, cls_, lit), rtol=1e-5, atol=1e-5)


def test_fit_leaves_out_queries_without_a_truth_score():
    q = np.array([0, 0, 1, 1, 2, 2])
    true = np.array([1, 0, 1, 0, 0, 0], bool)  # query 2 has no truth row
    u = np.array([1.0, 0.0, np.nan, 0.0, 0.0, 1.0])  # query 1's truth unread
    f = ScalarPrior.fit(np.array([0, 2, 0, 2, 0, 2], np.uint8), np.zeros(6, np.float32), u, q, true, np.ones(3))
    assert f["queries"] == 1 and np.isfinite(f["ce"])


def test_fit_refuses_to_hold_natural_or_an_unknown_class():
    args = (np.zeros(2, np.uint8), np.zeros(2, np.float32), np.zeros(2), np.zeros(2, int), np.array([1, 0], bool),
            np.ones(1))
    for held in ({"natural": 0.0}, {"pubchem_x": 0.0}):
        with pytest.raises(ValueError, match="held classes"):
            ScalarPrior.fit(*args, held=held)


def test_molecule_classes_read_the_structure_database(tmp_path):
    pl.DataFrame({"ik14": ["A", "B", "C", "D"], "in_pubchem": [True, True, True, False],
                  "in_coconut": [False, False, False, True], "in_lotus": [False, False, False, False],
                  "pc_literature": [5, 0, None, None]}).write_parquet(tmp_path / "db.parquet")
    cls_, lit = molecule_classes(pl.Series(["A", "B", "C", "D", "E", "A"]), tmp_path / "db.parquet")
    assert [PRIOR_CLASSES[c] for c in cls_] == ["pubchem_lit", "pubchem", "pubchem", "natural", "generated_one",
                                                "pubchem_lit"]
    np.testing.assert_array_equal(lit, [5, 0, 0, 0, 0, 5])
    cls_[0], lit[0] = 0, 0  # writable: `train.s2_classes` relabels drawn rows in place


def test_molecule_classes_read_the_key_index_as_the_scan_and_only_while_current(tmp_path, monkeypatch):
    import os

    from casmi.omni.prior import _class_index, build_class_index

    db = tmp_path / "db.parquet"
    k = {c: c * 14 for c in "ABCDE"}  # InChIKey14s: 14 ASCII characters
    pl.DataFrame({"ik14": [k["D"], k["A"], k["C"], k["B"], k["A"], None],
                  "in_pubchem": [False, True, True, True, True, True],
                  "in_coconut": [True, False, False, False, False, False], "in_lotus": [False] * 6,
                  "pc_literature": [None, 5, None, 0, 5, 9]}).write_parquet(db)
    ik = pl.Series([k["A"], k["B"], k["C"], k["D"], k["E"], k["A"], None, "", "A" * 13, "A" * 15, "É" * 14])
    scanned = molecule_classes(ik, db)
    assert build_class_index(db)["keys"] == 4 and _class_index(db) is not None  # the null key left out
    assert build_class_index(db)["keys"] == 4 and not list(tmp_path.glob("*.tmp*")) + list(tmp_path.glob("*.old*"))
    indexed = molecule_classes(ik, db)
    for a, b in zip(scanned, indexed, strict=True):
        np.testing.assert_array_equal(a, b)
    indexed[0][0] = 0  # writable
    os.utime(db, ns=(1, 1))  # a database changed since: the index is stale, the scan reads
    assert _class_index(db) is None
    build_class_index(db)
    monkeypatch.setattr("casmi.omni.prior._rules", lambda: "other")  # the class rules changed since: stale too
    assert _class_index(db) is None
    pl.DataFrame({"ik14": ["SHORT"], "in_pubchem": [True], "in_coconut": [False], "in_lotus": [False],
                  "pc_literature": [0]}).write_parquet(db)
    with pytest.raises(ValueError):
        build_class_index(db)


def _drawn(nq=6000, per=16, beta=(0.5, 0.0, -0.5, 1.0), seed=1):
    rng = np.random.default_rng(seed)
    q = np.repeat(np.arange(nq), per)
    cls_ = rng.choice([0, 1, 2, 3], size=len(q), p=[0.15, 0.15, 0.4, 0.3]).astype(np.uint8)
    lit = np.zeros(len(q), np.float32)
    u = rng.normal(0, 1, len(q))
    s = u + np.asarray(beta)[cls_]
    p = np.exp(s.reshape(nq, per) - s.reshape(nq, per).max(1, keepdims=True))
    pick = np.array([rng.choice(per, p=r / r.sum()) for r in p])
    true = np.zeros(len(q), bool)
    true[np.arange(nq) * per + pick] = True
    return cls_, lit, u, q, true


def test_fit_identifies_generated_from_generated_truths_and_reports_the_implied_share():
    cls_, lit, u, q, true = _drawn()
    nq = int(q.max()) + 1
    f = ScalarPrior.fit(cls_, lit, u, q, true, np.ones(nq), ridge=0.0)
    nat = f["beta"]["natural"]
    assert nat == f["beta_start"]["natural"] and f["held"] == {}
    assert f["beta"]["generated_one"] - nat == pytest.approx(0.5, abs=0.1)  # 1.0 - 0.5
    assert f["beta"]["generated_deep"] == f["beta"]["generated_one"]  # no rows: generated_one's
    share = ScalarPrior.implied_share(f, cls_, lit, u, q, np.ones(nq), cls_ != 0)
    assert share == pytest.approx(1 - true[cls_ == 0].sum() / nq, abs=0.02)  # the fit reproduces the truths' share
