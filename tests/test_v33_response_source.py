import numpy as np
import polars as pl
import pytest
import torch

from scripts.v33 import response_source as split
from scripts.v33 import response_source_fit as fit
from scripts.v33 import response_source_judge as judge
from scripts.v33 import response_source_repeats as replay
from scripts.v33.response_source_audit import effective


def tiny():
    i = np.arange(8)
    table = pl.DataFrame(
        dict(
            component=list("abcddeff"),
            fold=[0, 0, 1, 2, 2, 3, 4, 4],
            formula=list("abcddeff"),
            s=i * 2,
            t=i * 2 + 1,
            owner_x=20 + i * 2,
            owner_y=21 + i * 2,
            row_x=40 + i * 2,
            row_y=41 + i * 2,
            lib=["enveda-180", "public", "public", "Enveda-180_ext", "public", "other", "public", "public"],
            domain=["timstof", "qtof", "qtof", "qtof", "qtof", "qtof", "other", "other"],
        )
    )
    embargo = np.zeros((len(table), 2), bool)
    embargo[[0, 3], 0] = True
    embargo[6, 1] = True
    return table, embargo


def test_embargo_follows_components_and_keeps_diagnosis_distinct_from_unused():
    p, m = tiny()
    s = split.assign(p, m)
    assert np.flatnonzero(s.fit).tolist() == [2, 5]
    assert np.flatnonzero(s.diagnose).tolist() == [0, 1]
    assert np.flatnonzero(s.target).tolist() == [0]
    assert np.flatnonzero(s.ignored).tolist() == [3, 4, 6, 7]
    assert (s.fit.astype(int) + s.diagnose + s.ignored == 1).all()
    s.validate([2, 5])
    with pytest.raises(ValueError, match="indices"):
        s.validate([2, 4, 5])
    m[2, 0] = True  # public owner with any other Enveda acquisition
    assert np.flatnonzero(split.assign(p, m).fit).tolist() == [5]


def test_reject_source_leakage_and_reused_components():
    p, m = tiny()
    with pytest.raises(ValueError, match="unmarked"):
        split.assign(p, np.zeros_like(m))
    with pytest.raises(ValueError, match="split formula"):
        split.assign(p.with_columns(formula=pl.lit("C")), m)
    with pytest.raises(ValueError, match="endpoint"):
        split.assign(p.with_columns(owner_y=pl.col("owner_x")), m)


def test_component_effective_count():
    s = effective(["a", "a", "a", "b"])
    assert s["components"] == 2 and s["pairs"] == 4 and s["kish"] == 1.6


def test_compaction_drops_both_sides_independently_of_diagnosis():
    active = np.array([False, False, True, False, True])
    held = np.array([True, False, False, True, False])
    offsets = np.array([0, 2, 3, 8, 8, 9, 11, 12, 14, 14, 15])
    take, off, train_peaks, fit_mask, diag = fit.compact(offsets, active, held)
    assert take.tolist() == [0, 1, 2, 8, 9, 10, 11, 12, 13, 14]
    assert off.tolist() == [0, 2, 3, 4, 6, 7, 9, 9, 10]
    assert diag.tolist() == [0, 1, 4, 5]
    assert fit_mask.tolist() == [False, True, False, True]
    assert take[train_peaks].tolist() == [8, 9, 10, 14]
    with pytest.raises(ValueError, match="overlap"):
        fit.compact(offsets, active, active)


def test_labels_and_standardization_never_read_other_roles():
    raw = dict(
        off=np.arange(7),
        q=np.zeros((6, 8), np.float32),
        y=np.array([1, 0, 1, 1, 2, 0]),
        ratio=np.array([99.0, 100.0, 50.0, 51.0, 2.0, 0.0], np.float32),
        valid=np.array([True, True, True, True, True, False]),
    )
    for key, width in (("x", 78), ("edit", 32)):
        raw[key] = np.zeros((6, 2, width), np.float32)
        raw[key][:2] = 100
        raw[key][2:4] = np.nan
    data, norm, targets, mask, diag = fit.load_inputs(
        "cpu",
        raw,
        np.array([1.0, np.nan, 0.2]),
        np.array([False, False, True]),
        np.array([True, False, False]),
    )
    assert list(data.sections) == ["paths", "edit"]
    assert all((mean == 0).all() for mean, _ in norm.values())
    assert diag.tolist() == [0, 1] and mask.tolist() == [False, True]
    assert targets[0].tolist() == [2, 2, 2, 0] and targets[1].tolist() == [0.0, 0.0, 2.0, 0.0]
    assert targets[2].tolist() == [False, False, True, False] and targets[3].tolist() == [0.0, 1.0]
    assert torch.isfinite(data.features).all()


def test_mixed_control_matches_strata_and_excludes_copy_components():
    p, m = tiny()
    p = p.with_columns(similarity=pl.Series([0.1, 0.2, 0.1, 0.1, 0.7, 0.7, 0.7, 0.7]))
    assigned = split.assign(p, m)
    a = split.matched(p, assigned, m[:, 1], np.full(16, 36))
    assert a.sum() == 2 and not a[:2].any() and not a[6:].any()
    assert sorted(p["similarity"].filter(a)) == [0.1, 0.7]


def test_choose_same_pair_unseen_energy_and_single_external():
    def rows(data):
        return pl.DataFrame(
            data, schema=["mol_id", "scan_id", "lib", "domain", "adduct", "charge", "energy"], orient="row"
        )

    source = ("enveda-180", "timstof", "H", 1)
    a = ("public", "qtof", "H", 1)
    original = rows([(1, 1, *source, 10), (2, 2, *source, 10)]).with_columns(
        pair=pl.lit(0), side=pl.Series([0, 1])
    )
    options = rows(
        [
            (1, 1, *source, 10),
            (2, 2, *source, 10),
            (1, 9, *source, 20),
            (1, 3, *source, 20),
            (2, 4, *source, 20),
            (1, 5, *a, 10),
            (2, 6, *a, 30),
            (1, 7, *a, 30),
        ]
    )
    paired, single = replay.choose(original, options)
    assert paired.select("arm", "a", "b").rows() == [("energy", 3, 4), ("external", 7, 6)]
    assert single["scan_id"].to_list() == [5, 6]


def test_signed_gain_and_copy_block_both_directions(monkeypatch):
    table = pl.DataFrame(
        dict(
            arm=["energy", "energy", "single"], side=[0, 1, 1], s=[1, 1, 1], t=[2, 2, 2], alternate=[3, 4, 5]
        )
    )

    def fake(_, q, refs):
        if len(q) == 1:
            return np.zeros((1, 1)), np.array([False])
        assert q.tolist() == [1, 2, 5] and refs.tolist() == [[3, 4], [3, 4], [1, 2]]
        return np.array([[0.7, 0.2], [0.3, 0.6], [0.6, 0.1]]), np.array([True, False, False])

    monkeypatch.setattr(replay, "similarity", fake)
    result = replay.grade(table, None)
    np.testing.assert_allclose(result["margin"], [0.5, 0.3, -0.5])
    assert result["copy"].to_list() == [True, True, False]


def test_paired_judge_and_offset_decomposition():
    components = np.array(["a", "a", "b", "b"])
    excluded = np.array([[2.0, -2.0], [0.0, 0.0], [2.0, 1.0], [-1.0, 1.0]])
    mixed = np.array([[1.0, -1.0]] * 4)
    report = judge.contrast(components, excluded, mixed, draws=256)
    assert report["single"]["excluded"] == 0.5
    assert report["single"]["delta"] == -0.5
    assert report["both"]["excluded"] == 0.25
    assert report["exchange"]["excluded"] == 0.5
    assert report["single"]["ci95"] == [-0.75, -0.25]
    extra = judge.contrast(components, excluded, mixed, draws=256, metrics=judge.DIAGNOSTICS)
    assert extra["intercept_penalty"]["mixed"] == 0
    assert extra["intercept_penalty"]["excluded"] > 0
    assert extra["assignment_nll"]["delta"] + extra["intercept_penalty"]["delta"] == pytest.approx(
        report["nll"]["delta"]
    )


def test_role_authentication_rejects_mutation_or_row_permutation(tmp_path, monkeypatch):
    import hashlib

    p, m = tiny()
    src = tmp_path / "pairs.parquet"
    p.write_parquet(src)
    np.save(tmp_path / "embargo.npy", m)
    monkeypatch.setattr(split, "PAIRS", src)
    monkeypatch.setattr(split, "PAIR_SHA", hashlib.sha256(src.read_bytes()).hexdigest())
    monkeypatch.setattr(split, "OUT", tmp_path)
    with pytest.raises(ValueError, match="protocol input"):
        split.roles(p)
    with pytest.raises(ValueError, match="roster changed"):
        split.roles(p.reverse())
