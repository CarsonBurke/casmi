import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.receipt import file_digest
from scripts.discovery import generated_custody as custody


def small():
    names = np.array([f"id-{i}" for i in range(13)])
    family = np.arange(len(names))
    family[1] = 0
    fold = np.array([1, 1, 3, 1, 2, 2, 2, 1, 0, 3, 3, 3, 3])
    sources = [
        ["a"],
        ["b"],
        ["a"],
        ["f", "a"],
        ["c"],
        ["x"],
        ["y", "x"],
        ["c"],
        ["a"],
        ["x"],
        ["x", "y"],
        ["x"],
        ["c"],
    ]
    return names, family, fold, sources


def test_global_and_per_query_exclusions_apply_before_search():
    r = custody.roles(*small())
    held = r.single_source(3)
    train = r.train(3, excluded_source_id=held)
    test = r.test(3, source_id=held)
    np.testing.assert_array_equal(np.flatnonzero(train), [0, 1, 3, 4])
    np.testing.assert_array_equal(np.flatnonzero(test), [9, 11])
    assert not (train & test).any()
    assert not np.intersect1d(r.family[train], r.family[test]).size
    # The first other owner has a disjoint source but is a component alias.
    # The third has a different component but one of its two sources overlaps.
    np.testing.assert_array_equal(np.flatnonzero(r.donors(0, train)), [4])
    np.testing.assert_array_equal(np.flatnonzero(r.donors(3, train)), [1, 4])
    np.testing.assert_array_equal(r.donors(9, train), train)
    assert r.source_ids[6] == r.source_ids[10] and r.source_count[6] == 2
    for array in vars(r).values():
        assert not array.flags.writeable


def test_source_choice_counts_only_eligible_singletons_and_breaks_ties_stably():
    names, family, fold, src = small()
    src[11] = ["h"]
    for i in (2, 10, 12):
        src[i] = ["x", "z"] if i == 10 else ["x"]
    r = custody.roles(names, family, fold, src)
    assert r.single_source(3) == r.source_ids[11]


def test_control_and_index_guards():
    r = custody.roles(*small())
    for fn in (r.train, r.test, r.single_source):
        with pytest.raises(ValueError, match="invalid compact fold"):
            fn(0)
    with pytest.raises(ValueError, match="source"):
        r.train(3, -1)
    with pytest.raises(ValueError, match="ineligible"):
        r.donors(8, r.train(3))
    with pytest.raises(ValueError, match="ineligible"):
        r.donors(0, np.ones(len(r.owner), bool))


def test_malformed_source_or_family_fails_closed():
    names, family, fold, src = small()
    fold[1] = 2
    with pytest.raises(ValueError, match="component"):
        custody.roles(names, family, fold, src)
    fold[1] = 1
    src[0] = [""]
    with pytest.raises(ValueError, match="unknown contributor"):
        custody.roles(names, family, fold, src)


def test_signed_projection_reads_only_compact_suffix_and_detects_order_changes(tmp_path, monkeypatch):
    from scripts.discovery import attachment_rank_split as split

    # A fully synthetic roster exercises the exact counts and balances of the loader.
    fit, domain = tmp_path / "fit", tmp_path / "sources"
    fit.mkdir()
    domain.mkdir()
    monkeypatch.setattr(custody, "FIT", fit)
    monkeypatch.setattr(custody, "BASE", tmp_path)
    monkeypatch.setattr(split, "INDEX", tmp_path / "compact.npz")
    monkeypatch.setattr(split, "RECEIPT", tmp_path / "cuts.json")
    ids = np.array([f"compact-{i:04}" for i in range(custody.COUNT)])
    rows = np.resize(ids, 11009)
    files = {}
    for name, frame in (
        ("owners", pl.DataFrame({"molecule_id": ids})),
        ("scans", pl.DataFrame({"molecule_id": rows, "spectrum_id": np.arange(len(rows))})),
    ):
        path = fit / f"{name}.parquet"
        frame.write_parquet(path)
        files["fit/" + path.name] = file_digest(path)
        monkeypatch.setattr(custody, name[:-1].upper() + "_SHA", file_digest(path)["sha256"])

    def write(path, **kwargs):
        path.write_text(json.dumps(kwargs))
        return file_digest(path)["sha256"]

    release = write(tmp_path / "release.json", outputs=files)
    starts = np.r_[0, np.cumsum([30] + [2] * 1492 + [1] * 1478)]
    family = np.repeat(starts[:-1], np.diff(starts))
    fold = split.balance(family, ids)
    np.savez(split.INDEX, family=family, fold=fold)
    cuts = write(
        split.RECEIPT,
        split_source=file_digest(Path(split.__file__))["sha256"],
        index=file_digest(split.INDEX)["sha256"],
        support={"copy_owner_pairs": 0},
        scans=len(rows),
    )

    def repin(axis):
        path = domain / "domains.parquet"
        pl.DataFrame({"molecule_id": ["prefix", *axis], "source": [[]] + [["a"]] * len(ids)}).write_parquet(
            path
        )
        token = write(domain / "roles.json", release=release, labels=file_digest(path)["sha256"])
        monkeypatch.setattr(custody, "PINS", dict(release=release, cuts=cuts, domains=token))

    repin(ids.tolist())
    result = custody.load()
    np.testing.assert_array_equal(result.owner, ids)
    np.testing.assert_array_equal(result.family, family)
    repin(ids[::-1].tolist())
    with pytest.raises(ValueError, match="contributor order"):
        custody.load()
