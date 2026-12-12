"""Compare the clustered screen with an owner-by-owner oracle and attack temporary registers."""

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier

import numpy as np
import polars as pl
import pytest

from casmi.eval import cumulative as screen

# Deliberately interleaved families with different class counts and multiple owners
# within strata. The last resampling block has one draw.
IDS = [f"u{i}" for i in range(13)]
FAMILY = np.array(["z", "b", "a", "z", "c", "d", "b", "a", "z", "a", "c", "d", "b"])
MEMBER = np.array([True, False, True, True, True, False, True, False, False, False, False, True, True])
FIRST = np.array([1, 0, 0, -1, 0, 0.1, 0.5, 0.25, -0.5, 1, -1, 0, 1])
SECOND = np.array([0, 0.5, 0.5, 0.2, 1, -1, 0, 0, 1, 0, 0, 1, -1])


@pytest.fixture
def design():
    return screen.Design.build(IDS, FAMILY, MEMBER, draws=1025)


def test_joint_maximum_matches_explicit_whole_family_resampling(design):
    # Expand each draw back to owners, bypassing group totals and matrix products.
    values = np.column_stack([FIRST, SECOND])
    owners = [np.flatnonzero(name == FAMILY) for name in sorted(set(FAMILY))]

    def mixed_mean(rows):
        member = values[rows[MEMBER[rows]]]
        generated = values[rows[~MEMBER[rows]]]
        return 0.85 * member.mean(axis=0) + 0.15 * generated.mean(axis=0)

    point = mixed_mean(np.arange(len(IDS)))
    rng = np.random.Generator(np.random.PCG64(814037))
    picks = rng.integers(len(owners), size=(design.draws, len(owners)))
    samples = np.stack([mixed_mean(np.concatenate([owners[i] for i in draw])) for draw in picks])
    sd = samples.std(axis=0, ddof=1)
    expected = np.max(np.abs((samples - point) / sd), axis=1)
    sealed = replace(design, draw_sha=hashlib.sha256(picks.tobytes()).hexdigest())
    rows, maxima = sealed.measure({"first": FIRST, "second": SECOND})
    for i, name in enumerate(["first", "second"]):
        assert rows[name]["delta"] == pytest.approx(point[i], abs=1e-12)
        assert rows[name]["se"] == pytest.approx(sd[i], abs=1e-12)
    np.testing.assert_allclose(maxima, expected, atol=1e-12)
    with pytest.raises(ValueError, match="sequence"):
        replace(sealed, draws=design.draws - 1).measure({"first": FIRST})


def test_reject_draw_when_a_stratum_vanishes():
    # An all-member family and an all-masked family can yield a one-class draw.
    design = screen.Design.build(["a", "b"], ["f1", "f2"], [True, False], draws=128)
    with pytest.raises(ValueError, match="lost a class"):
        design.measure({"a": np.array([0.25, 0.5])})


def test_verify_prefix_on_every_read(monkeypatch, tmp_path, design):
    path = tmp_path / "prefix.json"
    payload = screen.encode(
        dict(
            roster=design.roster,
            families=design.families.tolist(),
            member=design.member.tolist(),
            rows={},
            maxima=[0.0] * screen.DRAWS,
        )
    )
    path.write_bytes(payload)
    monkeypatch.setattr(screen, "PREFIX_SHA", hashlib.sha256(payload).hexdigest())
    assert screen.load_design(path)[0].roster == design.roster
    path.write_bytes(payload.replace(b"0.0", b"1.0", 1))
    with pytest.raises(ValueError, match="changed cumulative"):
        screen.load_design(path)


@pytest.fixture
def journal(tmp_path):
    path = tmp_path / "isolated.sqlite"
    initial = np.zeros(100)
    screen.initialize(path, initial)
    return path, initial


@pytest.mark.parametrize(
    "corrupt",
    [
        "DELETE FROM grades WHERE key = 'a'",
        "UPDATE grades SET key = 'different' WHERE key = 'a'",
        "UPDATE grades SET body = CAST('{}' AS BLOB) WHERE key = 'a'",
        "UPDATE grades SET rowid = 9 WHERE key = 'a'",
        "UPDATE state SET maxima = zeroblob(length(maxima))",
        "UPDATE state SET n = n - 1",
        "UPDATE state SET tail = 'stale'",
        "DELETE FROM state",
        "INSERT INTO state SELECT * FROM state",
        "DROP TABLE state",
    ],
)
def test_reject_corruption_on_read_and_append(journal, corrupt):
    path, initial = journal
    for key in ("a", "b"):
        screen._journal(path, initial, key=key, body={"trial": key}, maxima=initial + 1)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(corrupt)
    with pytest.raises(ValueError):
        screen._journal(path, initial)
    with pytest.raises(ValueError):
        screen._journal(path, initial, key="c", body={"trial": "c"}, maxima=initial + 2)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM grades WHERE key = 'c'").fetchone() == (0,)


@pytest.mark.parametrize("truncate", [True, False])
def test_lost_history_never_restarts_the_search(journal, truncate):
    path, initial = journal
    screen._journal(path, initial, key="a", body={"trial": "a"}, maxima=initial + 3)
    if truncate:
        path.write_bytes(b"")
    else:
        path.unlink()
    for kwargs in ({}, {"key": "b", "body": {"trial": "b"}, "maxima": initial + 1}):
        with pytest.raises(ValueError, match="missing cumulative history"):
            screen._journal(path, initial, **kwargs)
    if not truncate:
        assert not path.exists()


def test_concurrent_graders_retain_the_union_of_extreme_draws(journal):
    path, initial = journal
    # Each new grade has only four extreme draws. Taking the larger of two
    # quantiles would give 0, whereas the quantile of the joint maximum is 3.
    ready = Barrier(2, timeout=5)

    def submit(i):
        maxima = initial.copy()
        maxima[i * 4 : i * 4 + 4] = 3
        ready.wait()
        return screen._journal(path, initial, key=str(i), body={"trial": i}, maxima=maxima)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(submit, range(2)))
    assert sorted(len(rows) for rows, _, _ in results) == [1, 2]
    rows, critical, _ = screen._journal(path, initial)
    assert set(rows) == {"0", "1"}
    assert critical == 3


def test_regrading_identical_summary_but_changed_owners_fails(monkeypatch, tmp_path, design):
    root = tmp_path / screen.ROOT
    root.mkdir(parents=True)
    prefix, initial = design.measure({"reference": SECOND})
    monkeypatch.setattr(screen, "load_design", lambda path: (design, prefix, initial))
    screen.initialize(root / "history.sqlite", initial)

    def submit(vector):
        return screen.record(tmp_path, IDS, MEMBER, "fixture", "base", "trial", {"change": vector})

    original = submit(FIRST)
    swapped = FIRST.copy()
    swapped[[0, 3]] = swapped[[3, 0]]  # Same class and family, different owner.
    old, new = [design.measure({"change": v}) for v in (FIRST, swapped)]
    np.testing.assert_allclose(old[1], new[1])
    assert old[0]["change"]["delta"] == new[0]["change"]["delta"]
    assert old[0]["change"]["se"] == new[0]["change"]["se"]
    with pytest.raises(ValueError, match="same receipts"):
        submit(swapped)
    assert submit(FIRST) == original
    report = screen.history(tmp_path)
    assert report["comparisons"] == 1
    assert report["as_of"] == original["as_of"]
    assert report["allow_promotion"] is False


def test_raw_compare_restores_exact_owner_order_before_registering(monkeypatch, tmp_path, design):
    from scripts.v33 import masked_replay as masked

    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    root = data / screen.ROOT
    root.mkdir(parents=True)
    blank = np.zeros(design.draws)
    screen.initialize(root / "history.sqlite", blank)
    monkeypatch.setattr(screen, "load_design", lambda _: (design, {}, blank))

    # One extra historical view must be removed. Serving sorted the remaining
    # queries by opaque ID, independently of the external judge's owner order.
    panel = pl.DataFrame({"uid": ["extra", *IDS], "family": ["extra", *FAMILY]})
    cells = {"v13_C1C2": np.r_[False, MEMBER], "c3": np.r_[False, ~MEMBER], "v13_C3": np.r_[True, ~MEMBER]}
    opaque = np.array([masked.opaque(uid) for uid in IDS])
    order = np.argsort(opaque)
    assert not np.array_equal(order, np.arange(len(IDS)))
    exact = pl.DataFrame({"id": opaque[order]})
    monkeypatch.setattr(masked, "population", lambda _: exact)
    monkeypatch.setattr(masked, "roster", lambda _: (panel, cells))
    monkeypatch.setattr(masked, "anchors", lambda *_: {})

    def release(name, roster):
        assert roster.equals(exact)
        rr = np.maximum(0, FIRST if name == "trial" else -FIRST)[order]
        return dict(
            policy=({}, "stack", "assets"),
            receipt=name,
            checkpoint=name,
            writer=None,
            n_writer_added=0,
            padding=0,
            empty_bags=0,
            rr=rr,
            reach=(rr > 0).astype(float),
        )

    monkeypatch.setattr(masked, "read_release", release)
    report = masked.compare("control", "trial")
    result = report["cumulative"]
    registered = screen.history(data)["runs"][result["comparison"]]
    assert registered["kind"] == "raw/weights"
    assert registered["rows"]["rr"]["grade"] == hashlib.sha256(FIRST.astype("<f8").tobytes()).hexdigest()
    assert result["scores"]["rr"]["delta"] == pytest.approx(
        report["rr"]["contrasts"]["trial - control"]["exact"]["delta"]
    )
