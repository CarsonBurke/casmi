"""TRAIN-only fixtures with native keyed stores and independent physical routes."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_discovery_panel_inner import OWNERS, _digest
from test_discovery_panel_inner import synthetic as synthetic

from casmi.chem import MetricKeys
from casmi.structure.graph import DrawnCache
from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_capacity_cohort as source
from scripts.discovery import panel_inner as inner
from scripts.discovery import panel_nested as nested
from scripts.discovery import panel_nested_features as features
from scripts.discovery import panel_spectra as spectra
from scripts.discovery import panel_targets as targets
from scripts.discovery import panel_targets_issue as issue

NAMES = ["C" * i for i in range(1, 9)]
KEYS = [c * 14 for c in "ABCDEFGH"]


def _setup(monkeypatch, defect=None):
    monkeypatch.setattr(targets, "ROOT", Path("release"))
    monkeypatch.setattr(source, "ROUTE", Path("routes"))
    source.ROUTE.mkdir()
    ids = np.arange(1, 10, dtype="<u4")
    names = NAMES.copy()
    if defect == "truncated":
        names[-1] = "C" * 158
    # Owner nine and scan 10 are outside TRAIN. They deliberately have no valid targets.
    pl.DataFrame(dict(mol_id=ids, smiles=names + [None])).reverse().write_parquet(spectra.STRUCTURES)
    monkeypatch.setattr(allowed, "STRUCTURES_SHA", _digest(spectra.STRUCTURES))
    (allowed.ROOT / allowed.RECEIPT).write_bytes(allowed._receipt())
    keys = KEYS.copy()
    if defect == "long_key":
        keys[-1] += "Y"
    if defect == "swapped":
        keys.reverse()
    if defect == "collision":
        keys[-1] = keys[0]
    qids = ids.astype(np.int64)
    if defect == "missing":
        qids[0] = 9
    pl.DataFrame(dict(qid=qids, metric_key=keys + [None])).reverse().write_parquet(
        source.ROUTE / "keys.parquet"
    )
    by_scan = [keys[o - 1] for o in OWNERS] + [None]
    if defect == "scan_key":
        by_scan[0] = keys[-1]
    positions = list(range(len(by_scan)))
    if defect == "scan_id":
        positions.reverse()
    pl.DataFrame(
        dict(scan=positions, mol_id=[*OWNERS.tolist(), 9], metric_key=by_scan)
    ).reverse().write_parquet(source.ROUTE / "routes.parquet")
    manifest = source.ROUTE / "manifest.json"
    outputs = {p.name: dict(sha256=_digest(p)) for p in source.ROUTE.glob("*.parquet")}
    manifest.write_text(json.dumps(dict(outputs=outputs)))
    monkeypatch.setattr(source, "MANIFEST", _digest(manifest))
    graph = DrawnCache(Path(targets.GRAPH))
    metric = MetricKeys(Path("metric"))
    monkeypatch.setattr(issue, "graph_cache", lambda: graph)
    monkeypatch.setattr(issue, "MetricKeys", lambda: metric)
    m = 7 if defect == "metric" else 8
    metric.add(NAMES[:m], {"key": np.array((keys if defect == "collision" else KEYS)[:m], "S14")})
    n = 7 if defect == "graph" else 8
    status = np.zeros(n, dtype="u1")
    status[0] = int(defect == "unsupported")
    graph.add(
        list(reversed(NAMES[:n])),
        dict(
            status=status,
            atom=np.zeros((n, 9), np.int8),
            bond=np.zeros((0, 2), np.uint8),
            bond_feat=np.zeros((0, 3), np.int8),
        ),
        dict(atom_off=np.ones(n, np.int64), bond_off=np.zeros(n, np.int64)),
    )


def _load(monkeypatch):
    _setup(monkeypatch)
    monkeypatch.setattr(targets, "RECEIPT_SHA", issue.prepare())
    issue.publish()
    return targets.load()


def test_positive_release_and_nested_indices(monkeypatch):
    t = _load(monkeypatch)
    assert t.keys.tolist() == [v.encode() for v in KEYS]
    assert t.smiles.tolist() == [v.encode() for v in NAMES]
    assert t.rows.tolist() == list(reversed(range(8)))
    assert t.sha256 == targets.RECEIPT_SHA
    assert t.indices([1, 3, 1]).tolist() == [0, 2, 0]
    for invalid in ([], [0], [9], [1.5], [True], [-1], [2**32 + 1]):
        with pytest.raises(ValueError):
            t.indices(invalid)
    for name in targets.LAYOUT:
        a = getattr(t, name)
        with pytest.raises(ValueError):
            a.setflags(write=True)
        assert getattr(t, name) is not a
    cyclic = tuple(inner.Split(i, (i + 1) % 5) for i in range(5))
    for plan in (nested.Plan(), nested.Plan(cyclic)):
        for teacher in plan.teachers:
            idx = t.teacher(plan, teacher)
            assert np.array_equal(t.owners[idx], np.unique(plan.fit_rows(teacher)[:, 1]))
            assert not np.isin(t.fold[idx], teacher).any()
        for split in plan.splits:
            r = split.receiver
            result = t.for_plan(plan, r)
            ids, keys = result["targets"]
            assert np.array_equal(ids, np.unique(plan.ranker_rows(r, "fit")[:, 1]))
            assert np.array_equal(keys, t.keys[t.indices(ids)])
            assert result["expected_targets"] == features.target_pin(plan, r, "fit", ids, keys)
            for role in ("receiver", "selection"):
                with pytest.raises(ValueError, match="only ranker fit"):
                    t.for_plan(plan, r, role)


@pytest.mark.parametrize(
    ("defect", "match"),
    [
        ("missing", "incomplete"),
        ("scan_id", "physical routes"),
        ("scan_key", "conflicting scan"),
        ("swapped", "different_metric"),
        ("long_key", "malformed metric"),
        ("truncated", "truncated drawing"),
        ("collision", "duplicate keys"),
        ("graph", "missing_graph"),
        ("metric", "missing_metric"),
        ("unsupported", "unsupported_graph"),
    ],
)
def test_missing_and_misassigned_targets(monkeypatch, defect, match):
    _setup(monkeypatch, defect)
    with pytest.raises(ValueError, match=match):
        issue.prepare()
    assert not issue._pending().exists()
    assert not targets.ROOT.exists()


def test_changed_inputs_and_replacement(monkeypatch):
    _setup(monkeypatch)
    digest = issue.prepare()
    assert not targets.ROOT.exists()
    monkeypatch.setattr(targets, "RECEIPT_SHA", "0" * 64)
    with pytest.raises(ValueError, match="receipt"):
        issue.publish()
    monkeypatch.setattr(targets, "RECEIPT_SHA", digest)
    issue.publish()
    with pytest.raises(ValueError, match="existing"):
        issue.prepare()
    with monkeypatch.context() as p:
        p.setattr(inner, "ASSIGNMENT_SHA", "0" * 64)
        with pytest.raises(ValueError, match="parents|parent pins"):
            targets.load()
    raw = targets.ROOT / "targets.npz"
    raw.write_bytes(b"altered")
    with pytest.raises(ValueError, match="targets or parent"):
        targets.load()
    (targets.ROOT / "receipt.json").write_bytes(targets._receipt(raw.read_bytes()))
    with pytest.raises(ValueError, match="receipt"):
        targets.load()
