"""Synthetic full-grid controls for the frozen-evidence replay."""

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.v34 import serving
from casmi.v35.choice import ARMS, PeakCompetition
from casmi.v35.ranking import Ranking
from scripts.v34 import slate_model
from scripts.v35 import issue, slates
from scripts.v35 import live_replay as replay


def fixture():
    rows = np.array([2, 7, 3, 2, 7])
    g = np.arange(20, dtype=np.float32).reshape(5, 4) / 20
    lengths = np.array([1, 1, 2, 0, 0])
    obs = np.ones((lengths.sum(), 16), dtype=np.float32)
    obs[:, 6] = 0
    obs[:, 14:] = np.repeat(g[:, 1::-1], lengths, axis=0)
    data = {"start": np.array([0, 2, 3, 5]), "ion_off": np.r_[0, lengths.cumsum()], "global": g, "obs": obs}
    issuer = SimpleNamespace(names=["a", "b"], beta=np.array([1.0, 2.0]), shared=np.array([True, False]))
    nodes = issuer, np.arange(5, dtype=float), np.arange(10, dtype=float).reshape(5, 2)
    return replay.Archive(data, rows, nodes)


class Store:
    status = np.zeros(8, np.int8)

    def __len__(self):
        return len(self.status)


@pytest.mark.parametrize("workers", [1, 2])
def test_cached_graph_path_agrees_with_independent_scan_major_control(monkeypatch, workers):
    monkeypatch.setattr(serving, "grant", lambda: workers)
    monkeypatch.setattr(serving, "_MIN_EDGES", 1)
    archive = fixture()
    buf = io.BytesIO()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37244)
        torch.save({a: PeakCompetition(a).state_dict() for a in ARMS}, buf)
    raw = buf.getvalue()
    reader = replay.live_reader.LiveReader(archive.context("cpu"), raw, hashlib.sha256(raw).hexdigest())
    keys = np.array(["A", "B", "C"])
    direct = np.array([1.0, 2.0, 3.0])
    actual = reader.score_packed(
        Store(), SimpleNamespace(kept=range(3)), [[1], [2, 0]], [0, 1, 1], [3, 7, 2], keys=keys, direct=direct
    )
    assert archive.seen.all() and archive.blocks == [[5, 4]]
    np.testing.assert_array_equal(actual.scores["n_scans"], [1, 2, 2])
    neural = issue.score(reader.models, archive.data, "cpu")
    off, order = np.array([0, 1, 3, 5]), np.array([2, 4, 1, 3, 0])
    ref = slates.means(neural, off, order)
    nodes = slate_model.readout(archive.issuer, archive.raw, archive.basis_values)
    ref.update({name: slate_model.aggregate(v, off, order) for name, v in nodes.items()})
    report = replay.compare(ref, actual.scores, np.array([0, 1, 3]), keys, direct, actual.ranking)
    for d in report.values():
        assert d["max_abs"] == d["changed_groups"] == d["top25_positions"] == 0


def test_archive_rejects_split_repeated_or_absent_pairs():
    archive = fixture()

    def project(ids, rows):
        return archive.forward(
            None,
            None,
            None,
            np.array(ids),
            np.array(rows),
            "cpu",
            graph_first=True,
            fragments=131071,
            instances=511,
        )

    with pytest.raises(ValueError, match="foreign"):
        project([0], [archive.stride])
    with pytest.raises(ValueError, match="missing"):
        project([0], [3])
    with pytest.raises(ValueError, match="split"):
        project([0], [2])
    project([0, 0], [2, 7])
    with pytest.raises(ValueError, match="repeated"):
        project([0, 0], [2, 7])


def test_rank_check_exposes_cutoff_tie_break_even_below_float_tolerance():
    ref = -np.arange(27, dtype=float)
    ref[25] = ref[24]
    changed = ref.copy()
    changed[25] = np.nextafter(ref[24], np.inf)
    args = (
        {"full": ref},
        {"full": changed},
        np.array([0, 27]),
        np.array([f"K{i:02d}" for i in range(27)]),
        ref,
    )
    check = replay.compare(*args)["full"]
    assert 0 < check["max_abs"] < 1e-11
    assert check["changed_groups"] == check["broken_ties"] == check["top25_positions"] == 1
    assert check["first_differing_rank"] == 25
    with pytest.raises(ValueError, match="axes"):
        replay.compare(*args, Ranking(ref, np.array([0.0]), np.array([0, 25])))
