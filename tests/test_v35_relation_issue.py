"""Synthetic model issuance. No historical arrays, trained weights or labels."""

import json

import numpy as np
import pytest
import torch

from casmi.v35.relational import ARMS
from scripts.v35 import hold, provenance, relation_fit, relation_issue, slates, train


def fixture():
    # Equal global rows force the ion-byte fallback for the first two scans.
    # Include exact duplicates, distinct signed zeros and a global-only scan.
    g = np.zeros((10, 4), "f")
    g[[3, 7], 1] = -0.0
    g[8:, 0] = [2, -1]
    obs = np.zeros((16, 16), "f")
    obs[:, 7] = 0.25
    obs[:, 1] = np.repeat(np.array([1, 2, 3, 4, 1, 1, 5, 4]) / 8, 2)
    obs[1::2, 2] = np.arange(8)
    obs[10:12] = obs[8:10]
    return {
        "start": np.array([0, 4, 8, 10]),
        "ion_off": np.minimum(np.arange(11) * 2, len(obs)),
        "obs": obs,
        "global": g,
    }


def test_physical_sort_resolves_collisions_without_candidate_or_query_ids():
    data = fixture()
    original, order = relation_issue.canonical(data)
    # Change both scan order and the address of every candidate.
    p = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0])
    shuffled = dict(
        data,
        start=np.array([0, 2, 6, 10]),
        ion_off=np.maximum(np.arange(11) - 2, 0) * 2,
        obs=data["obs"].reshape(8, 2, 16)[::-1].reshape(16, 16),
    )
    shuffled["global"] = data["global"][p]
    other, _ = relation_issue.canonical(shuffled)
    for key in data:
        assert original[key].tobytes() == other[key].tobytes()
    for k, index in enumerate(order):
        a, b = original["ion_off"][k : k + 2]
        i, j = data["ion_off"][index : index + 2]
        np.testing.assert_array_equal(original["obs"][a:b], data["obs"][i:j])


def test_processor_rejects_partial_unexpected_or_nonfinite_arrays():
    data = fixture()
    wrong = data["ion_off"].copy()
    wrong[1] += 1
    for broken in (dict(data, target=None), dict(data, ion_off=wrong)):
        with pytest.raises(ValueError):
            relation_issue.canonical(broken)
    data["obs"][0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        relation_issue.canonical(data)


def test_one_ulp_order_drift_or_replaced_physical_tape_cannot_publish():
    a = dict.fromkeys(ARMS, np.ones(2))
    b = dict(a, paired=np.array([1.0, np.nextafter(1.0, 2.0)]))
    with pytest.raises(ValueError, match="paired"):
        relation_issue._proof((a, "x"), (b, "x"))
    with pytest.raises(ValueError, match="physical"):
        relation_issue._proof((a, "x"), (a, "y"))


def _setup(root, monkeypatch):
    data = fixture()
    path = root / "fit"
    path.mkdir()
    monkeypatch.setattr(relation_issue, "ROOT", root)
    monkeypatch.setattr(relation_fit, "OUTPUT", path)
    models, initial = relation_fit.initialize()
    torch.save({k: m.state_dict() for k, m in models.items()}, path / "weights.pt")
    meta = dict(
        relation_fit.contract(),
        initial=initial,
        weights=train.sha(path / "weights.pt"),
        stats=dict.fromkeys(ARMS, {}),
    )
    (path / "receipt.json").write_text(json.dumps(meta))

    def held(second, *, uniform, grid_sha):
        assert uniform and grid_sha == provenance.HELD
        _, _, arrays = hold.anonymous.inputs(data, second)
        return {k: v.copy() for k, v in zip(("start", "ion_off", "obs", "global"), arrays, strict=True)}

    monkeypatch.setattr(relation_issue, "HELD_SHAPE", (3, 10, 16))
    monkeypatch.setattr(hold, "held", held)
    monkeypatch.setattr(hold, "_start", lambda: data["start"])
    monkeypatch.setattr(hold, "_validate", np.asarray)
    monkeypatch.setattr(slates, "transfer", fixture)
    for name, size in dict(SCANS=3, INSTANCES=10, PEAKS=16, SLOTS=6).items():
        monkeypatch.setattr(slates, name, size)
    ptr = np.array([0, 2, 4, 6, 8, 9, 10])
    order = np.array([0, 4, 1, 5, 2, 6, 3, 7, 8, 9])
    monkeypatch.setattr(slates, "assignment", lambda: (ptr, order, "fixture"))
    return train.sha(path / "receipt.json")


def test_two_permutations_signed_issue_shared_model_and_unweighted_direct_means(tmp_path, monkeypatch):
    fit = _setup(tmp_path, monkeypatch)
    receipts = relation_issue.run(fit, "cpu")
    for key, sha in receipts.items():
        path = tmp_path / key
        assert train.sha(path / "receipt.json") == sha
        meta = json.loads((path / "receipt.json").read_text())
        assert meta["fit"] == fit and meta["allow_promotion"] is False
        assert meta["dependencies"] == relation_issue.dependencies()
        assert meta["max_permutation"] == dict.fromkeys(ARMS, 0.0)
        assert meta["weak_order"] is True and meta["empty"] == 0
        assert meta["scores" if key == "held" else "predictions"] == train.sha(path / "scores.npz")
    with (
        np.load(tmp_path / "held/scores.npz") as held,
        np.load(tmp_path / "slate/scores.npz") as direct,
    ):
        assert tuple(held.files) == ARMS
        assert direct.files == ["relation_" + a for a in ARMS]
        for arm in ARMS:
            x = held[arm]
            assert x.dtype == np.float64 and x[4] == x[5] and x[8] > x[9]
            expected = np.r_[(x[:4] + x[4:8]) / 2, x[8:]]
            np.testing.assert_array_equal(direct["relation_" + arm], expected)
    with pytest.raises(ValueError, match="already issued"):
        relation_issue.run(fit, "cpu")


def test_wrong_fit_or_failed_second_projection_leaves_neither_tape(tmp_path, monkeypatch):
    fit = _setup(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="input changed"):
        relation_issue.run("0" * 64, "cpu")
    monkeypatch.setattr(slates, "transfer", lambda: dict(fixture(), label=0))
    with pytest.raises(ValueError, match="unexpected inference fields"):
        relation_issue.run(fit, "cpu")
    assert not (tmp_path / "held").exists() and not (tmp_path / "slate").exists()
