"""Every calibrated coordinate against a direct edge solve on a tiny ragged grid."""

import hashlib
import json

import numpy as np
import pytest

from scripts.v33 import issue_physical as issue
from scripts.v34 import slate_model as model


@pytest.fixture()
def issuer(monkeypatch):
    channels = issue._reduce(np.empty((0, 2, 16)), np.zeros((1, 2, 4)), np.array([0]))
    rng = np.random.default_rng(36788)
    # Shuffle columns to catch any implicit dependence on storage order.
    data = dict(
        schema=issue.SCHEMA,
        forward=issue.FORWARD,
        columns=["raw", *rng.permutation(list(channels)[1:]).tolist()],
        scale=np.geomspace(0.002, 4, len(channels)).tolist(),
        beta=rng.normal(size=len(channels)).tolist(),
    )
    content = json.dumps(data).encode()
    monkeypatch.setattr(issue, "PACKAGE", hashlib.sha256(content).hexdigest())
    return issue.PhysicalIssuer(content)


def sample():
    rng = np.random.default_rng(214)
    ids = np.repeat([2, 6, 12, 13, 21], [3, 7, 1, 2, 3])
    rows = rng.permutation(len(ids))
    sizes = np.repeat([0, 48, 1, 2, 8], [3, 7, 1, 2, 3])
    off = np.r_[0, sizes.cumsum()]
    g = rng.normal(size=(len(ids), 4)).astype("f")
    obs = rng.normal(size=(off[-1], 16)).astype("f")
    obs[:, [1, 4]] = abs(obs[:, [1, 4]])
    obs[:, 2] *= 16
    obs[:, 9] *= 8
    obs[:, 0] = rng.random(size=len(obs)) < 0.8
    obs[::7, 4] = 0
    obs[:, 6] = obs[:, 4] == 0
    obs[:, 14:] = np.repeat(g[:, 1::-1], sizes, axis=0)
    weights = rng.random(48)
    weights[::9] = 0
    for start, end in zip(off[:-1], off[1:], strict=True):
        obs[start:end, 7] = weights[: end - start]
    obs[1, 7] += 1e-7  # Aggregation uses the pair's weight mean.
    return ids, rows, off, obs, g


def solve(issuer, off, obs, g, indices):
    """Independent edge incidence matrix with Moore–Penrose solution."""
    n = len(indices)
    i, j = np.triu_indices(n, 1)
    which = indices[np.column_stack((i, j))]
    k = np.diff(off)[indices[0]]
    a = obs[off[which, None] + np.arange(k)].transpose(0, 2, 1, 3).reshape(-1, 2, 16)
    margins = issuer.score(a, g[which], np.arange(len(i) + 1) * k)
    columns = issue._reduce(a, g[which], np.full(len(i), k))
    z = np.column_stack([columns[key] for key in issuer.names])
    z = np.clip(z / issuer.scale, -8, 8)
    incidence = np.eye(n)[i] - np.eye(n)[j]
    inverse = np.linalg.pinv(incidence)
    return {k: inverse @ v for k, v in margins.items()}, inverse @ z, margins["conditional"]


@pytest.mark.slow(reason="First Numba specialization compiles the fused pair reducer")
def test_all_channels_agree_with_explicit_lstsq_including_empty_and_singleton(issuer):
    ids, rows, off, obs, g = sample()
    widths = np.unique(ids, return_counts=True)[1]
    margins = np.empty((widths * (widths - 1) // 2).sum())
    raw, z = model.basis(issuer, ids, rows, off, obs, g, margins=margins)
    scores = model.readout(issuer, raw, z)
    direct = []
    for sid in np.unique(ids):
        indices = np.flatnonzero(ids == sid)
        indices = indices[np.argsort(rows[indices])]
        if len(indices) == 1:
            assert not z[indices].any() and not raw[indices].any()
            continue
        expected, coord, edges = solve(issuer, off, obs, g, indices)
        direct.append(edges)
        np.testing.assert_allclose(z[indices], coord, atol=1e-12, rtol=0)
        for key, v in expected.items():
            np.testing.assert_allclose(scores[key][indices], v, atol=1e-11, rtol=0)
    assert np.any(scores["conditional"][ids == 2] != 0)  # whole-scan evidence survives
    assert np.any(scores["shared"] != scores["conditional"])
    np.testing.assert_allclose(margins, np.concatenate(direct), atol=1e-11, rtol=0)


def test_scan_isolation_and_arbitrary_graph_order(issuer):
    ids, rows, off, obs, g = sample()
    all_values = model.potentials(issuer, ids, rows, off, obs, g)
    perm = np.flatnonzero(ids == 6)[::-1]
    obs_idx = off[perm, None] + np.arange(48)
    sub = model.potentials(
        issuer, ids[perm], rows[perm], np.arange(len(perm) + 1) * 48, obs[obs_idx].reshape(-1, 16), g[perm]
    )
    for key, v in sub.items():
        np.testing.assert_allclose(v, all_values[key][perm], atol=1e-12, rtol=0)


def test_reject_mixed_graphs_and_observations(issuer):
    ids, rows, off, obs, g = sample()
    with pytest.raises(ValueError, match="edge"):
        model.basis(issuer, ids, rows, off, obs, g, margins=np.empty(1))
    with pytest.raises(ValueError, match="grid"):
        model.basis(issuer, ids, rows, off[:-1], obs, g)
    rows[0] = rows[1]
    with pytest.raises(ValueError, match="distinct"):
        model.basis(issuer, ids, rows, off, obs, g)
    ids, rows, off, obs, g = sample()
    obs[1, 7] += 0.1
    with pytest.raises(ValueError, match="observations"):
        model.basis(issuer, ids, rows, off, obs, g)
    obs[1, 7] = obs[49, 7]
    obs[45, 14] += 1
    with pytest.raises(ValueError, match="observations"):
        model.basis(issuer, ids, rows, off, obs, g)


def test_mean_keeps_empty_slots_and_all_scans():
    slots = np.array([0, 0, 2, 2, 5, 5])
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    idx = np.array([4, 1, 2, 0, 3])
    expected = np.array([np.nan, 3.5, np.nan, 8 / 3, np.nan])
    np.testing.assert_allclose(model.aggregate(v, slots, idx), expected)
    assert np.isnan(model.aggregate(v, np.array([0, 0]), idx[:0])[0])
    with pytest.raises(ValueError, match="slot"):
        model.aggregate(v, slots, idx + 1)
    with pytest.raises(ValueError, match="slot"):
        model.aggregate(v, np.array([0, 2, 1, 5]), idx)


def test_issuer_signs_only_named_inference_axes(issuer, tmp_path, monkeypatch):
    from scripts.v34 import slate_model_issue as cli

    ids, rows, off, obs, g = sample()
    slot_off = np.arange(len(ids) + 1)
    data = dict(scan_ids=ids, rows=rows, off=off, slot_off=slot_off, slot_instance=np.arange(len(ids)))
    evidence = {"obs": obs, "global": g}
    dest = tmp_path / "model"
    calibration = tmp_path / "conditional.json"
    calibration.write_bytes(issuer.package)
    monkeypatch.setattr(cli, "OUTPUT", dest)
    monkeypatch.setattr(cli, "CALIBRATION", calibration)
    monkeypatch.setattr(cli, "axes", lambda: (data, "slots"))
    monkeypatch.setattr(cli.slate_physics, "load", lambda *args: evidence)
    cli.issue("physics")
    receipt = json.loads((dest / "receipt.json").read_bytes())
    assert receipt["schema"] == cli.SCHEMA
    assert receipt["slots"] == "slots" and receipt["physics"] == "physics"
    assert receipt["allow_promotion"] is False and receipt["direction"] == "higher"
    assert receipt["calibration"] == issue.PACKAGE
    assert receipt["projection"] == cli.PROJECTION
    assert receipt["arms"] == ["raw", "conditional", "shared"]
    assert receipt["scored"] == len(ids)
    assert cli.digest(dest / "scores.npz") == receipt["predictions"]
    assert receipt["files"].keys() == {"basis.npy", "edges.npy", "forward.npy"}
    for name, sha in receipt["files"].items():
        assert cli.digest(dest / name) == sha
    with np.load(dest / "scores.npz") as scores:
        for k, v in model.potentials(issuer, ids, rows, off, obs, g).items():
            np.testing.assert_array_equal(v, scores[k])
    with pytest.raises(FileExistsError):
        cli.issue("physics")


def test_domain_update_reprojects_only_affected_scans(issuer):
    from scripts.v34 import slate_model_domains as domains

    # Six three-graph scans. Two noncontiguous corrected blocks include the empty scan.
    rng = np.random.default_rng(38)
    ids, rows = np.repeat(np.arange(6), 3), np.tile(np.arange(3), 6)
    lengths = np.repeat([0, 4, 3, 6, 2, 1], 3)
    off = np.r_[0, lengths.cumsum()]
    obs = np.zeros((off[-1], 16), np.float32)
    obs[:, 0], obs[:, 1], obs[:, 4], obs[:, 7] = 1, 0.75, 0.3, 0.5
    obs[:, 9] = rng.normal(0, 3, len(obs))
    g = rng.normal(size=(len(ids), 4)).astype("f")
    obs[:, 14:] = np.repeat(g[:, 1::-1], lengths, axis=0)
    margins = np.empty(18)
    raw, basis = model.basis(issuer, ids, rows, off, obs, g, margins=margins)
    arrays = {"forward.npy": raw, "basis.npy": basis, "edges.npy": margins}
    slot_off = np.arange(0, 19, 2)
    instance = np.arange(18).reshape(3, 2, 3).transpose(0, 2, 1).ravel()
    d = dict(scan_ids=ids, rows=rows, off=off, slot_off=slot_off, slot_instance=instance)
    changed = np.array([True, True, False, False, False, True])
    g[changed[ids], 0] += np.tile(np.array([3, 2, 1]), 3)
    obs[:, 14:] = np.repeat(g[:, 1::-1], lengths, axis=0)
    obs[np.repeat(changed[ids], lengths), 9] *= -1
    expected = np.empty(18)
    control = model.basis(issuer, ids, rows, off, obs, g, margins=expected)
    # Poison the unchanged rows. A full recomputation would now fail.
    g[~changed[ids]] = np.nan
    scores, slots, info = domains.update(issuer, d, {"obs": obs, "global": g}, changed, arrays)
    assert info == dict(scans=3, instances=9, edges=9, slots=6)
    np.testing.assert_array_equal(slots, np.repeat([True, False, True], 3))
    np.testing.assert_array_equal(margins, expected)
    for actual, want in zip((raw, basis), control, strict=True):
        np.testing.assert_array_equal(actual, want)
    for k, v in model.readout(issuer, *control).items():
        np.testing.assert_array_equal(scores[k], model.aggregate(v, slot_off, instance))
    with pytest.raises(ValueError, match="order"):
        domains.update(issuer, d, {"obs": obs, "global": g}, changed[:-1], arrays)
