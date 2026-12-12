"""Check exactly what crosses from authenticated files into the V34 reader."""

import json

import numpy as np
import polars as pl
import pytest
import torch

from casmi.v34.response import ResponseReader
from scripts.v34 import finalists
from scripts.v34 import fit_response as fit


def _issue(root, arrays, **meta):
    root.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, value in arrays.items():
        path = root / f"{key}.npy"
        np.save(path, value, allow_pickle=False)
        files[path.name] = fit.digest(path)
    receipt = root / "receipt.json"
    receipt.write_text(json.dumps(dict(files=files, **meta)))
    return fit.digest(receipt)


def _bundle(root, patch, *, attack=None):
    """Keep the real cardinality checks and issue tiny ragged scans under synthetic digests."""
    root.mkdir()
    index = np.arange(16850)
    fold = index % 4 + 1
    fold[np.linspace(0, len(index) - 1, 3204, dtype=int)] = 0
    pairs = pl.DataFrame(
        dict(
            s=2 * index,
            t=2 * index + 1,
            row_x=index,
            row_y=index + len(index),
            fold=fold,
            component=index,
            similarity=(index % 11) / 10,
        )
    )
    path = root / "pairs.parquet"
    pairs.write_parquet(path)
    pair_sha = fit.digest(path)
    patch.setattr(fit, "PAIRS", path)
    patch.setattr(fit, "ROSTER_SHA", fit.holdout_roster(pairs.filter(pl.col("fold") == 0)))
    for name in ("BASE", "INTENSITY", "PHYSICS", "EDIT"):
        patch.setattr(fit, name, root / name)

    # The first peak belongs to a diagnostic query. It is also the physical
    # address used for padding every short scan, including training scans.
    lengths = np.repeat((fold == 0).astype(int), 2)
    lengths[:8] = [48, 1, 3, 0, 2, 3, 1, 4]
    off = np.r_[0, lengths.cumsum()]
    owner = np.repeat(np.arange(len(lengths)), lengths)
    held = fold[owner // 2] == 0
    n = len(owner)
    patch.setattr(fit, "N_IONS", n)
    rng = np.random.default_rng(407)
    x = rng.standard_normal((n, 2, 78), dtype=np.float32)
    q = rng.standard_normal((n, 8), dtype=np.float32)
    physics = rng.standard_normal((n, 2, 16), dtype=np.float32)
    edit = rng.standard_normal((n, 2, 32), dtype=np.float32)
    y = np.where(np.arange(n) % 3, owner % 2, 2)
    prior = rng.standard_normal(n, dtype=np.float32)
    valid = ~held & (y == 2)
    ratio = valid * rng.standard_normal(n, dtype=np.float32)
    if attack == "labels":
        y[held] = np.where(y[held] == 2, owner[held] % 2, 2)
        prior += 100
    if attack == "held_intensity":
        ratio[0] = 3
    if attack == "held_validity":
        valid[0] = True
    if attack == "unshared":
        y[valid] = owner[valid] % 2
    base = _issue(fit.BASE, dict(x=x, q=q, off=off, y=y, prior=prior), pairs=pair_sha)
    intensity = _issue(fit.INTENSITY, dict(ratio=ratio, valid=valid))
    phys_sha = _issue(fit.PHYSICS, dict(obs=physics), response=base, pairs=pair_sha)
    edit_sha = _issue(
        fit.EDIT, dict(obs=edit), parent=base, pairs="stale" if attack == "ancestry" else pair_sha
    )
    patch.setattr(fit, "INPUT_SHA", base)
    patch.setattr(fit, "RATIO_SHA", intensity)
    if attack == "receipt":
        (fit.BASE / "receipt.json").write_text("{}")
    if attack == "file":
        (fit.EDIT / "obs.npy").write_bytes(b"replacement")
    return (phys_sha, edit_sha), (off, q, dict(paths=x, physics=physics, edit=edit)), held


def _guard_transfer(convert, held):
    """Catch even transient tensors that never make it into Evidence or targets."""

    def checked(array, *args, **kwargs):
        if isinstance(array, np.ndarray) and array.shape == held.shape:
            neutral = 2 if array.dtype.kind in "iu" else 0
            assert np.all(array[held] == neutral), "Raw per-peak supervision crossed into Torch"
        return convert(array, *args, **kwargs)

    return checked


def test_reissuing_held_labels_and_all_prior_logits_changes_only_archived_comparator(tmp_path, monkeypatch):
    signatures, raw, held = _bundle(tmp_path / "original", monkeypatch)
    data, norm, targets, mask, baseline = fit.load_inputs("cpu", *signatures)
    changed, _, _ = _bundle(tmp_path / "counterfactual", monkeypatch, attack="labels")
    with monkeypatch.context() as guard:
        for name in ("from_numpy", "as_tensor", "tensor"):
            guard.setattr(torch, name, _guard_transfer(getattr(torch, name), held))
        other, other_norm, other_targets, other_mask, changed_baseline = fit.load_inputs("cpu", *changed)
    np.testing.assert_allclose(changed_baseline, baseline + 100, atol=1e-5)
    torch.testing.assert_close((other_norm, other_targets, other_mask), (norm, targets, mask), rtol=0, atol=0)
    y, ratio, shared, _ = targets
    assert (y[held] == 2).all() and not ratio[held].any() and not shared[held].any()
    assert shared.any() and (y[~held] < 2).any()

    # Deployment has only query observations and stored normalization.
    deployed = finalists.project(*raw, norm)
    ids = torch.tensor([2, 3, 0, 5, 1, 2])
    for arm in fit.ARMS:
        view = data.select(arm)
        inputs, index = view.inputs(ids)
        assert not inputs[-1][1].any() and (index[~inputs[-1]] == 0).all()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(81)
            reader = ResponseReader(
                view.features.shape[-1], width=16, layers=0 if arm == "independent" else 2
            )
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            expected = reader(*inputs)
            for source in (other, deployed):
                candidate = source.select(arm)
                assert candidate.sections == view.sections
                assert torch.equal(candidate.features, view.features) and torch.equal(
                    candidate.query, view.query
                )
                projected, rows = candidate.inputs(ids)
                torch.testing.assert_close((projected, rows), (inputs, index), rtol=0, atol=0)
                torch.testing.assert_close(reader(*projected), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "attack,reason",
    [
        ("receipt", "Unexpected projection"),
        ("file", "Unexpected digest"),
        ("ancestry", "same projection"),
        ("held_intensity", "Supervision mask"),
        ("held_validity", "Supervision mask"),
        ("unshared", "Supervision mask"),
    ],
)
def test_fail_closed_before_model_inputs(tmp_path, monkeypatch, attack, reason):
    signatures, _, _ = _bundle(tmp_path / "packet", monkeypatch, attack=attack)
    with pytest.raises(ValueError, match=reason):
        fit.load_inputs("cpu", *signatures)


def test_transfer_preflight_can_only_open_observations(tmp_path, monkeypatch):
    """Use the real transfer reader up to the geometry check, before any CUDA work."""
    for name in ("EDIT", "PHYSICS", "OUTPUT"):
        monkeypatch.setattr(finalists, name, tmp_path / name)
    monkeypatch.setattr(finalists, "ROOT", tmp_path)
    channels = dict(obs_channels=["peak"], global_channels=["ll_fwd", "ll_obs"])
    edit = _issue(finalists.EDIT, {}, names=["bond"])
    physics = _issue(finalists.PHYSICS, {}, **channels)
    model = _issue(finalists.OUTPUT, {}, physics_sha256=physics, edit_sha256=edit)
    base = _issue(tmp_path / "v34_transfer_20261211", dict(off=[0, 1], q=[[0] * 8], x=[0]))
    p = _issue(
        tmp_path / "v34_physics_transfer_20261211",
        {"obs": [0], "global": [0]},
        response=base,
        training=physics,
        **channels,
    )
    e = _issue(tmp_path / "v34_edit_transfer_20261211", dict(obs=[0]), parent=base, names=["bond"])
    for name, value in dict(MODEL=model, TRANSFER=base, PHYSICS_TRANSFER=p, EDIT_TRANSFER=e).items():
        monkeypatch.setattr(finalists, name, value)
    opened = []
    load = np.load

    def record(path, **kwargs):
        opened.append(path.name)
        return load(path, **kwargs)

    monkeypatch.setattr(np, "load", record)
    with pytest.raises(ValueError, match="Unexpected transfer panel"):
        finalists.issue()
    assert sorted(opened) == ["global.npy", "obs.npy", "obs.npy", "off.npy", "q.npy", "x.npy"]
