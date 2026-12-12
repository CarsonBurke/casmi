import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.forward.peak_comparative import PeakComparativeConfig, PeakComparativeResidual
from scripts.discovery import common_e as e
from scripts.discovery import common_e_issue as app
from scripts.discovery import live_evidence


def fixture(empty=False):
    sp = SimpleNamespace(
        off=np.array([0, 2, 3]),
        mz=np.array([20.0, 40.0, 25.0]),
        w=np.array([0.8, 0.2, 1.0], np.float32),
        precursor_mz=np.array([80.0, 80.0]),
        charge=np.array([1, -1]),
        ce=np.array([[18.0], [22.0]]),
        adduct_id=np.array([1, 2]),
    )
    obs = np.array(
        [
            [1, 0.5, 1, 0.3, 0.8],
            [1, 0.6, 1, 0.4, 0.2],
            [1, 0.2, 1, 0.7, 0.8],
            [0, 0.0, 1, 0.6, 0.2],
            [1, 0.5, 1, 0.1, 1.0],
            [1, 0.3, 1, 0.2, 1.0],
        ],
        np.float32,
    )
    off = np.array([0, 2, 4, 5, 6])
    if empty:
        obs = obs[:0]
        off[:] = 0
        sp.off[:] = 0
        sp.w, sp.mz = sp.w[:0], sp.mz[:0]
    return dict(
        spectra=sp,
        scans=np.arange(2),
        index=np.array([[1, 3], [0, 2]]),
        off=off,
        obs=obs,
        formula=np.array([1, 1]),
        retrieval=np.array([-27.0, -28.0]),
        forward=np.array([-2.0, -3.0]),
        absence=np.ones((2, 3)),
        allow_empty=empty,
    )


def test_complete_peak_join_is_shared_and_keyed():
    b = e.pack(**fixture())
    np.testing.assert_array_equal(b["peak_mz"], [20.0, 25.0, 40.0])
    np.testing.assert_array_equal(b["peak_ll"], np.array([[0.7, 0.2, 0.6], [0.3, 0.1, 0.4]], np.float32))
    np.testing.assert_array_equal(b["cand_phys_feat"][:, 8], [-27.0, -28.0])
    assert not b["cand_phys_feat"][:, 9:13].any()
    assert b["cand_valid"].all()
    args = fixture()
    args["obs"][0, 4] = 0.9
    with pytest.raises(ValueError, match="weights"):
        e.pack(**args)
    args = fixture()
    args["index"][0, 1] = args["index"][1, 1]
    with pytest.raises(ValueError, match="index"):
        e.pack(**args)
    args = fixture()
    args["off"][1] += 1
    with pytest.raises(ValueError, match="missing measured"):
        e.pack(**args)


def test_restore_shapes_and_slots():
    b, c = e.pack(**fixture()), e.pack(**fixture(True))
    order = np.array([1, 0, 3, 2])
    x = app.flatten([b, c], order)
    bags, r = app.unflatten(x)
    assert np.array_equal(r, order)
    for old, new in zip((b, c), bags, strict=True):
        assert old.keys() == new.keys() and all(np.array_equal(old[k], new[k]) for k in old)
    a = np.arange(4.0)
    s = app.restore(dict(ll_fwd=a, log_L_E=a + 1.0, delta_ll_E=np.ones(4)), order)
    assert s["ll_fwd"].tolist() == order.tolist()
    x["order"][0] = 0
    with pytest.raises(ValueError, match="shape"):
        app.unflatten(x)


@pytest.fixture
def scorer(tmp_path, monkeypatch):
    cfg = PeakComparativeConfig(d_model=16, d_ff=32, n_heads=2, n_layers=1, max_peaks=256, cand_phys_dim=16)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(4)
        model = PeakComparativeResidual(cfg)
        model.head_out.weight.data.fill_(0.04)
    path = tmp_path / "fake.pt"
    torch.save(
        dict(
            cfg=dict(asdict(cfg), s_ret_recenter_to=4.76),
            state_dicts=[model.state_dict()],
            metadata=dict(drop_phys_cols=list(range(8)), s_ret_recenter_to=4.76, drop_ref_peak_feat=True),
        ),
        path,
    )
    for module in (e, live_evidence):
        monkeypatch.setattr(module, "CHECKPOINT", e.sha(path))
    return e.CommonEvidence(path)


def test_candidate_permutation_empty_ions_and_batch_independence(scorer):
    b, empty = e.pack(**fixture()), e.pack(**fixture(True))
    expected = scorer.score([b])
    alone = scorer.score([empty])
    rev = {k: (x[::-1].copy() if k in e.CANDIDATES + e.PEAKS else x) for k, x in b.items()}
    mixed = scorer.score([empty, rev, b])
    for k in expected:
        np.testing.assert_allclose(mixed[k], np.r_[alone[k], expected[k][::-1], expected[k]], atol=2e-6)
    with pytest.raises(ValueError, match="common inputs"):
        scorer.score([dict(b, channel=np.ones(2))])
    b["cand_phys_feat"][0, 9] = 1
    with pytest.raises(ValueError, match="common inputs"):
        scorer.score([b])


def test_independent_receipt_and_changed_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "N", 2)
    scores = dict(ll_fwd=np.array([1.0, 2.0]), delta_ll_E=np.ones(2), log_L_E=np.array([2.0, 3.0]))
    path = tmp_path / "v8"
    path.mkdir()
    z = path / "scores.npz"
    np.savez(z, **scores)
    receipt = dict(
        schema=e.SCHEMA,
        projection=e.PROJECTION,
        arm="v8",
        observations=e.OBSERVATIONS,
        slots=e.SLOTS,
        checkpoint=e.CHECKPOINT,
        forward="f" * 64,
        predictions=e.sha(z),
        arrays={k: e.digest(x) for k, x in scores.items()},
        allow_promotion=False,
    )
    meta = path / "receipt.json"
    meta.write_text(json.dumps(receipt))
    assert set(e.load(e.sha(meta), root=tmp_path)) == set(e.OUTPUTS)
    scores["ll_fwd"][0] = 2.0
    np.savez(z, **scores)
    with pytest.raises(ValueError, match="archive"):
        e.load(e.sha(meta), root=tmp_path)
    meta.write_text(json.dumps(dict(receipt, predictions=e.sha(z))))
    with pytest.raises(ValueError, match="anchor"):
        e.load(e.sha(meta), root=tmp_path)


def test_likelihood_diagnostics_rescore_all_rivals_before_comparing():
    from scripts.discovery.common_e_check import compare

    # The −100 offset leaves the recomputed first owner unchanged but
    # breaks hidden-only replacement.
    owner = np.repeat([0, 1], 3)
    channel = np.tile([0, 1, 2], 2)
    old = np.array([1.0, 2.0, np.nan, 3.0, 1.0, np.nan])
    new = np.array([-99.0, -98.0, -97.0, 2.0, 2.0, 0.0])
    got = compare(owner, channel, np.array([1, 1, 1, 2, 3, 2]), old, new)
    assert got["same"] == dict(pairs=1, credit=1.0, rate=1.0)
    assert got["all_pairs"]["rate"] == 0.75
    assert got["old_shared_leaders"] == 1
    assert got["recomputed"]["all"] == 1.5
    assert got["union"]["all"] == 0.5 and got["union"]["new_writer_only"] == 1.0
