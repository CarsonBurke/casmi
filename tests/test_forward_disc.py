"""CPU unit tests for Stage 2B Forward-v4.1-disc (donor-centered contrast + distinct PeakNoise parity)."""

from __future__ import annotations

import numpy as np
import torch

from casmi.e2s.gpumatch import segments
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.forward.model import ForwardConfig, ForwardModel
from casmi.omni import objective
from casmi.omni.contracts import OmniShape, Scores, Units
from scripts.fwd_cascade.train_disc import bucketed_order, build_interleaved_plan, distinct_peak_noise


def test_distinct_peak_noise_matches_instance_peak_noise_exact():
    torch.manual_seed(0)
    cfg = ForwardConfig(d_model=16, d_pair=8, n_heads=4, n_layers=1, frag_layers=2, frag_heads=4,
                        frag_cascade=True, library=False, noise_gate="peak", n_adducts=4)
    model = ForwardModel(cfg).eval()
    shape = OmniShape(
        mols=4, atoms=16, bonds=16, codes=64, formulas=8, frags=8, rows=1, row_len=16, chunks=1, chunk_len=16,
        spectra=4, item_rows=16, pairs=16, peaks=16, edges=16, uspectra=3, upeaks=12, units=1, members=2, cands=2,
        queries=2, raw_peaks=True,
    )
    # Two distinct spectra: slot 0 has 4 peaks, slot 1 has 5 peaks, slot 2 is padding (0 peaks).
    s_peaks = torch.tensor([4, 5, 0], dtype=torch.int32)
    s_pmz = torch.tensor([250.1, 380.2, 0.0], dtype=torch.float64)
    s_adduct = torch.tensor([1, 2, 0], dtype=torch.int32)
    s_domain = torch.tensor([0, 1, 0], dtype=torch.int32)
    s_charge = torch.tensor([1, -1, 0], dtype=torch.int32)
    s_ce = torch.tensor([[20.0, float("nan"), float("nan"), float("nan")],
                         [float("nan"), float("nan"), float("nan"), float("nan")],
                         [float("nan"), float("nan"), float("nan"), float("nan")]], dtype=torch.float32)
    p_mz = torch.zeros(12, dtype=torch.float64)
    p_mz[:9] = torch.tensor([60.1, 100.2, 150.3, 250.1, 80.1, 120.2, 200.3, 300.4, 380.2], dtype=torch.float64)
    p_w = torch.zeros(12, dtype=torch.float32)
    p_w[:4] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    p_w[4:9] = torch.tensor([0.05, 0.15, 0.25, 0.25, 0.30])
    # Build `expand`'s exact masked distinct-spectrum dict (including padding sentinel Su).
    npk = s_peaks.long()
    uv = npk > 0
    us, _, upv, _ = segments(npk, shape.upeaks)
    matching = {
        "u_valid": uv,
        "u_peaks": npk,
        "u_adduct": torch.where(uv, s_adduct.long(), 0),
        "u_domain": torch.where(uv, s_domain.long(), 0),
        "u_charge": torch.where(uv, s_charge.long(), 0),
        "u_ce": torch.where(uv[:, None], s_ce, float("nan")),
        "u_pmz": torch.where(uv, s_pmz, 0.0),
        "up_spec": torch.where(upv, us, shape.uspectra),
        "up_mz": torch.where(upv, p_mz, 0.0),
        "up_w": torch.where(upv, p_w, 0.0),
    }
    u_gate = distinct_peak_noise(model, matching)

    # Compare against ForwardModel.noise_logits called directly on expanded per-instance peaks.
    up_spec = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.int64)
    feat = gpu_peak_features(p_mz[:9], p_w[:9], up_spec, s_pmz[:2], s_peaks[:2])
    batch = {
        "peak_feat": feat,
        "peak_spec": up_spec,
        "adduct_id": s_adduct[:2].long(),
        "lib_id": torch.zeros(2, dtype=torch.long),
        "domain_id": s_domain[:2].long(),
        "mode": (s_charge[:2] > 0).long(),
        "ce": s_ce[:2],
        "precursor_mz": s_pmz[:2].float(),
    }
    ref_gate = model.noise_logits(batch, None, None)
    torch.testing.assert_close(u_gate[:9], ref_gate, atol=1e-6, rtol=1e-6)


def test_donor_centred_cancels_candidate_prior_and_query_scale_exactly():
    """Verify exact invariance of `objective.matching` on forward LL under f(c) and a(i)."""
    torch.manual_seed(42)
    U, K, C = 3, 4, 6
    k = torch.tensor([3, 2, 4])
    n = torch.tensor([6, 5, 6])
    truth = torch.tensor([[0, 2, 4, 0], [1, 3, 0, 0], [0, 1, 2, 5]])
    member = torch.arange(K)[None, :] < k[:, None]
    live = member[:, :, None] & (torch.arange(C)[None, None, :] < n[:, None, None])
    u = Units(k=k, n=n, truth=truth, mol=torch.zeros(U, C, dtype=torch.long), member=member, live=live,
              prior_den=live, logw=torch.zeros(U, C), query=None)

    ll = torch.randn(U, K, C, requires_grad=True)
    # Member i has w(i) spectra scored across every live column c in its unit.
    w = torch.randint(1, 5, (U, K, 1)).float().expand(U, K, C) * live.float()
    # Add arbitrary structure-only prior w(i) * f(c) AND arbitrary query-only shift a(i).
    f_c = torch.randn(U, 1, C) * 5.0
    a_i = torch.randn(U, K, 1) * 7.0
    ll_shifted = ll + w * f_c + a_i

    m1 = objective.matching(Scores(ll=ll, w=w, r=None), u)
    m2 = objective.matching(Scores(ll=ll_shifted, w=w, r=None), u)
    torch.testing.assert_close(m1["ce"], m2["ce"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(m1["qce"], m2["qce"], atol=1e-5, rtol=1e-5)


def test_interleaved_plan_and_bucketed_order_exact_coverage():
    j_buckets = np.array([0] * 25 + [1] * 20 + [2] * 7)
    p_buckets = np.array([0] * 15 + [1] * 10)
    j_order = bucketed_order(j_buckets, 3, seed=7)
    p_order = bucketed_order(p_buckets, 2, seed=11)
    assert len(j_order) == len(j_buckets) and set(j_order.tolist()) == set(range(len(j_buckets)))
    assert sorted(j_buckets[j_order[:9]].tolist()) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert sorted(j_buckets[j_order[9:15]].tolist()) == [0, 0, 1, 1, 2, 2]
    assert sorted(p_buckets[p_order[:6]].tolist()) == [0, 0, 0, 1, 1, 1]
    assert sorted(p_buckets[p_order[6:10]].tolist()) == [0, 0, 1, 1]

    # Profile plan guarantees >= 5 steps per shape (3 prewarm + 1 capture + >= 1 replay) even for rare buckets.
    prof = build_interleaved_plan(len(j_buckets), len(p_buckets), pos_every=6, n_joint_shapes=3, n_pos_shapes=2, profile=True)
    j_seen = j_buckets[j_order[[i for k, i in prof if k == "joint"]]]
    p_seen = p_buckets[p_order[[i for k, i in prof if k == "pos"]]]
    assert (np.bincount(j_seen, minlength=3) >= 5).all()
    assert (np.bincount(p_seen, minlength=2) >= 5).all()

    plan = build_interleaved_plan(5176, 812, pos_every=6, n_joint_shapes=3, n_pos_shapes=2, profile=False)
    assert len(plan) == 5176 + 812
    assert sum(1 for k, _ in plan if k == "joint") == 5176
    assert sum(1 for k, _ in plan if k == "pos") == 812
    assert [i for k, i in plan if k == "joint"] == list(range(5176))
    assert [i for k, i in plan if k == "pos"] == list(range(812))
