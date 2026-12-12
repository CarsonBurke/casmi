"""Tiny CPU evidence and v32 priors on invented data only."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import direct_issue as direct
from scripts.discovery import live_inverse as live
from scripts.discovery import live_search as capture

LEGACY = Path(__file__).resolve().parents[2] / ".worktrees/v6-makefast-p2/src/casmi"


def synthetic(n):
    names = [f"draw{i}" for i in range(n)]
    cands = [
        dict(
            smiles=name,
            metric_key=f"raw{i:03}",
            is_c3=0,
            is_alt_precursor_hyp=0,
            formula="C2H6O",
            exact_mass=46.04186,
            s_ret=float(i),
        )
        for i, name in enumerate(names)
    ]
    fps = {s: np.eye(1, 256, k=i, dtype=np.uint8).tobytes() for i, s in enumerate(names)}
    return cands, fps


class ExampleE:
    def __init__(self, values):
        self.values = values

    def score_bag(self, evidence, *, amp_dtype):
        return self.values, np.zeros_like(self.values)


def test_complete_prior_rows_reach_direct_with_tied_alias_and_shared_tail():
    cands, fps = synthetic(29)
    original = cands.copy()
    cands.reverse()
    keys = [letter * 14 for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"] + ["QR" * 7] * 2 + ["ON" * 7]
    original[-1].update(is_alt_precursor_hyp=1, precursor_hyp_type="na_h_swap")
    ppm = np.arange(29, dtype=float)

    def attach(packed, **kw):
        np.testing.assert_array_equal(kw["cand_fp_pop"], np.ones(29))
        assert kw["cand_fp_u8"][0].tobytes() == fps[original[-1]["smiles"]]
        return packed

    def score(raw, *, log_L_E, **kwargs):
        np.testing.assert_array_equal(log_L_E, np.arange(28, dtype=float))
        assert raw["is_c3"].shape == (28,) and raw["query_adducts"] == ["x", "y"]
        scores = np.r_[np.arange(26, 0, -1), -2.0, -2.0]
        return {}, {}, dict(row_scores=scores, used_evidence_net=True, log_L_E=log_L_E)

    adapter = capture._Capture(cands, fps, attach, score)
    evidence = adapter.channels({}, cand_smiles=adapter.names, log_p_ppm=ppm, log_p_iso=-ppm)
    with pytest.raises(capture._Complete) as stop:
        adapter.score(
            dict(query_adducts=["x", "y"], is_c3=np.zeros(29)),
            metric_keys=keys[::-1],
            smiles=adapter.names,
            params=SimpleNamespace(is_v32=True),
            evidence_ensemble=ExampleE(ppm[::-1]),
            evidence_bag=evidence,
            amp_dtype=None,
        )
    hits = stop.value.args[0]
    assert len(hits) == 28
    z = SimpleNamespace(z_spec=np.zeros(256, np.float32), z_rank=np.ones(2048, np.float32))
    projection = direct.InverseProjection(np.zeros((2048, 256), np.float32), z.z_spec, 1.0, 1.0)
    out = live.resolve(hits, [SimpleNamespace(key=keys[26])], projection, z)
    assert out.slate.search_rank[-1] == 27
    assert out.drawings[keys[26]] == "draw26"
    assert out.evidence[keys[26]][4:] == (2.0, -2.0, 26.0)
    assert hits[26].fp == fps["draw26"]


def test_reject_missing_channels_and_ambiguous_rows():
    cands, fps = synthetic(2)
    with pytest.raises(ValueError, match="fingerprint"):
        capture._Capture(cands, {}, None, None)
    with pytest.raises(ValueError, match="hypothesis"):
        capture._declared(dict(is_c3=0))
    assert capture._declared(dict(is_c3=1))
    adapter = capture._Capture(cands, fps, lambda x, **k: x, None)
    with pytest.raises(ValueError, match="log_p_ppm"):
        adapter.channels({}, cand_smiles=adapter.names, log_p_ppm=np.array([0.0, np.nan]))
    with pytest.raises(ValueError, match="log_L_E"):
        adapter.score(
            {},
            metric_keys=["A" * 14, "B" * 14],
            smiles=adapter.names,
            params=SimpleNamespace(is_v32=True),
            evidence_ensemble=ExampleE(np.array([1.0, np.nan])),
            evidence_bag=adapter.channels(
                {}, cand_smiles=adapter.names, log_p_ppm=np.zeros(2), log_p_iso=np.zeros(2)
            ),
            amp_dtype=None,
        )
    cands[0]["metric_key"] = cands[1]["metric_key"]
    with pytest.raises(ValueError, match="ambiguous"):
        capture._Capture(cands, fps, None, None)


@pytest.fixture
def native(monkeypatch):
    # These frozen producer files are absent from a main-only checkout.
    # No real inputs or weights are needed when the old source is available.
    modules = []
    for name in ("retrieval.compact_c1", "bayesian.v31_factorised_serve", "v32.pipeline"):
        path = LEGACY / (name.replace(".", "/") + ".py")
        if not path.is_file():
            pytest.skip("retained v32 producer checkout unavailable")
        spec = spec_from_file_location("casmi." + name, path)
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[1], modules[2]


@pytest.fixture
def prepared(native):
    import torch

    from casmi.forward.peak_comparative import PeakComparativeConfig, PeakComparativeResidual
    from casmi.v32.input import group_rows_to_bags

    factor, _ = native
    cfg = PeakComparativeConfig(d_model=16, n_layers=1, n_heads=2, d_ff=24, cand_phys_dim=16)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = PeakComparativeResidual(cfg)
    net = factor.UnifiedEvidenceEnsemble([model], cfg, device=torch.device("cpu"))
    theta = np.zeros(factor.V32_N_DOF)
    theta[:3] = 1.0
    params = factor.V32FactorisedParams(
        theta=theta,
        pi_q_weights=np.zeros(9),
        pi_q_bias=0.0,
        pi_q_mu=np.zeros(9),
        pi_q_sd=np.ones(9),
        use_channel_mixture=True,
        schema_version=factor.V32_SCHEMA_VERSION,
    )
    row = dict(
        molecule_id="query",
        spectrum_id=0,
        precursor_mz=47.04914,
        adduct="[M+H]+",
        collision_energy_ev=15.0,
        ms2_mzs=[20.0, 30.0],
        ms2_normalized_intensities=[1.0, 0.2],
    )
    (bag,) = group_rows_to_bags([row])
    cands, fps = synthetic(4)
    cands[2]["is_c3"] = 1
    cands[-1].update(is_alt_precursor_hyp=1, precursor_hyp_type="na_h_swap", hyp_adduct="[M+Na]+")
    z = SimpleNamespace(z_spec=np.zeros(256, np.float32), z_rank=np.ones(2048, np.float32))
    ll = np.array([-4.0, -1.0, -2.0, 2.0], np.float32)
    peaks = dict(
        cand_valid=np.ones(4, bool),
        ll_fwd=ll,
        peak_mz=np.array([20.0, 30.0], np.float32),
        peak_feat=np.zeros((2, 10), np.float32),
        peak_adduct=np.zeros(2, np.int64),
        peak_w_safe=np.array([0.8, 0.2], np.float32),
        peak_ll=np.tile(ll[:, None], (1, 2)),
        peak_explained=np.ones((4, 2), np.float32) * 0.8,
        peak_llr=np.ones((4, 2), np.float32),
        peak_matched=np.ones((4, 2), np.float32),
        fwd_ll_obs=ll.copy(),
        fwd_unmatched_mass=np.zeros(4, np.float32),
        fwd_smooth_log_m=np.zeros(4, np.float32),
    )
    keys = ["A" * 14, "A" * 14, "B" * 14, "C" * 14]
    payload = dict(
        assembled=dict(cands=cands, spec2fp_enc=z),
        ll_fwd=ll,
        ll_agg={},
        packed_per_peak=peaks,
        v32_params=params,
        evidence_ensemble=net,
        mk_fn=lambda s: keys[int(s[4:])],
        top_k=1,
    )
    return payload, fps, keys, row, bag


def test_real_v32_producer_before_stereo_merge_and_probability_conversion(native, prepared, monkeypatch):
    factor, pipeline = native
    payload, fps, keys, _, bag = prepared
    cands = payload["assembled"]["cands"]
    z = payload["assembled"]["spec2fp_enc"]
    net, params, ll = payload["evidence_ensemble"], payload["v32_params"], payload["ll_fwd"]
    seen = []
    score = net.score_bag

    def observe(evidence, **kw):
        values = score(evidence, **kw)
        seen.append(values[0])
        return values

    monkeypatch.setattr(net, "score_bag", observe)

    def prepare(*args):
        return payload, fps

    adapter = capture.V32Search(prepare)
    hits = adapter(bag, None, z)
    assert len(hits) == 3 and len(seen) == 1 and len(seen[0]) == 4
    assert pipeline.score_v31_factorised_slate is factor.score_v31_factorised_slate
    assert pipeline.attach_v31_evidence_channels is factor.attach_v31_evidence_channels
    np.testing.assert_array_equal([h.log_L_E for h in hits], seen[0][:3])

    def oracle(n):
        raw = dict(
            is_c3=np.array([0.0, 0.0, 1.0, 0.0])[:n],
            ll_fwd_sum=ll[:n],
            formula=["C2H6O"] * n,
            query_neutral_mass=bag.neutral_mass,
            query_adduct=bag.adduct,
        )
        _, _, d = factor.score_v31_factorised_slate(
            raw,
            metric_keys=keys[:n],
            smiles=[c["smiles"] for c in cands[:n]],
            params=params,
            log_L_E=seen[0][:n],
        )
        return d["row_scores"]

    np.testing.assert_allclose([h.score for h in hits], oracle(3), rtol=0, atol=1e-12)
    assert not np.allclose(oracle(3), oracle(4)[:3])
    projection = direct.InverseProjection(np.zeros((2048, 256), np.float32), z.z_spec, 1.0, 1.0)
    resolved = live.resolve(hits, [SimpleNamespace(key=keys[0])], projection, z)
    winner = max(hits[:2], key=lambda h: h.score)
    assert resolved.drawings[keys[0]] == winner.smiles
    assert resolved.evidence[keys[0]].log_l_e == winner.log_L_E
    payload["packed_per_peak"]["peak_ll"][1, 0] = np.nan
    with pytest.raises(ValueError, match="peak_ll"):
        adapter(bag, None, z)
    payload["evidence_ensemble"] = None
    with pytest.raises(ValueError, match="missing v32 E"):
        adapter(bag, None, z)


def test_native_serving_handoff_from_fresh_anonymous_bag(native, prepared, monkeypatch):
    _, pipeline = native
    payload, fps, keys, row, bag = prepared
    keys[1] = "D" * 14
    cands = payload["assembled"]["cands"]
    z = payload["assembled"]["spec2fp_enc"]
    calls = []

    def encode(query):
        assert query.molecule_id == "query"
        calls.append("encode")
        return z

    def retrieve(query, **kw):
        assert kw["spec2fp_enc"] is z
        calls.append("retrieve")
        return [dict(c) for c in cands]

    def forward(**kw):
        assert kw["q_smis_chunk"] == [[c["smiles"] for c in cands]]
        assert kw["cand_adducts_chunk"] == [[None, None, None, "[M+Na]+"]]
        assert kw["strict_no_failsafe"] and kw["return_per_peak"]
        kw["per_peak_out"][0] = payload["packed_per_peak"]
        calls.append("forward")
        return {0: payload["ll_fwd"]}, set(), [], 0.0, len(cands), 0, 0

    monkeypatch.setattr(pipeline, "_score_smiles_chunk_with_bisection", forward)
    search = capture.V32Search.from_serving(
        fps,
        key_of=payload["mk_fn"],
        v32_params=payload["v32_params"],
        evidence_ensemble=payload["evidence_ensemble"],
        forward_model=object(),
        device="cpu",
        workers=1,
        top_k=1,
        retriever=SimpleNamespace(retrieve=retrieve),
        curated=SimpleNamespace(missing_masses=np.zeros(0)),
        enable_move_regioisomers=False,
        enable_beam2step=False,
        enable_guided=False,
        use_c3_analog_delta_m=False,
        pin_ppm_cal=True,
    )
    scorer = SimpleNamespace(
        encode_single_bag=encode,
        mol_m2_weight_t=np.zeros((2048, 256), np.float32),
        mol_bias=z.z_spec,
        tau_joint=1.0,
        nb_coeff=1.0,
    )
    writer = SimpleNamespace(stream=lambda rows: [(rows[0]["molecule_id"], ())])
    inverse = live.LiveInverse(scorer)
    result = inverse.query([dict(row, molecule_id="fresh group")], writer=writer, search=search)
    assert calls == ["encode", "retrieve", "forward"]
    assert result.drawings == dict(zip(keys[:3], fps, strict=False))

    # The same native finalizer packet, captured directly.
    for c, key in zip(cands, keys, strict=True):
        c["metric_key"] = key
    expected = capture.V32Search(lambda *args: (payload, fps))(bag, scorer, z)
    for h in expected:
        assert result.evidence[h.key][4:] == (h.log_p_ppm, h.log_p_iso, h.log_L_E)
        assert result.slate.search_score[result.slate.keys.index(h.key)] == h.score
