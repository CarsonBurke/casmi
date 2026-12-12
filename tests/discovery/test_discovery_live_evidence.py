from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import test_discovery_live_search as fixtures
import torch

from scripts.discovery import direct_issue as direct
from scripts.discovery import live_evidence, live_inverse
from scripts.discovery.live_evidence import LOCATION, AlignedEvidence, GroupedCPUAttention

native = fixtures.native
prepared = fixtures.prepared


def net(shift=None):
    cfg = SimpleNamespace(
        s_ret_recenter_to=shift, center_s_ret=False, cand_phys_dim=16, use_cand_phys_channel=True
    )
    return SimpleNamespace(
        cfg=cfg,
        device=torch.device("cpu"),
        metadata={"s_ret_recenter_to": LOCATION},
        drop_phys_cols=tuple(range(8)),
        drop_ref_peak_feat=True,
        score_bag=lambda b, *, amp_dtype: b["cand_phys_feat"],
    )


def test_recenter_exactly_once_on_valid_full_slate():
    features = np.arange(64, dtype=np.float32).reshape(4, 16)
    features[:, 8] = [-30, -29, -28, 100]
    bag = dict(cand_phys_feat=features, cand_valid=np.array([True, True, True, False]))
    original = features.copy()
    aligned = AlignedEvidence(net()).score_bag(bag)
    np.testing.assert_array_equal(features, original)
    original[:, 8] = np.array([-1, 0, 1, 0], np.float32) + np.float32(LOCATION)
    original[2:, 8] = [5, 0]
    np.testing.assert_array_equal(aligned, original)
    assert AlignedEvidence(net(LOCATION)).score_bag(bag) is features


def test_changed_reader_and_invalid_channels_fail():
    with pytest.raises(ValueError, match="calibration"):
        AlignedEvidence(net(4.2))
    wrong = net()
    wrong.cfg.center_s_ret = True
    with pytest.raises(ValueError, match="calibration"):
        AlignedEvidence(wrong)
    with pytest.raises(ValueError, match="channel"):
        AlignedEvidence(net()).score_bag(dict(cand_phys_feat=np.zeros((2, 8)), cand_valid=np.ones(2, bool)))


def test_bounded_cpu_groups_preserve_full_attention():
    f = torch.nn.functional.scaled_dot_product_attention
    g = torch.Generator().manual_seed(1)
    qkv = torch.randn(2, 11, 17, 3, 4, 16, generator=g).permute(3, 0, 1, 4, 2, 5)
    bias = torch.randn(2, 1, 4, 17, 17, generator=g)
    expected = f(*qkv, attn_mask=bias, dropout_p=0.0)
    mode = GroupedCPUAttention()
    mode.budget = 2 * 3 * 4 * 17 * 17
    with mode:
        got = f(*qkv, attn_mask=bias, dropout_p=0.0)
    assert torch.equal(expected, got)


def test_hit_physics_uses_current_raw_order_even_for_aliases():
    from scripts.discovery.live_replay import _hit_rows

    hits = [SimpleNamespace(metric_key=k, key="A" * 14) for k in ("a", "b")]
    assert _hit_rows(hits, ["b", "alt", "a"]).tolist() == [2, 0]
    with pytest.raises(ValueError, match="ambiguous"):
        _hit_rows(hits, ["a", "b", "a"])


def test_calibrated_live_inverse_and_direct_refuse_swapped_weights(native, prepared, tmp_path, monkeypatch):
    _, pipeline = native
    payload, fps, keys, row, _ = prepared
    keys[1] = "D" * 14
    cands = payload["assembled"]["cands"]
    z = payload["assembled"]["spec2fp_enc"]
    net = payload["evidence_ensemble"]
    e_path = tmp_path / "e.pt"
    prior_path = payload["v32_params"].save(tmp_path / "head.json")
    torch.save(
        dict(
            cfg=dict(asdict(net.cfg), s_ret_recenter_to=LOCATION),
            metadata=dict(drop_phys_cols=list(range(8)), drop_ref_peak_feat=True, s_ret_recenter_to=LOCATION),
            state_dicts=[net.models[0].state_dict()],
        ),
        e_path,
    )
    monkeypatch.setattr(live_evidence, "CHECKPOINT", live_evidence._sha(e_path))
    monkeypatch.setattr(live_evidence, "PRIOR", live_evidence._sha(prior_path))

    def forward(**kw):
        kw["per_peak_out"][0] = payload["packed_per_peak"]
        return {0: payload["ll_fwd"]}, set(), [], 0.0, len(cands), 0, 0

    monkeypatch.setattr(pipeline, "_score_smiles_chunk_with_bisection", forward)
    assets = dict(
        key_of=payload["mk_fn"],
        evidence_path=e_path,
        prior_path=prior_path,
        forward_model=object(),
        workers=1,
        retriever=SimpleNamespace(retrieve=lambda *a, **k: [dict(c) for c in cands]),
        curated=SimpleNamespace(missing_masses=np.zeros(0)),
        enable_move_regioisomers=False,
        enable_beam2step=False,
        enable_guided=False,
        use_c3_analog_delta_m=False,
    )
    search = live_evidence.aligned_search(fps, **assets)
    scorer = SimpleNamespace(
        encode_single_bag=lambda q: z,
        mol_m2_weight_t=np.zeros((2048, 256), np.float32),
        mol_bias=z.z_spec,
        tau_joint=1.0,
        nb_coeff=1.0,
    )
    extra = SimpleNamespace(key="Z" * 14, smiles="novel", fp=fps["draw1"])
    writer = SimpleNamespace(stream=lambda r: [(r[0]["molecule_id"], (extra,))])
    received = live_inverse.LiveInverse(scorer).query([row], writer=writer, search=search)
    issuer = direct.DirectIssuer(direct.pack_weights(np.ones((5, 16)), np.ones((5, 6))))
    assert dict(received.ranked(issuer)) == {
        **dict(zip(keys[:3], fps, strict=False)),
        extra.key: extra.smiles,
    }
    assert all(np.isfinite(received.evidence[k].log_l_e) for k in keys[:3])
    with pytest.raises(ValueError, match="override"):
        live_evidence.aligned_search(fps, **assets, ppm_sigma_floor=9.0)
    e_path.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="evidence checkpoint"):
        live_evidence.aligned_search(fps, **assets)
    prior_path.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="prior checkpoint"):
        live_evidence.aligned_search(fps, **assets)
