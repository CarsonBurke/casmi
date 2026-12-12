"""Synthetic CPU Writer, retrieval model and complete-v32-rows fixture."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import test_v33_live_writer as writer_fixtures
import torch
from test_v33_live_writer import _row

from casmi.retrieval import spec2fp_window as window
from casmi.v33 import live_writer
from scripts.discovery import direct_issue as direct
from scripts.discovery import live_inverse as live

writer_bundle = writer_fixtures.bundle


def primary(key, raw, score, bit=0, alt=0):
    fp = np.zeros(256, dtype=np.uint8)
    fp[bit // 8] = 1 << (7 - bit % 8)
    return live.SearchHit(key, raw, "C" + raw, fp.view(np.uint64), score, -1.0, -2.0, -3.0, alt)


def model():
    cfg = dict(
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        d_head_hidden=32,
        d_aux_hidden=32,
        d_joint_hidden=32,
        n_pool_queries=2,
        dropout=0.0,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(0)
        m = window.Spec2FPv4Retriever(cfg).eval()
        m.mol_m2_weight.normal_()
        return window.Spec2FPv4WindowScorer(
            mol_m2_weight_t=m.mol_m2_weight.t().contiguous().numpy(),
            mol_bias=m.mol_bias.numpy(),
            tau_joint=m.tau_joint().item(),
            nb_coeff=(m.alpha_nb() * m.nb_scale()).item(),
            model=m,
            device=torch.device("cpu"),
        )


def test_fresh_writer_query_real_cleaner_and_retriever_share_one_encoding(writer_bundle, monkeypatch):
    root, pin = writer_bundle
    writer = live_writer.LiveWriter(root, manifest_sha256=pin, device="cpu")
    scorer = model()
    encode = scorer.model.forward_retrieval
    calls = []

    def capture(batch):
        result = encode(batch)
        calls.append((batch, result))
        return result

    monkeypatch.setattr(scorer.model, "forward_retrieval", capture)
    row = _row(uid=0) | dict(instrument_type="Orbitrap", ms2_mzs=np.array([39.0, 44.0, 51.0]))
    alt = live_writer._describe("CCCC")
    x = live_writer._describe("CC(C)C")

    def engine(bag, window_scorer, vector):
        assert bag.molecule_id == "query" and window_scorer is scorer
        assert len(bag.scans) == 1 and bag.scans[0].instrument == "Orbitrap"
        assert vector.z_rank.shape == (2048,)
        # The alternate hypothesis shares a canonical key with the real Writer proposal.
        yield live.SearchHit(alt.key, alt.key, alt.smiles, alt.fp, 99.0, 0.0, 0.0, 0.0, 1)
        yield live.SearchHit(x.key, x.key, x.smiles, x.fp, 1.0, -4.0, -2.0, 5.0, 0)

    observation = live.LiveInverse(scorer).query(iter([row]), writer=writer, search=engine)
    assert len(calls) == 1
    assert observation.slate.keys == (x.key, alt.key)
    assert observation.drawings == {x.key: "CC(C)C", alt.key: "CCCC"}
    assert observation.evidence[x.key][4:] == (-4.0, -2.0, 5.0)
    assert observation.evidence[alt.key][4:] == (None, None, None)
    packed, out = calls[0]
    valid = packed["peak_valid"]
    assert valid.sum() == 3
    assert (packed["instrument_id"][valid] == 2).all()
    torch.testing.assert_close(packed["ce_norm"][valid], torch.full((3,), 0.2))
    # Independent torch implementation, using the same captured model result.
    bits = torch.from_numpy(
        np.unpackbits(np.frombuffer(x.fp + alt.fp, np.uint8).reshape(2, 256), axis=1)
    ).float()
    with torch.no_grad():
        z = out.fp_logits[0].clamp(-9.21, 9.21)
        cos = scorer.model.encode_mol_fp(bits) @ out.z_spec[0]
        nb = bits @ z
        prob = torch.sigmoid(z)
        overlap = bits @ prob
        tanimoto = overlap / (prob.sum() + bits.sum(dim=1) - overlap)
        reference = torch.stack([scorer.tau_joint * cos + scorer.nb_coeff * nb, cos, nb, tanimoto], dim=1)
    np.testing.assert_allclose(
        [observation.evidence[k][:4] for k in observation.slate.keys], reference.numpy(), rtol=1e-5, atol=1e-6
    )
    weights = direct.pack_weights(np.ones((5, 16)), np.ones((5, 6)))
    issuer = direct.DirectIssuer(weights)
    ranked = observation.ranked(issuer)
    assert [k for k, _ in ranked] == issuer.rank(observation.slate, observation.evidence)
    assert dict(ranked) == observation.drawings


def resolve(rows, offers=()):
    v = np.zeros(256, np.float32)
    v[0] = 1
    embedding = SimpleNamespace(z_spec=v, z_rank=np.arange(2048, dtype=np.float32) / 256)
    projection = direct.InverseProjection(np.zeros((2048, 256), np.float32), v, 2.0, 0.3)
    return live.resolve(rows, offers, projection, embedding)


def offer(key, name="N"):
    return live_writer.Proposal(key, name, "NH3", 17.0, bytes([64]) + bytes(255))


def test_shared_tail_alias_uses_best_primary_raw_key_consistently_across_orders():
    keys = [x * 14 for x in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    rows = [primary(key, key, 50 - i) for i, key in enumerate(keys)]
    k = "GH" * 7
    a = replace(primary(k, "A", 1.0, 205), log_L_E=81.0)
    rows.extend([primary(k, "M", 1.0, 17), a, primary(k, "0", 0.5, 4), primary(k, "X", 1000.0, 1, 1)])
    for candidates in [rows, list(reversed(rows))]:
        out = resolve(candidates, [offer(k)])
        assert len(out.slate.keys) == 26 and out.slate.keys[-1] == k
        assert out.slate.search_rank[-1] == 27 and out.slate.writer_rank[-1] == 1
        assert out.drawings[k] == "CA"
        assert out.evidence[k].bit_score == 205 / 256
        assert out.evidence[k].log_l_e == 81.0
        assert keys[-1] not in out.drawings


def test_cutoff_tie_preserved_and_first_distinct_writer_wins():
    keys = [x * 14 for x in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    novel = "JK" * 7
    rows = [primary(k, k, 1.0) for k in keys]
    result = resolve(rows, [offer(novel, "CC"), offer(novel, "CCC")])
    assert len(result.slate.keys) == 27
    assert (result.slate.search_rank[:26] == 13.5).all()
    assert result.slate.writer_rank[-1] == 1
    assert result.drawings[novel] == "CC"


def test_no_source_fallback_and_duplicate_or_broken_input():
    a = primary("A" * 14, "C", 8.0)
    issuer = direct.DirectIssuer(direct.pack_weights(np.ones((5, 16)), np.ones((5, 6))))
    assert resolve([]).ranked(issuer) == ()
    assert resolve([a]).ranked(issuer) == ((a.key, a.smiles),)
    assert resolve([], [offer(a.key)]).ranked(issuer) == ((a.key, "N"),)
    for bad in (
        [a, a],
        [replace(a, fp=bytes(256))],
        [replace(a, log_L_E=np.nan)],
        [replace(a, is_alt_precursor_hyp=-1)],
        [replace(a, fp=np.ones(32, np.int64))],
    ):
        with pytest.raises(ValueError):
            resolve(bad)


@pytest.mark.parametrize(
    "change", [dict(owner_id=8), dict(truth_key="masked"), dict(molecule_id=2), dict(spectrum_id=123)]
)
def test_ambiguous_or_labelled_queries_fail_before_inference(change):
    with pytest.raises(ValueError):
        live._anonymous([_row(), _row(sid=77) | change])
