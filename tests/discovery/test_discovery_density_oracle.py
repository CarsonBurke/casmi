"""Check grouped V5 likelihoods against the public teacher-forced forward pass."""

from itertools import pairwise

import numpy as np
import pytest
import torch
from test_v33_live_writer import _formula, _row
from test_v33_live_writer import bundle as bundle

from casmi.aligned.writer import evidence_fields
from casmi.v33 import live_writer as live

ARMS = ("prior", "free", "native", "repaired")
CTX = ("c_tok", "c_formula", "c_feat", "p_analog")


@pytest.fixture
def writer(bundle):
    root, pin = bundle
    w = live.LiveWriter(root, manifest_sha256=pin, device="cpu")
    assert not w.model.training and w.cfg.dropout == 0
    # A fresh Writer initializes these paths to zero. Make a missing arm
    # observable even with the tiny synthetic parameters.
    decoder = [layer for block in w.model.decoder for layer in (block.out, block.cross_out)]
    generator = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for layer in (w.model.ctx_attn[0].out, w.model.peak_analog_out, w.model.breakdown, *decoder):
            layer.weight.normal_(std=layer.in_features**-0.5, generator=generator)
    return w


def _group(w, q, name):
    first = dict(_row(q, 2 * q, name), collision_energy_ev=[10 + q * 8])
    second = dict(
        _row(q, 2 * q + 1, name),
        collision_energy_ev=[40 + q],
        ms2_mzs=[44.0, 51.0],
        ms2_normalized_intensities=[1.0, 0.45],
    )
    [(_, scans)] = live._groups([first, second], w.adducts, w.cfg.spectra)
    src = live._acquire(scans, w.adducts, w.vocab, w.cfg.peaks)
    # One group has no eligible donor.
    ids = np.array([] if q == 1 else [0], np.int32)
    donors = ids, np.full((len(ids), 2), 0.8, np.float32)
    formula = _formula(name)
    ev, ctx, _ = w._evidence(src, donors, formula)
    group = {k: t.numpy() for k, t in (ev | ctx).items()}
    group["formula"] = formula[None]
    repair = group["p_sw"].copy()
    if q != 3:
        assert repair[0, 0, 1] == 0
        repair[0, 0, 1] = 0.17
    group["p_sw_repaired"] = repair
    return group


def _fixture(w, equal):
    # Groups 0 and 2 share their formula and some spellings, but their
    # measurements differ. Keep members interleaved in the issued table.
    groups = [_group(w, q, name) for q, name in enumerate(("C2H6O", "C4H10", "C2H6O", "C5H12"))]
    items = [(2, "OCC"), (0, "COC"), (1, "CCCC"), (3, "CCCCC"), (0, "OCC"), (2, "CCO")]
    if equal:
        items.extend([(3, "CCCCC"), (1, "CCCC")])
    else:
        items.extend([(-1, ""), (0, "CCO"), (2, "COC"), (2, "OCC")])
    arrays = {name: np.concatenate([g[name] for g in groups]) for name in groups[0]}
    tokens = np.zeros((len(items), w.cfg.max_len), np.uint8)
    for i, (q, text) in enumerate(items):
        if q >= 0:
            seq = w.vocab.encode(text)
            tokens[i, : len(seq)] = seq
    arrays.update(
        tokens=tokens,
        length=np.count_nonzero(tokens, axis=1),
        index=np.array([q for q, _ in items], np.int64),
    )
    return arrays


def _sum(logits, target):
    # Enumerate the exact next-token targets through EOS, independently
    # of grouped padding, loss utilities and the scorer's reduction.
    pos = torch.arange(len(target))
    return logits.double().log_softmax(-1)[pos, target].sum().item()


def _oracle(w, a):
    out = {key: np.full(len(a["index"]), np.nan) for key in ARMS}
    out["length"] = np.maximum(0, a["length"] - 1)
    for j, q in enumerate(a["index"]):
        if q < 0:
            continue
        tok = torch.from_numpy(a["tokens"][j, : a["length"][j]]).long()
        assert tok[0] == w.vocab.bos and tok[-1] == w.vocab.eos
        x, target = tok[None, :-1], tok[1:]
        f = torch.from_numpy(a["formula"][q : q + 1])
        ev = {k: torch.from_numpy(a[k][q : q + 1]) for k in evidence_fields(w.cfg)}
        # Writer.forward consumes measurements for the leading rows only.
        # A following row receives the formula alone.
        free, prior = w.model(x.repeat(2, 1), f.repeat(2, 1), ev)
        out["free"][j] = _sum(free, target)
        out["prior"][j] = _sum(prior, target)
        ev.update({k: torch.from_numpy(a[k][q : q + 1]) for k in CTX})
        out["native"][j] = _sum(w.model(x, f, ev)[0], target)
        ev["p_sw"] = torch.from_numpy(a["p_sw_repaired"][q : q + 1])
        out["repaired"][j] = _sum(w.model(x, f, ev)[0], target)
    return out


def _check(result, reference):
    assert result.keys() == reference.keys()
    assert result["length"].dtype == np.int64
    np.testing.assert_array_equal(result["length"], reference["length"])
    for key in ARMS:
        assert result[key].dtype == np.float32
        np.testing.assert_allclose(result[key], reference[key], rtol=0, atol=1e-5, equal_nan=True)


@torch.inference_mode()
def test_direct_oracle_separates_all_inputs_and_respects_absent_context(writer):
    arrays = _fixture(writer, False)
    expected = _oracle(writer, arrays)
    for a, b in pairwise(ARMS):
        assert np.nanmax(np.abs(expected[a] - expected[b])) > 1e-4
    assert expected["native"][2] == pytest.approx(expected["free"][2], abs=1e-6)
    assert expected["native"][3] == expected["repaired"][3]
    assert expected["prior"][0] == expected["prior"][4]
    assert abs(expected["free"][0] - expected["free"][4]) > 1e-4


@pytest.mark.parametrize("equal", [True, False])
@torch.inference_mode()
def test_grouped_scores_match_direct_logits_including_eos(writer, equal):
    from scripts.discovery.density import score

    arrays = _fixture(writer, equal)
    expected = _oracle(writer, arrays)
    _check(score(writer.model, arrays, group_batch=3, row_batch=3), expected)


@torch.inference_mode()
def test_permuting_groups_and_slots_and_changing_batch_sizes_preserves_scores(writer):
    from scripts.discovery.density import score

    arrays = _fixture(writer, False)
    expected = _oracle(writer, arrays)
    groups = np.array([2, 0, 3, 1])
    slots = np.array([6, 4, 9, 1, 7, 0, 2, 5, 3, 8])
    changed = {
        key: value[slots if key in {"tokens", "length", "index"} else groups] for key, value in arrays.items()
    }
    live_ids = changed["index"] >= 0
    changed["index"][live_ids] = np.argsort(groups)[changed["index"][live_ids]]
    permuted = {key: values[slots] for key, values in expected.items()}
    for g, r in ((1, 1), (4, 20)):
        _check(score(writer.model, changed, group_batch=g, row_batch=r), permuted)
