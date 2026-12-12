"""Synthetic V5 draws and canonical resolution. No external weights or queries."""

import numpy as np
import pytest
import torch
from test_v33_live_writer import _formula, _row
from test_v33_live_writer import bundle as bundle

from casmi.chem import metric_key
from casmi.v33 import live_writer as live
from scripts.discovery import open_writer as opened
from scripts.discovery.open_formulas import FormulaIndex


@pytest.fixture
def writer(bundle):
    root, pin = bundle
    return live.LiveWriter(root, manifest_sha256=pin, device="cpu")


def _index():
    return FormulaIndex({"C": 7, "H": 16, "O": 3, "N": 2}, lower={"C": 1})


def test_exact_native_draws_and_valid_extra_from_outside_bank(writer, monkeypatch):
    blocks = []
    sample = live._sample_cpu

    def capture(ws, heavy, rounds):
        block = sample(ws, heavy, rounds)
        blocks.append((ws.rng.initial_seed(), *[x.tobytes() for x in block]))
        return block

    monkeypatch.setattr(live, "_sample_cpu", capture)
    a = _row("alpha", 1, "C3H8O")
    b = _row("beta", 2, "C2H6O")
    [(_, original), (_, oxygen)] = writer.stream([a, b])
    reference = blocks[:]
    blocks.clear()
    [(_, control), (_, second)] = opened.stream(writer, [a, b])
    assert blocks == reference
    assert control.native == original and second.native == oxygen
    assert control.draws == live._DRAWS and not control.extra
    blocks.clear()
    [(_, other), (uid, issue)] = opened.stream(writer, [b, a], _index(), draws=(64, 128))
    assert uid == "alpha" and issue.native == original and other.native == oxygen
    assert blocks == reference[3:] + reference[:3] + [blocks[-1]]
    assert [b[0] for b in blocks[-4:]] == [173, 174, 175, 176]
    assert issue.draws == (*live._DRAWS, 64) and issue.skipped == (None,) * 4
    assert issue.menu.in_bank.tolist() == [True, True, True, False]
    assert {p.smiles for p in issue.extra} == {"CCCO", "CCOC"}
    assert all(p.formula == "C3H8O" for p in issue.extra)
    extra = blocks.pop()
    blocks.clear()
    [(uid, bigger)] = opened.stream(
        writer, [dict(a, molecule_id="new", spectrum_id=10)], _index(), draws=(128,), bounded=True
    )
    assert uid == "new" and bigger.native == original and blocks[:3] == reference[:3]
    assert bigger.draws == (*live._DRAWS, 128)
    assert all(buf.startswith(old) for buf, old in zip(blocks[-1][1:], extra[1:], strict=True))
    assert writer.workspace is None and not torch.is_inference_mode_enabled()


def test_one_acquisition_search_and_condition_per_distinct_route(writer, monkeypatch):
    calls = []
    index = _index()

    def track(obj, name):
        original = getattr(obj, name)

        def count(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(obj, name, count)

    for obj, name in (
        (live, "_acquire"),
        (live, "_donors"),
        (live, "_window"),
        (writer, "_evidence"),
        (writer, "_condition"),
        (writer.model, "encode_blind_for_formula"),
        (index, "writer_window"),
    ):
        track(obj, name)
    output = opened.stream(writer, [_row(formula="C3H8O")], index, draws=(64,))
    _, issue = next(output)
    assert issue.extra and not torch.is_inference_mode_enabled()
    assert calls.count("_condition") == 2 and calls.count("_evidence") == 3
    for item in ("_acquire", "_donors", "_window", "writer_window", "encode_blind_for_formula"):
        assert calls.count(item) == 1
    assert writer.workspace is not None
    output.close()
    assert writer.workspace is None


def test_impossible_extras_keep_the_slot_and_never_consume_draws(writer):
    row = _row(formula="C2H7N")
    [(_, issue)] = opened.stream(writer, [row], _index(), draws=(64,))
    assert issue.native and not issue.extra
    assert issue.draws == (*live._DRAWS, 0)
    assert issue.skipped == (None, None, None, "unsupported element")
    supported = writer.vocab.atoms().any(0)
    assert opened._skip(_formula("C126"), supported, 128) is None
    assert opened._skip(_formula("C127"), supported, 128) == "sequence length"


def test_k16_excludes_native_and_orders_correct_draws_across_blocks():
    vocab = live.Vocab.build({"C", "(", ")"})
    literals = ["C" * j + "(C)" + "C" * (35 - j) for j in range(2, 19)]
    ids = np.stack([vocab.encode(s) for s in literals])
    good = np.ones(len(ids), bool)
    formula = _formula("C36H74")
    # First occurrence fails its formula check. A later occurrence wins.
    bad = np.zeros(len(ids), bool)
    second = np.full(len(ids), -np.inf)
    second[-1], second[-2] = -1, np.nan
    blocks = [
        (_formula("C36"), (ids, np.zeros(len(ids)), good)),
        (formula, (ids, np.zeros(len(ids)), bad)),
        (formula, (ids, np.full(len(ids), -2.0), good)),
        (formula, (ids, second, good)),
    ]
    proposals = opened._resolve_extra(vocab, iter(blocks), ())
    keys = list(map(metric_key, literals))
    assert [p.key for p in proposals] == [keys[-1], *keys[:15]]
    extras = opened._resolve_extra(vocab, iter(blocks), proposals[:1])
    assert [p.key for p in extras] == keys[:16]


def test_budget_raw_contract_and_cleanup(writer):
    for draws in ((True,), (0,), (-64,), (65,), (64.0,), {64}):
        with pytest.raises(ValueError, match="extra draws"):
            list(opened.stream(writer, [], _index(), draws=draws))
    with pytest.raises(ValueError, match="FormulaIndex"):
        list(opened.stream(writer, [], draws=(64,)))
    output = opened.stream(writer, [_row(), _row("next", 7) | {"truth_key": "z"}])
    next(output)
    with pytest.raises(ValueError, match="active stream"):
        list(opened.stream(writer, [_row()]))
    with pytest.raises(ValueError, match="raw acquisition"):
        next(output)
    assert writer.workspace is None
