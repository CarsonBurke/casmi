"""V5 control and extra-route checks on a tiny generated CPU-only Writer."""

import numpy as np
import pytest
import torch
from test_v33_live_writer import _formula, _row
from test_v33_live_writer import bundle as bundle

from casmi.chem import ELEMENT_MASSES, ELEMENTS, PROTON
from casmi.v33 import live_writer as live
from scripts.discovery.open_formula_score import CAP, JointScore, score_stream
from scripts.discovery.open_formulas import FormulaIndex


@pytest.fixture
def writer(bundle):
    root, pin = bundle
    return live.LiveWriter(root, manifest_sha256=pin, device="cpu")


def _nonuniform(writer):
    # Exercise every position and attention block. Native initialization has
    # a zero output layer, which is useful only for checking exact ties.
    w = writer.model.formula_head.output.weight
    w.copy_(0.13 * torch.sin(torch.arange(w.numel()).reshape(w.shape) * 0.261))


def _source(writer, rows):
    [(_, scans)] = live._groups(rows, writer.adducts, writer.cfg.spectra)
    return live._acquire(scans, writer.adducts, writer.vocab, writer.cfg.peaks)


def _wide():
    upper = {"C": 50, "H": 90, "N": 8, "O": 16, "P": 2, "S": 3, "F": 3, "Cl": 1, "Br": 1}
    row = dict(_row(), precursor_mz=650.0 + PROTON)
    return row, FormulaIndex(upper, lower={"C": 1}, page_rows=16384)


def test_off_bank_augments_fallback_without_replacing_any_native_draw(writer):
    index = FormulaIndex({"C": 6, "H": 10}, lower={"C": 6, "H": 10})
    rows = [_row(formula="C6H10"), _row(sid=321, formula="C6H10")]
    src = _source(writer, rows)
    with torch.inference_mode():
        native = writer._menu(src, live._donors(src, writer.bank))
    assert len(native) == 1
    [(uid, result)] = score_stream(writer, rows, index, extra=2, score_batch=1)
    assert not torch.is_inference_mode_enabled() and uid == rows[0]["molecule_id"]
    assert result.measured == pytest.approx(np.float32(rows[0]["precursor_mz"]).item() - PROTON, abs=1e-8)
    assert result.n_native == 3 and result.extra_scored == 1
    np.testing.assert_array_equal(result.routes, [*native * 3, _formula("C6H10")])
    np.testing.assert_array_equal(result.in_bank, [True, True, True, False])
    assert not result.routes.flags.writeable and not result.in_bank.flags.writeable
    renamed = [dict(row, molecule_id="other", spectrum_id=20 + i) for i, row in enumerate(rows)]
    [(other, bounded)] = score_stream(writer, renamed, index, extra=2, bounded=True)
    assert other == "other"
    np.testing.assert_array_equal(bounded.routes, result.routes)


def test_cached_projection_and_conditional_factorization_match_the_real_head(writer):
    _nonuniform(writer)
    src = _source(writer, [_row()])
    counts = np.array([_formula(s) for s in ("C4H10", "C2H6O", "CH4", "C5H12", "C10H16N2O2")], np.int16)
    counts = np.vstack([counts, np.full((1, len(ELEMENTS)), CAP - 1, np.int16)])
    with torch.inference_mode():
        score = JointScore(writer, src)
        assert score.evidence["c_feat"][0, 0, 0] > 0
        reference = writer.model.score_formulas(
            torch.as_tensor(counts), score.evidence, blind_mass=score.mass
        ).numpy()
        direct = score.joint_lp(counts)
        all_lp = score(counts)
        small = np.concatenate([score(x) for x in np.array_split(counts, 3)])
        assert score.prefix_lp.shape == (CAP, CAP)
        assert score.prefix_lp.dtype == np.float64 and not score.prefix_lp.flags.writeable
        assert (score.prefix_lp <= 0).all() and (score.tail_lp(counts) <= 0).all()
        assert len(score(counts[:0])) == 0
    assert np.ptp(reference) > 0.1
    assert direct.tobytes() == reference.tobytes()
    for lp in (all_lp, small):
        np.testing.assert_allclose(lp, reference, atol=3e-5, rtol=0)
    print("max split error (nat)", max(float(abs(v - reference).max()) for v in (all_lp, small)))


@pytest.mark.parametrize("concentrated", [False, True])
def test_open_window_scores_past_512_with_one_blind_and_one_memory_projection(writer, concentrated):
    _nonuniform(writer)
    row, index = _wide()
    seen, projections, blocks = [], [], []
    model = writer.model
    head = model.formula_head
    if concentrated:
        head.output.bias[25:] = -120.0
    hooks = [
        model.encoder_norm.register_forward_hook(lambda m, x, y: seen.append(y.shape[0])),
        head.output.register_forward_hook(lambda m, x, y: blocks.append(y.shape[:2])),
    ]
    for layer in [head.mem_proj, *(b.cross_kv for b in head.blocks)]:
        hooks.append(layer.register_forward_hook(lambda m, x, y: projections.append(y.shape[:2])))
    try:
        [(_, dense)] = score_stream(writer, [row], index, extra=7, score_batch=64)
    finally:
        for hook in hooks:
            hook.remove()
    rows = sum(map(len, index.writer_window(dense.measured)))
    assert dense.extra_scored == rows > 512
    assert seen == [1] and len(projections) == 3
    assert all(n == 1 and 0 < width < writer.cfg.max_len for n, width in projections)
    assert blocks[0] == (CAP, 2) and sum(n for n, w in blocks if w == 14) == rows
    assert all(0 < n <= 64 and w == 14 for n, w in blocks[1:])
    assert dense.in_bank.tolist() == [True] * 3 + [False] * 7
    [(_, bounded)] = score_stream(writer, [row], index, extra=7, bounded=True, score_batch=64)
    np.testing.assert_array_equal(dense.routes, bounded.routes)
    assert 7 <= bounded.extra_scored <= rows
    if concentrated:
        assert bounded.extra_scored < rows
    print("wide window dense / bounded", rows, bounded.extra_scored)


def test_native_slots_keep_original_bank_tie_order_and_repeated_last_route(writer):
    row, index = _wide()
    candidates = np.concatenate(list(index.writer_window(650.0)))
    # Duplicate literal records and an unselected in-bank formula can both occur.
    counts = candidates[[2, 2, 1, 3, 4]]
    order = np.argsort(counts @ ELEMENT_MASSES)
    writer.bank.formula_counts = counts[order]
    writer.bank.formula_mass = counts[order] @ ELEMENT_MASSES
    src = _source(writer, [row])
    with torch.inference_mode():
        baseline = writer._menu(src, live._donors(src, writer.bank))
    assert len(baseline) == 3
    [(_, control)] = score_stream(writer, [row], index, extra=0)
    np.testing.assert_array_equal(control.routes, baseline)
    assert control.extra_scored == 0
    # Offer exactly the fourth distinct composition as an extra. Its count
    # vector remains in the bank even though native routing skipped it.
    missing = next(x for x in counts if not np.any((baseline == x).all(axis=1)))
    box = dict(zip(ELEMENTS, missing, strict=True))
    [(_, extended)] = score_stream(writer, [row], FormulaIndex(box, lower=box), extra=1)
    np.testing.assert_array_equal(extended.routes, [*baseline, missing])
    assert extended.in_bank.all()
    [(_, repeated)] = score_stream(writer, [_row()], index, extra=0)
    np.testing.assert_array_equal(repeated.routes, np.repeat(repeated.routes[:1], 3, axis=0))
    _nonuniform(writer)
    with torch.inference_mode():
        ranked = writer._menu(src, live._donors(src, writer.bank))
    [(_, control)] = score_stream(writer, [row], index, extra=0)
    np.testing.assert_array_equal(control.routes, ranked)


def test_rejects_aliasing_bounds_native_counts_and_raw_metadata(writer):
    row = _row()
    index = FormulaIndex({"C": 1, "H": CAP})
    for bounded in (False, True):
        with pytest.raises(ValueError, match="vocabulary"):
            list(score_stream(writer, [row], index, extra=1, bounded=bounded))
    with torch.inference_mode():
        score = JointScore(writer, _source(writer, [row]))
        for bad in (CAP, -1, 65538):
            x = np.ones((1, len(ELEMENTS)), np.int64)
            x[0, -1] = bad
            for fn in (score, score.joint_lp, score.tail_lp):
                with pytest.raises(ValueError, match="vocabulary"):
                    fn(x)
    index = FormulaIndex({"C": 1})
    for k in ("formula", "truth_key", "eligible"):
        with pytest.raises(ValueError, match="raw acquisition"):
            list(score_stream(writer, [row | {k: "extra"}], index, extra=0))
    writer.bank.formula_counts = np.full((1, len(ELEMENTS)), CAP, np.int16)
    writer.bank.formula_mass = writer.bank.formula_counts @ ELEMENT_MASSES
    with pytest.raises(ValueError, match="vocabulary"):
        list(score_stream(writer, [row], index, extra=0))
