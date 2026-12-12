"""Exact catalogue joins, shared scoring, and label separation on miniature banks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi import metric
from casmi.inverse import refit
from scripts.discovery import refit_model_catalogue as issuer
from scripts.discovery import refit_model_catalogue_grade as grade
from scripts.discovery import refit_model_catalogue_near as near
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_grade as frozen


def bank():
    return SimpleNamespace(
        group=np.array([2, 1, 0, 2, 1, 1, 3]),
        off=np.array([0, 2, 3, 12, 16]),
        rep_start=np.array([11, 28, 72, 102]),
        bits=np.arange(1, 33, dtype=np.uint8).reshape(16, 2),
    )


@pytest.mark.parametrize("window", [(0, 16), (1, 15), (1, 3), (4, 5), (3, 12)])
def test_tiles_conserve_every_pair(window):
    x = bank()
    layout = issuer.Layout(x.group, x.off)
    out = torch.full((2, layout.scores[-1]), -1)
    visits = np.zeros(len(x.bits), int)
    lo, hi = window
    for a, b, span in layout.tiles(lo, hi, block=4, queries=2):
        assert lo <= a < b <= hi and b - a <= 4
        visits[a:b] += 1
        owner = torch.as_tensor(layout.order[span])[:, None]
        raw = 100 * owner + torch.arange(a, b)
        layout.store(out, torch.stack((raw, raw + 1000), dim=1), a, b, span)
    np.testing.assert_array_equal(visits, (np.arange(16) >= lo) & (np.arange(16) < hi))
    for i, g in enumerate(x.group):
        slots = torch.arange(x.off[g], x.off[g + 1])
        expected = 100 * i + slots[None] + torch.tensor([[0], [1000]])
        expected[:, (slots < lo) | (slots >= hi)] = -1
        torch.testing.assert_close(out[:, layout.scores[i] : layout.scores[i + 1]], expected)


@torch.inference_mode()
def test_shared_candidate_projection_matches_independent_towers():
    x = bank()
    n = len(x.group)
    layout = issuer.Layout(x.group, x.off)
    models = {a: refit.Inverse(a, width=9, bits=16, hidden=8).eval() for a in refit.ARMS}
    spectra = SimpleNamespace(
        owners=np.arange(n), indptr=np.arange(n + 1), indices=np.arange(n), values=np.ones(n, "f4"), width=9
    )
    table = data.Device(data.Inputs(spectra, np.empty((n, 0), np.uint8), np.zeros(n, int), {}), "cpu")
    q = issuer.queries(models, table, layout.order)
    result = torch.full((2, layout.scores[-1]), torch.nan)
    for lo, hi, span in layout.tiles(0, len(x.bits), block=4):
        block = issuer.compare(q[span], models["joint"], torch.from_numpy(x.bits[lo:hi]), table.shifts)
        layout.store(result, block, lo, hi, span)
    ids, w = table.observations(slice(None))
    for arm, model in enumerate(models.values()):
        expected = model(ids, w, torch.tensor(np.unpackbits(x.bits, axis=1)).float())
        for i, g in enumerate(x.group):
            torch.testing.assert_close(
                result[arm, layout.scores[i] : layout.scores[i + 1]],
                expected[i, x.off[g] : x.off[g + 1]],
            )


def test_group_axis_rejects_dangling_or_empty_catalogue():
    with pytest.raises(ValueError, match="grouping"):
        issuer.Layout(np.array([0, 1]), np.array([0, 3, 3]))
    with pytest.raises(ValueError, match="grouping"):
        issuer.Layout(np.array([0, 2]), np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="window"):
        list(issuer.Layout(bank().group, bank().off).tiles(1, 100))


def test_reader_keeps_exact_row_order_under_seek_and_reuse(tmp_path):
    rows = bank().bits
    path = tmp_path / "bits"
    rows.tofile(path)
    mapped = np.memmap(path, mode="r", dtype=np.uint8, shape=rows.shape)
    dest = np.empty_like(rows[:4])
    with issuer.PackedReader(mapped) as reader:
        for start in (0, 4, 8, 2, 12):
            reader.read(start, dest)
            np.testing.assert_array_equal(dest, rows[start : start + 4])
        with pytest.raises(ValueError, match="truncated"):
            reader.read(13, dest)


def test_rank_matches_all_target_enumeration_with_missing_and_ties():
    x = bank()
    x.off = np.array([0, 2, 4, 44, 46])
    layout = issuer.Layout(x.group, x.off)
    answers = np.array([40, -1, 0, 28, 2, 3, 45])
    keys = np.array(list("dfebacg"))
    scores = np.random.default_rng(26).integers(0, 5, (2, layout.scores[-1])).astype("f4")
    scores[:, :40] = -np.arange(40)
    scores[:, 26:37] = -24.000001  # raw order differs from target-relative ties
    counts, order, uniform = grade.rank(x, layout, scores, answers, keys)
    shifted = frozen.rotate(keys, x.group)
    for i, g in enumerate(x.group):
        ix = np.flatnonzero(x.group == g)
        for j, s in enumerate(scores):
            row = s[layout.scores[i] : layout.scores[i + 1]]
            rank = np.argsort(-row, kind="stable")[:25] + x.rep_start[g]
            np.testing.assert_array_equal(order[j, i, : len(rank)], rank)
            assert (order[j, i, len(rank) :] == -1).all()
            total = np.zeros(3)
            for k in ix:
                if answers[k] < 0:
                    expected = [25, 0]
                else:
                    higher, tied = metric.place(row, row[answers[k] - x.off[g]])
                    expected = [higher.sum(), tied.sum() - 1]
                if i == k:
                    np.testing.assert_array_equal(counts[0, j, k], expected)
                if shifted[i] == k:
                    np.testing.assert_array_equal(counts[1, j, k], expected)
                total += frozen.credit(*np.array([expected]).T)[0]
            np.testing.assert_allclose(total / len(ix), uniform[j, i])
    assert 0 < frozen.credit(*counts[1, 0].T)[3, 0] < 1 / 25
    cells = grade.summarize(
        counts,
        np.arange(len(keys)),
        x.group,
        np.diff(layout.scores),
        np.where(answers >= 0, 0.7, -1),
        np.where(answers >= 0, 0, -1),
        uniform,
    )
    assert cells["all"]["matches"] == 6 and cells["trial_population"]["owners"] == 5
    assert cells["trial_covered"]["owners"] == 4 and cells["close"]["owners"] == 6
    for arm in refit.ARMS:
        total = cells["all"]["scores"][arm]["rr25"] * 7
        assert total == pytest.approx(cells["covered"]["scores"][arm]["rr25"] * 6)


def test_rank_rejects_an_answer_in_another_formula():
    x = bank()
    with pytest.raises(ValueError, match="answer"):
        grade.rank(x, issuer.Layout(x.group, x.off), None, np.arange(7), np.arange(7))


def test_geometry_uses_alternative_and_detects_drawing_drift():
    x = bank()
    x.bits = np.zeros((16, 1152), "u1")
    x.bits[:, 0] = [1, 2, 1, 7, 3, 1, 12, 12, 12, 12, 12, 12, 4, 8, 16, 4]
    answers = np.array([3, -1, 0, 4, 2, -1, 12])
    reference = x.bits[answers].copy()
    reference[0, 1024] = 101
    reference[2, 900] = 2
    nearest, changed = grade.geometry(x, issuer.Layout(x.group, x.off), answers, reference)
    np.testing.assert_allclose(nearest, [2 / 3, -1, 0, 2 / 3, 0, -1, 1])
    np.testing.assert_array_equal(changed, [1, -1, 2, 0, 0, -1, 0])


def test_tape_rejects_altered_and_nonfinite_scores(tmp_path, monkeypatch):
    x = bank()
    layout = issuer.Layout(x.group, x.off)
    monkeypatch.setattr(issuer, "ROOT", tmp_path / "issue")
    monkeypatch.setattr(issuer, "COMPARISONS", 4)
    monkeypatch.setattr(issuer, "open_bank", lambda pin: (x, layout))
    monkeypatch.setattr(issuer, "binding", lambda *_: {"catalogue": "toy"})
    scores = np.ones((2, 4), "f4")
    scores[1, 2] = np.nan
    pin = issuer.publish(scores, {"binding": {"catalogue": "toy"}})
    with pytest.raises(ValueError, match="receipt"):
        grade.tape("bad")
    with pytest.raises(ValueError, match="nonfinite"):
        grade.tape(pin)
    scores[1, 2] = 0
    scores.tofile(issuer.ROOT / "scores.f32")
    with pytest.raises(ValueError, match="changed scores"):
        grade.tape(pin)


def test_direct_nearest_loss_decomposition_and_equal_neighbors():
    scores = np.array([[1, 0, 0, 3, 5], [1, 0, -1, -2, -1]], dtype="f4")
    pair, count, total, close, width = near.compare(scores, 1, np.array([0.81, 0, 0.81, 0.70, 0.34]))
    assert count == 2
    np.testing.assert_array_equal(pair, [0.25, 0.50])
    np.testing.assert_array_equal(total, [[3, 1], [1, 0]])
    np.testing.assert_array_equal(close[1], [[1, 1], [1, 0]])
    np.testing.assert_array_equal(width, [3, 2])
    values = near.parts(pair[None], total[None], close[1][None])
    np.testing.assert_allclose(values["all"], [[(1 / 4 + 1 / 5) / 2, 1 / 2]])
    np.testing.assert_allclose(values["near"], [[(1 / 2 + 1 / 3) / 2, 1 / 2]])
    np.testing.assert_allclose(values["far"], [[1 / 3, 1]])
    np.testing.assert_allclose(values["near_loss"] + values["far_loss"], 1 - values["all"])
