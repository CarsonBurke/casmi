import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.specworld.evaluate_clean_writer import (
    FIT_FORMAT,
    ROUTE_DRAWS,
    TOTAL_DRAWS,
    DrawResolver,
    _mass_candidates,
    _nearest_formula,
    _open_fit,
    _prompt_routes,
    _rank_queries,
)


def test_blind_formula_window_and_draw_routes():
    masses = np.array([99.994, 99.995, 99.997, 100.001, 100.005, 100.006])
    assert _mass_candidates(masses, 100).tolist() == [1, 2, 3, 4]
    assert _mass_candidates(masses, 100, maximum=2).tolist() == [3, 2]
    assert not len(_mass_candidates(masses, 0))
    assert _nearest_formula(np.array([98., 100.]), 99.) == (0, 1.)
    assert _nearest_formula(masses, 100.5)[0] == len(masses) - 1
    assert _nearest_formula(masses, 0) is None
    queries = pl.DataFrame({"qid": [2, 7, 11]})
    plan = _prompt_routes(queries, [["CH4", "C2H6"], [], ["H2O"]], [None, None, .01])
    assert plan.filter(qid=2)["formula"].to_list() == ["CH4", "C2H6", "C2H6"]
    assert plan.filter(qid=11)["planned_draws"].to_list() == list(ROUTE_DRAWS)
    assert plan.filter(qid=11)["fallback_delta_da"].to_list() == [.01] * len(ROUTE_DRAWS)
    assert plan["qid"].unique().to_list() == [2, 11]


def test_issued_unique_keys_and_raw_prefix_use_their_own_budgets():
    key_a, key_b, key_c, key_d, key_e = (x * 14 for x in "ABCDE")
    resolved = [
        ("", "", ""),
        (key_a, "C", "CH4"),
        (key_b, "C", "CH4"),
        (key_c, "C", "CH4"),
        (key_d, "C", "CH4"),
        (key_e, "CC", "C2H6+"),
    ]
    ids = np.zeros((2, TOTAL_DRAWS, 1), dtype=np.uint8)
    done = np.zeros((2, TOTAL_DRAWS), dtype=bool)
    score = np.full((2, TOTAL_DRAWS), np.nan)
    positions = [0, 1, 10, 319, 320, 321, 322]
    ids[0, positions, 0] = [2, 1, 3, 1, 4, 5, 5]
    done[0, positions] = True
    score[0, positions] = [-.5, -2, -.1, 0, 3, -.4, np.nan]
    offers, counts, native = _rank_queries(
        [101, 102], ids, done, score, [("CH4", "C2H6", "H2O")] * 2, lambda rows: [resolved[int(i)] for i in rows[:, 0]],
    )
    assert offers["metric_key"].to_list() == [key_a, key_c, key_e, key_b]
    assert offers["draw"].to_list() == [319, 10, 321, 0]
    assert offers["checked_draw_count"].to_list() == [2, 1, 1, 1]
    assert counts.row(0) == (101, 7, 6, 6, 5, 4, 4)
    assert counts.row(1) == (102, 0, 0, 0, 0, 0, 0)
    assert set(native.filter(budget=16)["metric_key"]) == {key_a, key_b, key_e}
    assert set(native.filter(budget=48)["metric_key"]) == {key_a, key_b, key_c, key_e}


def test_bounded_frontier_matches_exhaustive_ties_and_native_prefixes():
    rng = np.random.default_rng(803)
    raw_draws = np.arange(TOTAL_DRAWS)
    ids = np.broadcast_to(raw_draws[None, :, None], (2, TOTAL_DRAWS, 1)).copy()
    accepted = rng.random(TOTAL_DRAWS) < .82
    keys = rng.integers(0, 260, size=TOTAL_DRAWS)
    score = rng.integers(-7, 0, size=ids.shape[:2]).astype(np.float32)
    score[:, 4] = np.nan
    done = rng.random(ids.shape[:2]) < .94
    parsed = set()

    def resolve(tokens):
        parsed.update(tokens[:, 0])
        return [(str(keys[i]), "C", "CH4" if accepted[i] else "C2H6") for i in tokens[:, 0]]

    offers, counts, native = _rank_queries([10, 20], ids, done, score, [("CH4",) * 3] * 2, resolve)
    for row, qid in enumerate((10, 20)):
        candidate = np.flatnonzero(done[row] & np.isfinite(score[row]) & accepted)
        brute = {}
        for i in sorted(candidate.tolist(), key=lambda i: (-score[row, i], i)):
            brute.setdefault(str(keys[i]), i)
        assert offers.filter(qid=qid).select("metric_key", "draw").rows() == list(brute.items())[:48]
        assert counts.filter(qid=qid)["chemistry_checked"].item() < 140
        for k in (16, 48):
            starts = np.r_[0, np.cumsum(ROUTE_DRAWS)[:-1]]
            prefix = {i for j, n in zip(starts, ROUTE_DRAWS, strict=True)
                      for i in range(j, j + n * k // TOTAL_DRAWS)}
            assert set(native.filter(qid=qid, budget=k)["metric_key"]) == {
                str(keys[i]) for i in candidate if i in prefix
            }
    assert len(parsed) < 250


def test_resolver_reuses_tokens_and_literals_across_frontiers(monkeypatch):
    from casmi.aligned.specrefine import eval as chemistry

    calls = []

    def describe(jobs):
        calls.extend(jobs)
        return [("A" * 14, smi, "CH4") for smi, _ in jobs]

    class Vocab:
        def decode(self, row):
            return "C" if row[0] else "[CH4]"

    monkeypatch.setattr(chemistry, "_describe_draws", describe)
    resolver = DrawResolver(Vocab(), None)
    resolver(np.array([[1], [1], [2]]))
    resolver(np.array([[2], [0], [1]]))
    assert calls == [("C", None), ("[CH4]", None)]
    assert len(resolver.records) == 2
    assert len(resolver.spellings) == 3


def test_blind_fit_binding_requires_plateau_and_exact_checkpoint(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_text("test checkpoint bytes")
    report = {"format": FIT_FORMAT, "plateau_reached": False,
              "outputs": {"generator_checkpoint": receipt.file_digest(checkpoint)}, "inputs": {}}
    fit = tmp_path / "fit.json"
    receipt.write(fit, report)
    with pytest.raises(ValueError, match="plateau"):
        _open_fit(Inputs(), tmp_path)
    receipt.write(fit, report | {"plateau_reached": True})
    assert _open_fit(Inputs(), tmp_path) == (fit, checkpoint, {})
    checkpoint.write_text("substituted checkpoint bytes")
    with pytest.raises(ValueError, match="input changed"):
        _open_fit(Inputs(), tmp_path)
