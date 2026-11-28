import numpy as np
import torch

from scripts.aligned.stage1_guided_decode import _sample_prefixes
from scripts.specworld.evaluate_np_denovo import _draw_prefix


def test_prefix_sampling_runs_each_draw_block_once_and_preserves_order():
    class Workspace:
        width, q_batch, cursor = 2, 2, 0

        def sample_rounds(self, heavy, rounds, *, hydrogens):
            count = rounds * self.width
            draws = torch.arange(self.cursor, self.cursor + count).expand(self.q_batch, -1)
            self.cursor += count
            return draws.unsqueeze(-1), draws, draws, draws > 1

    ws = Workspace()
    outputs = (np.zeros((1, 8, 1), np.uint8), np.zeros((1, 8)), np.zeros((1, 8)), np.zeros((1, 8), bool))
    durations = np.zeros(3)
    _sample_prefixes(ws, None, None, (2, 4, 8), outputs, durations)
    np.testing.assert_array_equal(outputs[0].ravel(), np.arange(8))
    np.testing.assert_array_equal(outputs[1].ravel(), np.arange(8))
    np.testing.assert_array_equal(outputs[3].ravel(), np.arange(8) > 1)
    assert ws.cursor == 8
    assert (durations >= 0).all()


def test_each_formula_route_contributes_its_own_prefix():
    routes = [tuple(np.arange(a, a + m)[None] for _ in range(3))
              for a, m in ((0, 320), (512, 128), (1024, 64))]
    expected = np.r_[np.arange(40), np.arange(512, 528), np.arange(1024, 1032)][None]
    assert all(np.array_equal(result, expected) for result in _draw_prefix(routes, 64))


def test_formula_grouping_stably_orders_heavy_atoms_and_restores_qids():
    from casmi.chem import ELEMENT_INDEX, ELEMENTS
    from scripts.aligned.stage1_guided_decode import _formula_size_order

    rows = np.zeros((5, len(ELEMENTS)), np.int32)
    rows[:, ELEMENT_INDEX["C"]] = [10, 2, 2, 1, 8]
    rows[:, ELEMENT_INDEX["H"]] = [3, 5, 2, 3, 8]
    qids = np.array([34, 41, 88, 90, 91])
    order = _formula_size_order(rows)
    np.testing.assert_array_equal(order, [3, 1, 2, 4, 0])
    np.testing.assert_array_equal(qids[order][np.argsort(order)], qids)


def test_cohort_batching_preserves_exact_offers_and_counts():
    import polars as pl

    from scripts.specworld.evaluate_np_denovo import ROUTE_DRAWS, _issue_batch

    qids = np.array([23, 36, 99])
    formulas = [("CH4", "C2H6", "C3H8")] * len(qids)
    routes = []
    for route, draws in enumerate(ROUTE_DRAWS):
        ids = np.zeros((len(qids), draws, 2), np.uint8)
        ids[:, :, 0] = route
        ids[:, :, 1] = np.arange(draws) % 63
        done = np.ones(ids.shape[:2], bool)
        scores = np.broadcast_to(-np.arange(draws, dtype=np.float32), done.shape)
        routes.append((ids, done, scores))

    def resolve(tokens):
        return [(f"key-{r}-{n}", "C", formulas[0][r]) for r, n in tokens]

    full = _issue_batch(qids, formulas, routes, resolve)
    split = [
        _issue_batch(qids[rows], [formulas[i] for i in rows],
                     [tuple(column[rows] for column in route) for route in routes], resolve)
        for rows in ([1], [2, 0])
    ]
    for (offers, counts, _), parts in zip(full, zip(*split, strict=True), strict=True):
        assert offers.equals(pl.concat([part[0] for part in parts]).sort("qid", "source_rank"))
        assert counts.equals(pl.concat([part[1] for part in parts]).sort("qid"))
