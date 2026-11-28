import numpy as np
import polars as pl

from casmi import receipt
from scripts.frag_physics.roster import Inputs
from scripts.specworld import read_clean_writer_c3_routing as trace


def test_raw_truth_requires_complete_finite_formula_compatible_draw(tmp_path, monkeypatch):
    monkeypatch.setattr(trace, "RUN", tmp_path)
    monkeypatch.setattr(trace, "ROUTE_NAMES", ("formula-1", "formula-2"))
    monkeypatch.setattr(trace, "ROUTE_DRAWS", (3, 1))
    base = tmp_path / "outer-decode/w1"
    base.mkdir(parents=True)
    labels = pl.DataFrame({"qid": [1, 2, 3, 4], "truth_key": ["A", "B", "C", "D"],
                           "truth_formula": ["CH4"] * 4})
    plans = pl.DataFrame({"qid": [1, 2, 3, 4, 1, 2, 3, 4], "route": [0] * 4 + [1] * 4,
                          "formula": ["CH4", "H4C", "C2H6", "CH4"] + ["C2H6"] * 4})
    plans.write_parquet(base / "prompts.parquet")
    for i, (draws, tokens) in enumerate(((3, [[4, 4, 4], [2, 2, 2], [3, 3, 3], [4, 4, 0]]),
                                         (1, [[1], [2], [3], [4]])), 1):
        done = np.ones((4, draws), dtype=bool)
        scores = np.zeros((4, draws))
        if i == 1:
            done[3, 0] = False
            scores[3, 1] = -np.inf
        np.savez(base / f"formula-{i}_w0p00.npz", qids=np.arange(1, 5),
                 ids=np.array(tokens)[:, :, None], done=done, score_cond=scores)
    meta = {"outputs": {f"w1/{p.name}": receipt.file_digest(p) for p in base.iterdir()}}

    def resolve(tokens):
        return [(chr(ord("A") + int(value) - 1), "", "CH4") for value in tokens[:, 0]]

    compatible, decoded, checked = trace.raw_hits(Inputs(), meta, labels, {1}, resolve)
    assert compatible == {1, 2, 4}
    assert decoded == {1, 2}
    assert checked == 4
