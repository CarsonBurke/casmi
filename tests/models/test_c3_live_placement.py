import numpy as np
import polars as pl
import pytest

from casmi.aligned import c3_issuance
from casmi.aligned.c3_placement import ACTIONS, FEATURES, FORMAT, Placement, risk_basis


def model():
    widths = len(FEATURES)
    return Placement({
        "format": FORMAT,
        "features": FEATURES,
        "candidate_mean": np.zeros(widths),
        "candidate_scale": np.ones(widths),
        "candidate_w": np.r_[3., np.zeros(2 * widths)],
        "query_mean": np.zeros(7),
        "query_scale": np.ones(7),
        "query_w": np.zeros((risk_basis(np.zeros((1, 14))).shape[1], len(ACTIONS))),
    })


def test_acquisition_processing_rejects_aliases_and_missing_ce():
    q = pl.DataFrame({"qid": [7, 9], "spectra": [[0, 1], [2]]})
    route = q.with_columns(p_absent=pl.lit(.75))
    domains = np.array(["orbitrap", "orbitrap", "qtof"])
    ce = np.full((3, 2), np.nan)
    assert c3_issuance.acquire(route, q, domains, ce)["admit"].to_list() == [False, True]
    with pytest.raises(ValueError, match="live scan lists"):
        c3_issuance.acquire(route.with_columns(spectra=pl.Series([[0], [2]])), q, domains, ce)


def test_issuance_preserves_bypassed_query_and_uses_ordered_slots(monkeypatch):
    ranked = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "z"], "smiles": ["a", "b", "z"],
                           "score": [1., 1., .7]})
    key = {"a": "A" * 14, "b": "B" * 14, "z": "Z" * 14}
    monkeypatch.setattr(c3_issuance, "metric_keys", lambda smiles, _: np.asarray([key[k] for k in smiles]))
    before = pl.DataFrame({"qid": [0, 1], "smiles": [["a", "b"], ["z"]]})
    candidates = pl.DataFrame({"qid": [0, 1], "key": ["C" * 14, "D" * 14], "smiles": ["c", "d"],
                               **{name: [1., 1.] for name in FEATURES}})
    route = pl.DataFrame({"qid": [0, 1], "p_absent": [1., 1.], "admit": [True, False]})
    after, actions = c3_issuance.issue(before, ranked, candidates, route, model(), workers=1)
    assert after["smiles"].to_list() == [["c", "a", "b"], ["z"]]
    assert actions["slots"].to_list() == [[1], []]
