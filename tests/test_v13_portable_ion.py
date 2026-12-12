"""Only the 15 strictly priced metric leaders are eligible to exchange ranks."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import v13_portable_ion as ion


def roster(monkeypatch, n):
    literals = [f"x{i}" for i in range(n)] + ["early", "late"]
    keys = {s: s for s in literals} | {"early": "x0", "late": "x0"}
    original = ion.issue_top25_from_scores

    def issue(*args, **kwargs):
        return original(*args, **kwargs, key_map=keys)

    monkeypatch.setattr(ion, "issue_top25_from_scores", issue)
    slots = pl.DataFrame({"qid": [7] * len(literals), "ik14": literals, "smiles": literals})
    return slots, np.r_[20.0 - np.arange(n), 19.5, 1.5]


def test_moving_one_key_keeps_the_alias_from_becoming_its_representative(monkeypatch):
    slots, scores = roster(monkeypatch, 17)
    head = ion.prefix(slots, scores)
    assert head.qids.tolist() == [7]
    update = np.zeros((1, 15))
    update[0, 0] = -1000.0
    delta = head.delta(scores, update)
    assert delta[0] == delta[-2] == -14
    assert delta[-1] == 0
    listed, _ = ion.issue_top25_from_scores(slots, scores + delta, k=17)
    assert listed["smiles"].to_list() == [[*[f"x{i}" for i in range(1, 15)], "x0", "x15", "x16"]]


@pytest.mark.parametrize("n,tie", [(14, None), (16, 3), (16, 15)])
def test_short_or_tied_list_preserves_full_native_order(monkeypatch, n, tie):
    slots, scores = roster(monkeypatch, n)
    if tie is not None:
        scores[tie] = scores[tie - 1]
    head = ion.prefix(slots, scores)
    assert head.positions.shape == (0, 15)
    assert not head.delta(scores, head.anchor).any()
