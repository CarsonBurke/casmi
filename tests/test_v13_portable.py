"""The v13 hook accepts only aligned energy changes and paid extra candidates."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.v8_unify.replay import issue_top25_from_scores
from scripts.discovery.v13_portable_evidence import apply


@pytest.fixture
def rows():
    return pl.DataFrame(
        {
            "qid": [5, 5, 9],
            "smiles": ["CC", "OC", "N"],
            "ik14": ["b", "a", "c"],
            "member": [True, False, False],
        }
    ), np.array([1.0, 0.0, 0.0])


def test_control_is_identity(rows):
    slots, scores, report = apply(*rows, None)
    assert slots is rows[0] and scores is rows[1] and report == {"active": False, "added": 0, "changed": 0}


def test_source_merge_and_first_metric_hit(rows):
    def evidence(slots, scores, *, queries_path):
        assert queries_path == Path("queries") and "member" in slots
        assert not scores.flags.writeable
        return np.array([0.0, 2.0, 0.0]), pl.DataFrame(
            {"qid": [5, 5], "smiles": ["CO", "F"], "ik14": ["d", "e"], "score": [3.0, 1.5]}
        )

    slots, scores, report = apply(*rows, evidence, queries_path=Path("queries"))
    issued, _ = issue_top25_from_scores(
        slots, scores, key_map={"OC": "a", "CO": "a", "N": "c", "CC": "b", "F": "e"}
    )
    assert issued["smiles"].to_list() == [["CO", "F", "CC"], ["N"]]
    assert report == dict(active=True, changed=1, added=2)
    assert rows[0].height == 3 and rows[1].tolist() == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("invalid", [np.ones(1), np.ones((3, 1)), np.ones(3, np.float32), np.full(3, np.nan)])
def test_misaligned_delta_refused(rows, invalid):
    with pytest.raises(ValueError, match="delta"):
        apply(*rows, lambda *_: (invalid, None))


@pytest.mark.parametrize(
    "bad", [{"qid": 42}, {"smiles": "C;O"}, {"smiles": ""}, {"score": np.inf}, {"ik14": None}]
)
def test_invalid_offer_refused(rows, bad):
    offer = pl.DataFrame([dict(qid=5, smiles="CN", ik14="e", score=3.0) | bad])
    with pytest.raises(ValueError, match="offer"):
        apply(*rows, lambda *_: (None, offer))
