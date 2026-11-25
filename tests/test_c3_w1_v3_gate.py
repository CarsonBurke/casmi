import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch.c3_w1_v3_gate import ARMS, BASE_SETTINGS, compare, score_probabilities


def test_matched_budget_keeps_absence_and_archived_rescue_separate():
    initial = np.r_[[.8] * 4, [.2] * 16]
    improved = np.r_[[.1], [.8] * 3, [.9], [.2] * 15]
    q = pl.DataFrame({
        "qid": list(range(20)), "family": list(range(20)), "control_hit": [True, False, False, False, False] + [True] * 15,
        "in_470": [False, True, True, True, False] + [False] * 15,
        "rr_delta": [0., .5, .25] + [0.] * 17,
        **{name: initial if name.startswith("v2_") else improved for name in ARMS},
    })
    rows = compare(q.reverse())
    assert rows[0]["arms"]["v2_norag"]["truth_absent"] == 0
    assert rows[0]["arms"]["v3_norag"]["truth_absent"] == 1
    assert rows[0]["arms"]["v3_norag"]["known_rescues"] == 0
    assert rows[1]["v3_minus_v2"]["norag"]["known_rescues_delta"] == 0
    assert rows[1]["v3_minus_v2"]["norag"]["absent_truths_delta"] == 1


def test_v3_score_requires_the_exact_receipt_and_physical_order(tmp_path):
    score = tmp_path / "w1_norag.parquet"
    native = pl.DataFrame({"bag_id": [0, 0], "qid": [0, 0], "ik14": ["A", "B"]})
    bags = pl.DataFrame({"bag_id": [0], "qid": [0], "spectra": [[3]]})
    rows = native.with_columns(score=pl.Series([1., 2.]), p_absent=.55)
    binding = {"checkpoint": {"sha256": "fixed"}}
    manifest = score.with_suffix(".receipt.json")

    def write(values):
        values.write_parquet(score)
        receipt.write(manifest, {"inputs": binding, "config": BASE_SETTINGS, "output": receipt.file_digest(score)})

    write(rows)
    assert score_probabilities(score, binding, rag=False, native=native, bags=bags).to_list() == [.55]
    with pytest.raises(ValueError, match="frozen W1 roster"):
        score_probabilities(score, {}, rag=False, native=native, bags=bags)
    write(rows.reverse())
    with pytest.raises(ValueError, match="candidate order"):
        score_probabilities(score, binding, rag=False, native=native, bags=bags)
