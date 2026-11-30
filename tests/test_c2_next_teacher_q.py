from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.c2_next.teacher_q import (
    SLATE,
    TOKEN_FILES,
    TOKEN_FORMAT,
    admit_rows,
    canonical_scores,
    open_admission,
    partition_support,
)
from scripts.frag_physics.roster import Inputs


def slate(*records):
    return pl.DataFrame(records, schema=SLATE, orient="row")


def test_admission_checks_exact_literal_and_all_signed_truths():
    truth = slate((1, "A" * 14, "CCO", "C2H6O"), (2, "B" * 14, "CC=O", "C2H4O"))
    negative = slate((1, "C" * 14, "COC", "C2H6O"))
    rows = pl.concat([negative, truth])
    assert admit_rows(rows, truth, truth, negative.lazy()).equals(rows.sort("qid", "metric_key"))

    with pytest.raises(ValueError, match="misses a signed V4 truth"):
        admit_rows(rows.filter(pl.col("qid") == 1), truth, truth, negative.lazy())
    with pytest.raises(ValueError, match="unsigned drawing"):
        changed = rows.with_columns(smiles=pl.col("smiles").str.replace("COC", "CCC"))
        admit_rows(changed, truth, truth, negative.lazy())
    with pytest.raises(ValueError, match="invalid Writer teacher slate"):
        admit_rows(pl.concat([rows, negative]), truth, truth, negative.lazy())


def test_teacher_requires_every_score_finite():
    assert canonical_scores(np.array([-1., -2.]), 2).to_list() == [-1., -2.]
    with pytest.raises(ValueError, match="coverage is incomplete"):
        canonical_scores(np.array([-1., np.nan]), 2)
    with pytest.raises(ValueError, match="coverage is incomplete"):
        canonical_scores(np.array([-1.]), 2)


def test_cpu_admission_preserves_unspellable_truth_and_reuses_signed_bytes(tmp_path):
    rows = slate((1, "A" * 14, "CCO", "C2H6O"), (1, "B" * 14, "COC", "C2H6O"),
                 (2, "C" * 14, "OCC", "C2H6O"), (3, "D" * 14, "OCC", "X5"))
    truth = rows[[0, 2, 3]].select("qid", "metric_key")
    literals = pl.DataFrame({"ik14": ["0", "1", "2"], "smiles": ["CCO", "COC", "OCC"]})
    admitted, unsupported = partition_support(
        rows, truth, literals, np.array([False, False, True]), np.array([True, True, True, False]),
    )
    assert admitted["metric_key"].to_list() == ["C" * 14]
    assert unsupported.select("metric_key", "reason", "is_truth").rows() == [
        ("A" * 14, "canonical_spelling", True), ("B" * 14, "canonical_spelling", False),
        ("D" * 14, "formula_vocabulary", True),
    ]
    selected = tmp_path / "slate.parquet"
    tokens = tmp_path / "tokens"
    tokens.mkdir()
    rows.write_parquet(selected)
    admitted.write_parquet(tokens / "admitted.parquet")
    unsupported.write_parquet(tokens / "unsupported.parquet")
    for name in TOKEN_FILES:
        (tokens / name).write_text("test binding")
    stamp = {
        "format": TOKEN_FORMAT, "fold": 0, "slate": receipt.file_digest(selected), "candidates": 4,
        "owners": 3, "admitted": 1, "unsupported": 3,
        "outputs": {p.name: receipt.file_digest(p) for p in tokens.iterdir()},
    }
    top = tokens / "manifest.json"
    receipt.write(top, stamp)
    args = (tokens, receipt.file_digest(top)["sha256"], 0, selected, stamp["slate"]["sha256"])
    _, read, dropped = open_admission(*args, Inputs())
    assert read.equals(admitted) and dropped.equals(unsupported)
    (tokens / "sp_tok.npy").write_text("changed")
    with pytest.raises(ValueError, match="signed input changed"):
        open_admission(*args, Inputs())
