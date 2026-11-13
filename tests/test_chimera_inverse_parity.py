import json
from argparse import Namespace

import numpy as np
import polars as pl
import pytest

from casmi.studies import chimera_inverse_parity as p


def sample_tables():
    rows = []
    for qid in range(24):
        for k in range(5):
            rows.append({"qid": qid, "ik14": f"{qid}:{k}", "smiles": "C", "formula": "F",
                         **{c: float(k if k < 4 else 100) * (i + 1) for i, c in enumerate(p.COLS)}})
    short = pl.DataFrame(rows)
    sample = short.filter(pl.col("ik14").str.ends_with(":4").not_()).select(*p.KEYS, "smiles", "formula")
    return sample, short


def test_reference_uses_full_query_sd_without_reselection():
    sample, short = sample_tables()
    reference = p.reference_table(sample, short)
    for i, c in enumerate(p.COLS):
        np.testing.assert_allclose(reference[f"sd_{c}"], np.std([0, 1, 2, 3, 100], ddof=1) * (i + 1))
    with pytest.raises(ValueError, match="no resampling"):
        p.reference_table(sample.head(95), short)
    with pytest.raises(ValueError, match="spelling differs"):
        p.reference_table(sample.with_columns(pl.lit("CC").alias("smiles")), short)
    with pytest.raises(ValueError, match="no reselection"):
        p.reference_table(sample, short.with_columns(pl.lit(0.).alias("xe_mean")))


def feature_table(old=None, new=None):
    if old is None:
        old = np.arange(96, dtype=float)
    if new is None:
        new = old.copy()
    return pl.DataFrame({"qid": np.repeat(np.arange(24), 4), "formula": ["F"] * 96,
        "old_inv_mean": old, "inv_mean": new, "sd_inv_mean": np.ones(96)})


def test_raw_offsets_tail_guards_and_meaningful_order_are_independent():
    exact = feature_table()
    assert p.passes(p.feature_metrics(exact, "inv_mean"))
    shifted = exact.with_columns(pl.col("inv_mean") + .01)
    assert not p.passes(p.feature_metrics(shifted, "inv_mean"))
    old = np.arange(96, dtype=float)
    old[1] = .02
    swapped = old.copy()
    swapped[:2] = old[1::-1]
    m = p.feature_metrics(feature_table(old, swapped), "inv_mean")
    assert m["pearson"] > p.LIMITS["pearson_min"]
    assert m["normalized_error"]["p95"] == 0
    assert m["normalized_error"]["max"] < p.LIMITS["normalized_max_max"]
    assert m["order"]["meaningful_strict_reversals"] == 1
    assert not p.passes(m)
    old[1] = .005
    swapped[:2] = old[1::-1]
    m = p.feature_metrics(feature_table(old, swapped), "inv_mean")
    assert m["order"]["strict_reversals"] == 1
    assert m["order"]["meaningful_strict_reversals"] == 0
    assert p.passes(m)
    bad = exact.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(pl.col("inv_mean") + .1)
                             .otherwise(pl.col("inv_mean")).alias("inv_mean"))
    assert not p.passes(p.feature_metrics(bad, "inv_mean"))


def test_all_six_columns_gate_separately_and_receipts_bind_scores(tmp_path):
    sample, short = sample_tables()
    reference = p.reference_table(sample, short)
    reference.write_parquet(tmp_path / "reference.parquet")
    prepared = {"complete": True, "limits": p.LIMITS, "columns": p.COLS, "bindings": {},
                "outputs": p.bind([tmp_path / "reference.parquet"])}
    (tmp_path / "prepare.json").write_text(json.dumps(prepared))
    target = tmp_path / "current"
    target.mkdir()
    scores = reference.select(*p.KEYS, *[pl.col(f"old_{c}").alias(c) for c in p.COLS])
    scores = scores.with_columns((pl.col("xe_mean") + 1.).alias("xe_mean"))
    scores.write_parquet(target / "scores.parquet")
    scored = {"complete": True, "limits": p.LIMITS, "producer": "current", "columns": p.COLS, "bindings": {},
              "outputs": p.bind([target / "scores.parquet"])}
    (target / "score.json").write_text(json.dumps(scored))
    with pytest.raises(SystemExit):
        p.compare(Namespace(out=tmp_path, producer="current"))
    report = json.loads((target / "comparison.json").read_text())
    assert not report["passed"] and len(report["metrics"]) == 6
    assert p.passes(report["metrics"]["inv_mean"])
    assert not p.passes(report["metrics"]["xe_mean"])
    assert report["bindings"][str((target / "scores.parquet").resolve())] == p.digest(target / "scores.parquet")
