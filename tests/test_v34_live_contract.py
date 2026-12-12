"""Exercise the independent raw CLI verifier without importing either scorer."""

import numpy as np
import polars as pl
import pytest

from scripts.v35 import raw_equivalence as contract


@pytest.fixture
def tiny():
    inputs = pl.DataFrame({"molecule_id": ["a", "empty", "a", "a"], "smiles": ["CCC", "CO", "CCC", "CC"]})
    scores = inputs.with_row_index("slot").with_columns(
        n_scans=pl.Series([3, 0, 3, 3]),
        **{k: pl.Series([1.0, None, 1.0, -1.0]) for k in contract.COLUMNS},
    )
    return inputs, scores, {"a": 3, "empty": 0}


@pytest.mark.parametrize("wide,nslots,nkeys,edges", [(False, 197, 627, 7177), (True, 485, 1491, 17113)])
def test_fabricated_cases_cross_distinct_dispatch_thresholds(wide, nslots, nkeys, edges):
    scans, roster, counts = contract.fixture(wide=wide)
    _, poisoned = contract.altered(scans, roster)
    assert poisoned.reverse().select(roster.columns).equals(roster)
    assert not {"source", "ll_fwd", "rank", "is_true"} - set(poisoned.columns)
    assert len(roster) == nslots
    groups = {k: set() for k in counts}
    for owner, smi in roster.iter_rows():
        groups[owner].add(smi)
    assert sum(counts[k] * len(v) for k, v in groups.items()) == nkeys > 511
    assert sum(counts[k] * len(v) * (len(v) - 1) // 2 for k, v in groups.items()) == edges
    assert (edges >= 16384) == wide


def test_duplicates_are_one_vote_and_empty_slots_are_missing(tiny):
    inputs, scores, counts = tiny
    contract.check_scores(scores, inputs, counts)
    assert all(r["changed"] == 0 for r in contract.compare(scores, scores).values())
    for change in (
        {"raw": scores["raw"].fill_null(0)},
        {"raw": pl.Series([1.0, None, np.nan, -1.0])},
        {"raw": pl.Series([1.0, None, 0.0, -1.0])},
        {"shared": pl.Series([1.0, None, 1.0, 0.0])},
        {"prior": pl.lit(1.0)},
        {"slot": scores["slot"].reverse()},
        {"n_scans": pl.lit(3)},
    ):
        with pytest.raises(ValueError):
            contract.check_scores(scores.with_columns(**change), inputs, counts)


def test_differential_rejects_one_ulp_without_rank_change(tiny):
    _, scores, _ = tiny
    with pytest.raises(ValueError, match="Numerical drift"):
        contract.compare(scores, scores.with_columns(raw=pl.col("raw") * np.nextafter(1.0, 2.0)))
    with pytest.raises(ValueError, match="null pattern"):
        contract.compare(scores, scores.with_columns(shared=pl.col("shared").fill_null(0)))
    with pytest.raises(ValueError, match="schema"):
        contract.compare(scores, scores.reverse())


def test_only_reviewed_source_delta_and_model_assets_are_allowed():
    old = {k: "old" for k in contract.REQUIRED}
    base = {"projection_base": "p", "schema": "s", "files": old}
    current = old | {"raw_reader.py": "new", "casmi/v34/serving.py": "new"}
    contract.closure(base | {"files": current}, base)
    for modified in (
        current | {"assets/forward.pt": "other"},
        current | {"casmi/v34/physical_grid.py": "other"},
        current | {"archive/scores.parquet": "old"},
        {k: v for k, v in current.items() if k != "assets/config.json"},
    ):
        with pytest.raises(ValueError):
            contract.closure(base | {"files": modified}, base)


def test_wrong_reference_cannot_be_reused(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"files":{}}')
    with pytest.raises(ValueError, match="digest"):
        contract.manifest(tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="fields"):
        contract.manifest(tmp_path, contract.digest(manifest))
