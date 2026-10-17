"""Check whether the audit distinguishes proposal, chemistry and retention boundaries."""

import importlib.util
from pathlib import Path

import polars as pl
import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/experiments/audit_generation_cases.py"
SPEC = importlib.util.spec_from_file_location("audit_generation_cases", PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def raw(*rows):
    return pl.DataFrame(rows, schema={"metric_key": pl.String, "status": pl.String}, orient="row")


def retained(*keys):
    return pl.DataFrame({"metric_key": list(keys), "union_rank": list(range(1, len(keys) + 1))},
                        schema={"metric_key": pl.String, "union_rank": pl.UInt32})


@pytest.mark.parametrize('rank', [None, 129])
def test_valid_product_identity_outside_shortlist_is_not_retained(rank):
    products = pl.DataFrame({'metric_key': ['truth', 'other'], 'union_rank': [rank, 1]},
                            schema={'metric_key': pl.String, 'union_rank': pl.Int64})
    assert audit.retained_products(products)['metric_key'].to_list() == ['other']
    assert audit.classify_truth(raw(('truth', 'valid')), products, 'truth') == 'valid_truth_filtered_retention'


def test_retention_requires_rank_evidence_and_distinct_positive_positions():
    with pytest.raises(ValueError, match='union_rank'):
        audit.retained_products(pl.DataFrame({'metric_key': ['truth']}))
    for keys, ranks in [(['a'], [0]), (['a'], [-1]), (['a', 'b'], [1, 1]), (['a', 'a'], [1, 2])]:
        with pytest.raises(ValueError):
            audit.retained_products(pl.DataFrame({'metric_key': keys, 'union_rank': ranks}))


def test_explicit_shortlist_cutoff_and_empty_products():
    assert audit.retained_products(retained('a', 'b'), 1)['metric_key'].to_list() == ['a']
    assert audit.retained_products(retained()).is_empty()


def test_valid_truth_dropped_by_retention_is_not_missing_generation():
    # The same metric identity may appear through several molecular spellings.
    samples = raw(("truth", "valid"), ("truth", "valid"), ("other", "valid"))
    assert audit.classify_truth(samples, retained("other"), "truth") == "valid_truth_filtered_retention"
    assert audit.classify_truth(samples, retained("truth"), "truth") == "retained"


def test_raw_formula_rejection_is_not_a_valid_truth_or_an_absent_path():
    samples = raw(("truth", "formula_mismatch"), ("other", "valid"))
    assert audit.classify_truth(samples, retained("other"), "truth") == "truth_key_present_but_rejected"
    assert audit.classify_truth(samples, retained("other"), "missing") == "no_raw_truth_key"


def test_inserted_truth_cannot_be_reported_as_recovered():
    with pytest.raises(ValueError, match="no valid raw source"):
        audit.classify_truth(raw(("truth", "formula_mismatch")), retained("truth"), "truth")


def test_missing_consumed_shard_cannot_hide_behind_other_hashes():
    with pytest.raises(ValueError, match="consumed output names differ"):
        audit.require_output_names(
            {"readout.json": "sha"}, {"raw.parquet", "products.parquet", "readout.json"}
        )


def test_condition_receipt_must_bind_this_run_files(tmp_path):
    run = tmp_path / "run"
    outputs = {
        name: {"path": f"run/conditions/{name}", "sha256": "sha"}
        for name in ("contexts.json", "conditions.npz", "acquisitions.npz")
    }
    assert {p for p, _ in audit.condition_bindings(tmp_path, run, outputs)} == {
        run / "conditions" / name for name in outputs
    }
    outputs["contexts.json"]["path"] = "different_run/conditions/contexts.json"
    with pytest.raises(ValueError, match="path differs from this run"):
        audit.condition_bindings(tmp_path, run, outputs)


def test_condition_receipt_requires_all_consumed_arrays(tmp_path):
    with pytest.raises(ValueError, match="consumed output names differ"):
        audit.condition_bindings(tmp_path, tmp_path / "run", {})
