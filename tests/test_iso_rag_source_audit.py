import numpy as np
import polars as pl

from casmi.chem import metric_key
from scripts.iso_rag.source_audit import (
    exact_hits,
    query_groups,
    source_unions,
    standard_catalogue,
    summaries,
    take_database_rows,
)


def test_exact_truth_reach_compares_corrected_drawings_and_keeps_miss_scopes_separate():
    truth_smi = "O=c1cccc[nH]1"
    truth_key = metric_key(truth_smi)
    panels = pl.DataFrame({
        "panel": ["z_np", "z_np", "z_np"], "qid": [1, 2, 3],
        "truth_smiles": [truth_smi, "CO", "CCO"], "truth_formula": ["C5H5NO", "CH4O", "C2H6O"],
        "truth_key": [truth_key, metric_key("CO"), metric_key("CCO")],
        "nomination_reached": [False, True, True],
        "ranking_truth_scored": [False, False, True], "ranking_expected_rr25": [0., 0., 0.],
        "db_present": [False, True, True],
        "corpus_has_high_res": [False, True, True],
    })
    sources = pl.DataFrame({
        "source": ["db"] * 3, "record_id": ["a", "b", "c"],
        "smiles": ["Oc1ccccn1", "CO", "CCO"],
        "formula": ["C99H200", "CH4O", "C2H6O"],
        "ik14": ["A", "B", "C"],
        "metric_key": [None, metric_key("CO"), metric_key("CCO")],
        "new_experimental": [False, True, False],
    })
    witnessed = exact_hits(sources, panels, workers=1)
    result = summaries(query_groups(panels), witnessed.select("source", "metric_key", "new_experimental")).row(0, named=True)
    assert result["db_absent_omitted_hits"] == 1
    assert result["known_db_omitted_hits"] == 0
    assert result["exact_hits_ranked_panel_miss"] == 3
    assert result["exact_hits_scored_miss"] == 1
    assert result["new_corpus_acquisition_on_ranked_panel_miss"] == 1
    assert result["first_high_res_corpus_reference"] == 0


def test_database_projections_respect_physical_ordinals_and_unique_standard_ids(tmp_path, monkeypatch):
    from scripts.iso_rag import source_audit

    monkeypatch.setattr(source_audit, "DB_BATCH", 2)
    path = tmp_path / "db.parquet"
    rows = pl.DataFrame({
        "ik14": ["A", "B", "C", "D", "E", "F"], "formula": ["CH4"] * 6,
        "smiles": ["C"] * 6, "in_pubchem": [True, False, True, False, False, True],
    })
    rows.write_parquet(path, row_group_size=3)
    assert take_database_rows(path, np.array([0, 2, 4, 5]))["ik14"].to_list() == ["A", "C", "E", "F"]
    source = pl.DataFrame({"source": ["db"] * 5, "ik14": ["A", "A", "B", "E", "G"]})
    result = standard_catalogue(path, source).row(0, named=True)
    assert result["standard_keys"] == 4
    assert result["in_frozen_db"] == 3
    assert result["missing_standard_keys"] == 1
    assert result["in_frozen_pubchem"] == 1


def test_requested_external_union_excludes_baseline_and_enveda():
    hits = pl.DataFrame({"source": ["competition_train", "enveda180", "chebi", "massspecgym_v1"],
                         "metric_key": ["A", "B", "C", "C"], "new_experimental": [False] * 4})
    combined, _ = source_unions(hits)
    assert combined.filter(source="requested_external_union")["metric_key"].to_list() == ["C"]
    assert set(combined.filter(source="public_external_union")["metric_key"]) == {"B", "C"}
