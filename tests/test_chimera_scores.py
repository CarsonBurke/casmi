"""Identity cleanup is independent of targets and respects molecular spellings."""

import polars as pl
import pytest

from casmi.chem import metric_key
from casmi.studies.chimera_scores import identity_cleanup, metadata, reuse_scores


def frame(smiles):
    return pl.DataFrame({"qid": [0] * len(smiles), "ik14": [f"I{i:013d}" for i in range(len(smiles))],
                         "smiles": smiles, "formula": ["C3H6O"] * len(smiles),
                         "mono": [58.] * len(smiles), "query_mass": [58.] * len(smiles)}).cast({"qid": pl.UInt32})


def test_canonical_overlap_and_duplicates_removed_without_truth_fields():
    new = frame(["CC(C)=O", "CC(O)=C", "CCC=O"])
    ids = new.select("qid", "ik14").with_columns(metric_key=pl.Series([metric_key(s) for s in new["smiles"]]))
    old = frame(["CC(C)=O"]).with_columns(ik14=pl.lit("OLD"), formula=pl.lit("H6C3O"))
    kept, keys, old_keys, report = identity_cleanup(new, ids, old, workers=1)
    assert kept["smiles"].to_list() == ["CCC=O"]
    assert report["new_metric_duplicates_removed"] == 1
    assert report["old_metric_overlaps_removed"] == 1
    assert old_keys["ik14"].to_list() == ["OLD"]
    assert keys["metric_key"].to_list() == [metric_key("CCC=O")]


def test_metric_ids_are_required_for_every_admitted_row():
    new = frame(["CCC=O"])
    with pytest.raises(ValueError, match="lacks"):
        identity_cleanup(new, pl.DataFrame(schema={"qid": pl.UInt32, "ik14": pl.String, "metric_key": pl.String}),
                         new.head(0), workers=1)


def test_score_cache_reuse_requires_spelling_and_preserves_real_nulls():
    new = frame(["CC(C)=O", "CC(O)=C", "CCC=O"])
    source = new.with_columns(pl.when(pl.col("ik14") == "I0000000000001").then(pl.lit("CC(C)=O"))
                              .otherwise(pl.col("smiles")).alias("smiles"))
    scores = new.select("qid", "ik14").with_columns(score=pl.Series([1., 2., None]))
    kept, missing = reuse_scores(new, source, scores, ["score"])
    assert kept["score"].to_list() == [1., None]
    assert missing["ik14"].to_list() == ["I0000000000001"]


def test_metadata_preserves_admitted_representation_and_db_priors_adds_route():
    new = frame(["CC(C)=O", "CCC=O"])
    old = new.head(1).with_columns(smiles=pl.lit("CC(O)=C"), in_pubchem=pl.lit(True), generated=pl.lit(False),
                                  n_routes=pl.lit(3, pl.UInt32), pc_literature=pl.lit(9.), edit_kind=pl.lit("move"))
    schema = old.schema
    out = metadata(new, old, schema)
    assert out["smiles"].to_list() == new["smiles"].to_list()
    assert out["generated"].to_list() == [True, True]
    assert out["n_routes"].to_list() == [4, 1]
    assert out["in_pubchem"].to_list() == [True, False]
    assert out["pc_literature"].to_list() == [9., 0.]
    assert out["edit_kind"].to_list() == ["move", None]
