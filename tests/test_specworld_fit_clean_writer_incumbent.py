import numpy as np
import polars as pl
import pytest

from casmi.stage2_v5.features import FeatureSpec, drop_writer_features
from scripts.specworld.fit_clean_writer_incumbent import CATALOGUE_FLAGS, SUFFIX, append_clean, clean_features


def fixtures():
    keep, added = "A" * 14, "B" * 14
    parent = pl.DataFrame({
        "qid": [1], "bag_id": [99], "ik14": [keep], "metric_key": [keep], "formula": ["CH4"],
        "generated": [False], "guided": [False], "in_k128": [1], "writer_v5": [4.5],
        **{flag: [True] for flag in CATALOGUE_FLAGS},
    })
    candidates = pl.DataFrame({
        "qid": [1, 1], "metric_key": [keep, added], "smiles": ["C", "CC"], "formula": ["CH4", "C2H6"],
        "source_rank": [1, 2], "gen_score": [-5., -8.], "writer_canon": [-2., -3.], "writer_pmi": [.1, .2],
    })
    return parent, candidates, parent.select("qid", "bag_id"), candidates.filter(pl.col("metric_key") == added).select(
        "qid", "metric_key",
    )


def test_append_keeps_incumbent_features_and_only_accepts_independent_c3():
    parent, candidates, owners, mask = fixtures()
    rows, count = append_clean(parent, candidates, owners, mask)
    assert count == 1
    assert rows.filter(~pl.col("from_clean_writer")).select(parent.columns).equals(parent)
    new = rows.filter("from_clean_writer")
    assert new["generated"].item() and not new["in_pubchem"].item()
    assert new["in_k128"].item() == 0 and new["writer_v5"].null_count() == 1
    assert new["writer_clean_canon"].to_list() == [-3.]
    with pytest.raises(ValueError, match="independent generated"):
        append_clean(parent, candidates, owners, parent.select("qid", "metric_key"))


def test_clean_writer_channels_share_writer_dropout_and_preserve_missing_evidence():
    rows, _ = append_clean(*fixtures())
    base = np.ones((len(rows), 1), dtype=np.float32)
    features, spec = clean_features(rows, base, FeatureSpec(("base",), (0,), "capped_prior", True, True))
    assert spec.names == ("base", *SUFFIX)
    assert np.isnan(features[0, 1:]).all()
    assert np.isfinite(features[1, 1:]).all()
    assert np.isnan(drop_writer_features(features, spec)[:, 1:]).all()
