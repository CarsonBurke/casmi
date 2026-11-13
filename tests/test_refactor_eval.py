"""Fixed-shortlist evaluation rejects feature coverage leaks and uses paired query deltas."""

import numpy as np
import polars as pl
import pytest

from casmi.studies import refactor_eval as ev


def test_feature_contract_rejects_truncation_duplicates_and_missing(tmp_path, monkeypatch):
    short = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["a", "b", "c"], "fwd_ll": [1., 2., 3.]})
    path = tmp_path / "short.parquet"
    short.write_parquet(path)
    monkeypatch.setattr(ev, "SHORT", path)
    extra = short.select("qid", "ik14").with_columns(new=pl.lit(0.0))
    p = tmp_path / "extra.parquet"
    extra.write_parquet(p)
    assert ev.validate_extra(p)["rows"] == 3
    for bad in [extra.head(2), extra[[0, 0, 2]], extra.with_columns(new=pl.lit(None, pl.Float64)),
                extra.with_columns(new=pl.lit(float("inf"))), short]:
        bad.write_parquet(p)
        with pytest.raises(ValueError):
            ev.validate_extra(p)


def test_paired_constant_cell_delta_has_exact_interval():
    q = pl.DataFrame({"qid": [0, 1, 2, 3], "pool": ["np", "np", "pub", "pub"],
                      "cls": ["C1", "C1", "C2", "C3"], "nbin": ["x"] * 4,
                      "wh": [0.2, 0.2, 0.3, 0.3]})
    result = ev.paired(q, np.array([.3, .4, .5, .6]), np.array([.2, .3, .4, .5]))
    assert result["nboot"] == 2000
    assert result["delta"] == pytest.approx(.1)
    assert result["delta_ci90"] == pytest.approx([.1, .1])
    for cell in result["cells"].values():
        assert cell["delta_ci90"] == pytest.approx([.1, .1])


def test_paired_checks_shape_and_reciprocal_rank_range():
    q = pl.DataFrame({"qid": [0]})
    with pytest.raises(ValueError):
        ev.paired(q, np.array([1., 0.]), np.array([1.]))
    with pytest.raises(ValueError):
        ev.paired(q, np.array([1.1]), np.array([1.]))
