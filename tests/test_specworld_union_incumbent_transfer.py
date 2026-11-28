import polars as pl
import pytest

from scripts.specworld.build_union_incumbent_transfer import _physical_bridge, extend_transfer
from tests.test_specworld_union_incumbent_plus import _inputs


def test_retains_old_stock_scores_and_uses_literal_witness_only_for_new_features():
    old, native, literal, _ = _inputs()
    stock = old.select("qid", "ik14", "metric_key").with_columns(physics_v5=pl.lit(12.), forward_v4_0=pl.lit(15.))
    native = native.filter(pl.col("metric_key") != "c3")
    result, coverage = extend_transfer(old, native, literal, stock)
    assert result.height == old.height + 1
    assert result.filter("from_incumbent")["physics_v5"].to_list() == [12.] * old.height
    assert result.filter(pl.col("ik14") == "old")["substructure_ll"].item() == 0.1
    assert result.filter(pl.col("ik14") == "twin")["substructure_ll"].item() is None
    assert result.filter(~pl.col("from_incumbent"))["physics_v5"].item() == 200.
    assert coverage["coverage"]["incumbent"]["finite_or_true"]["physics_v5"] == old.height


def test_np500_bridge_can_reconcile_local_bag_ids_but_never_scan_order():
    archive = pl.DataFrame({"qid": [1], "bag_id": [1], "spectra": [[10, 20]]})
    blind = archive.with_columns(bag_id=pl.lit(2))
    assert _physical_bridge(blind, archive, allow_bag_remap=True).select("incumbent_bag_id", "blind_bag_id").row(0) == (1, 2)
    with pytest.raises(ValueError, match="ordered physical acquisitions"):
        _physical_bridge(blind, archive, allow_bag_remap=False)
    with pytest.raises(ValueError, match="ordered physical acquisitions"):
        _physical_bridge(blind.with_columns(spectra=pl.col("spectra").list.reverse()), archive, allow_bag_remap=True)
