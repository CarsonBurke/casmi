import polars as pl
import pytest

from scripts.specworld.assemble_union_held_features import _legacy_delta
from scripts.specworld.union_native_stock import NP500_ARCHIVE, np500_raw_bags


def test_legacy_append_uses_distinct_keys_and_respects_catalogue_mask():
    legacy = pl.DataFrame({
        "qid": [1, 1, 1], "bag_id": [2, 2, 2], "metric_key": ["A", "B", "C"],
        "source_rank": [1, 2, 129], "isomer_row": [6, 7, 8], "substructure_ll": [1., 2., 3.],
    })
    picker = legacy.head(1).with_columns(isomer_row=pl.lit(9))
    owners = legacy.select("qid", "bag_id").unique()
    mask = legacy.select("qid", "bag_id", "metric_key").head(0)
    assert _legacy_delta(picker, legacy, mask, owners)["metric_key"].to_list() == ["B"]
    with pytest.raises(ValueError, match="legal"):
        _legacy_delta(picker, legacy, legacy.select(mask.columns).slice(1, 1), owners)


def test_raw_fixed_bags_keep_donor_width_and_verify_right_archive(tmp_path, monkeypatch):
    from casmi import receipt
    from scripts.specworld import union_native_stock

    signed = tmp_path / NP500_ARCHIVE / "table/queries.parquet"
    signed.parent.mkdir(parents=True)
    right = pl.DataFrame({"qid": [10, 11], "spectra": [[1, 2], [3]]})
    right.write_parquet(signed)
    donors = pl.DataFrame({"qid": [10, 11], "spectra": [[3], [1, 2]]})
    binding = {"inputs": {"right": receipt.file_digest(signed)}}
    monkeypatch.setattr(union_native_stock, "open_np500_archive", lambda path: (donors, binding))
    replay, stamp = np500_raw_bags(tmp_path, right.reverse())
    assert replay.equals(donors)
    assert stamp == binding
    with pytest.raises(ValueError, match="official signed right"):
        np500_raw_bags(tmp_path, donors)


def test_shuffled_bags_move_whole_outputs_and_keep_empty_donor():
    from scripts.specworld.read_union_ranker import shuffled_bag_control

    queries = pl.DataFrame({"qid": [10, 11, 12], "truth_key": ["A", "B", "C"]})
    scores = pl.DataFrame({"qid": [10, 10, 11], "metric_key": ["A", "X", "B"], "score": [5., 1., 1.]})
    swapped, report = shuffled_bag_control(queries, scores)
    a = swapped.filter(pl.col("metric_key") == "A")["qid"].item()
    b = swapped.filter(pl.col("metric_key") == "B")["qid"].item()
    assert a != 10 and a != b and b != 11
    assert swapped.filter(pl.col("qid") == a)["metric_key"].sort().to_list() == ["A", "X"]
    assert report["queries"] == 3 and report["mrr25"] == 0.
