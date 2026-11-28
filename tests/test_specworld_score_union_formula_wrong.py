import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch.c3_formula_rank import _pack
from scripts.specworld.score_union_formula_wrong import _ordered, foreign_pairs, open_owner_shard, score_views


class ScoreColumn:
    def predict(self, matrix, num_threads):
        return matrix[:, 0]


def test_fixed_formula_lanes_keep_full_wrong_menu_rank_and_probability():
    def frame(qid, values):
        return pl.DataFrame({
            "qid": [qid] * 5, "pool": ["query"] * 5, "formula": list("ABCDE"),
            "abs_ppm": [0.0] * 5, "evidence": values,
        })

    model, features = ScoreColumn(), ("evidence",)
    right = pl.concat([frame(1, [5, 4, 3, 2, 1]), frame(2, [1, 2, 3, 4, 5])])
    wrong = frame(1, [1, 2, 3, 4, 5])
    archived = _ordered(right, model, features, 1.0, 1, "right")
    out = score_views({"right": right, "perm": wrong}, archived, model, features, 1.0, 1, 5)
    first = out.filter(qid=1)
    assert first["formula"].to_list() == list("ABC")
    assert first["right_rank"].to_list() == [1, 2, 3]
    assert first["wrong_rank"].to_list() == [5, 4, 3]
    assert first["wrong_posterior"].to_numpy() == pytest.approx(np.exp([1, 2, 3]) / np.exp(np.arange(1, 6)).sum())
    second = out.filter(qid=2)
    assert second["formula"].to_list() == list("EDC")
    assert second["wrong_rank"].null_count() == len(second)
    all_five = score_views({"right": right, "perm": wrong}, archived, model, features, 1.0, 1, 5, formula_limit=5)
    assert all_five.filter(qid=1)["wrong_rank"].to_list() == [5, 4, 3, 2, 1]
    assert all_five.filter(pl.col("right_rank") <= 3).equals(out)
    with pytest.raises(ValueError, match="changed the candidate formula menu"):
        score_views({"right": right, "perm": wrong.head(4)}, archived, model, features, 1.0, 1, 5)
    with pytest.raises(ValueError, match="full-menu probabilities changed"):
        score_views({"right": right, "perm": wrong}, archived.with_columns(posterior=pl.lit(1.0)),
                    model, features, 1.0, 1, 5)


def test_foreign_clipping_uses_actual_donor_precursor_and_drops_empty_peer(tmp_path):
    metadata = tmp_path / "meta.parquet"
    pl.DataFrame({"precursor_mz": [100.0, 100.0, 80.0, None, 100.0, 90.0]}).write_parquet(metadata)
    np.save(tmp_path / "peak_off.npy", np.arange(0, 13, 2))
    np.save(tmp_path / "mz.npy", [50., 88., 50., 60., 60., 90., 50., 60., 120., 130., 120., 130.])
    np.save(tmp_path / "intensity.npy", np.ones(12))
    slots = pl.DataFrame({
        "qid": [1, 2, 3], "condition_scan": [0, 1, 4], "peak_scan": [2, 3, 5],
    })
    scans = pl.DataFrame({
        "qid": [1, 2, 3], "spectrum_row": [0, 1, 4], "pool": ["query"] * 3, "lib": [None] * 3,
        "adduct": ["[M+H]+"] * 3, "precursor_mz": [100.0] * 3,
    })

    pairs = foreign_pairs(slots, scans, metadata)
    assert pairs.select("spectrum_row", "foreign_row", "foreign_precursor").rows() == [(0, 2, 80.), (4, 5, 90.)]
    arrays, _, coverage = _pack(scans, np.array([1, 2, 3]), tmp_path, pairs.drop("qid"))
    _, arms, *_, mz, _, n = arrays
    assert arms.tolist() == [0, 1, 2, 0, 0]
    assert [row[:size].tolist() for row, size in zip(mz[:3], n[:3], strict=True)] == [[50., 88.], [50.], [60.]]
    assert coverage["paired_used"].to_list() == [True, False, False]

    missing = slots.with_columns(peak_scan=pl.lit(100))
    with pytest.raises(ValueError, match="do not resolve"):
        foreign_pairs(missing, scans, metadata)


@pytest.mark.parametrize("layout", ["flat", "single_part", "split"])
def test_native_owner_shard_binds_exact_contiguous_roster(tmp_path, layout):
    root = tmp_path / "native"
    folder = root / "part-000001" if layout == "split" else root
    folder.mkdir(parents=True)
    owners = folder / "query_owners.parquet"
    request = folder / "forward-v4.0.json"
    manifest = root / "manifest.json"
    physical = {"fold": 0, "swaps": {"signed": True}}
    coverage = pl.DataFrame({"qid": [10, 15, 21, 30], "swap_qid": [23, None, 10, 45]})

    def write(qids):
        pl.DataFrame({"qid": qids}, schema={"qid": pl.UInt32}).write_parquet(owners)
        receipt.write(request, {
            "format": "casmi-union-native-paired-request-v1", "producer": "forward-v4.0", "fold": 0,
            "query_owners": {"path": str(owners), **receipt.file_digest(owners)},
        })
        stamp = {
            "format": "casmi-union-native-prefix-v1", "fold": 0, "spectra": physical,
        }
        binding = receipt.file_digest(request)
        if layout == "flat":
            stamp.update(owners=len(qids), requests={"forward-v4.0": binding})
        else:
            stamp["parts"] = [{"owners": len(qids), "requests": {
                "forward-v4.0": {"path": str(request.relative_to(root)), **binding},
            }}]
        receipt.write(manifest, stamp)

    write([15, 21])
    selected, proof = open_owner_shard(owners, physical, coverage)
    assert selected.rows() == [(15, None), (21, 10)]
    assert (proof["start"], proof["stop"]) == (1, 3)
    assert proof["sha256"] == receipt.file_digest(owners)["sha256"]
    with pytest.raises(ValueError, match="same fold and physical view"):
        open_owner_shard(owners, {**physical, "fold": 1}, coverage)
    pl.DataFrame({"qid": [21, 30]}).write_parquet(owners)
    with pytest.raises(ValueError, match="differs from its receipt"):
        open_owner_shard(owners, physical, coverage)
    write([15, 30])
    with pytest.raises(ValueError, match="not a contiguous slice"):
        open_owner_shard(owners, physical, coverage)
