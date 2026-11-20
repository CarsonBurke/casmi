import numpy as np
import polars as pl
import pytest

from scripts.hardneg import curriculum as c


def test_exact_curricula_keep_all_three_arms_matched_after_a_physical_loss():
    rows = []
    for name in ("a", "b"):
        for i in range(12):
            rows.append((name, str(i), f"draw-{name}-{i}", i == 0, i < 10, float(i)))
    t = pl.DataFrame(
        rows, schema=["bag_id", "metric_key", "smiles", "is_true", "retained", "canon"], orient="row"
    )
    chosen = t.filter(pl.col("metric_key").is_in(["9", "10"]))
    all_rows, arms = c.replay(t, chosen)
    assert [len(arm) for arm in arms] == [18, 22, 22]
    assert c.stats(all_rows)["bags"] == 2
    assert set(arms[0]["metric_key"]) == {str(i) for i in range(9)}
    keep = c.complete_bags(all_rows, ~((all_rows["bag_id"] == "a") & (all_rows["metric_key"] == "9")))
    assert set(keep["bag_id"]) == {"b"}
    assert c.matched(keep).select(*c.ARMS).row(0) == (9, 11, 11)
    # Removing an unavailable row in only the mined arm would instead break the comparison.
    bad = keep.with_columns(mined=pl.col("mined") & (pl.col("metric_key") != "9"))
    with pytest.raises(ValueError, match="unequal per-bag"):
        c.matched(bad)
    assert np.array_equal(
        c.complete_bags(all_rows, np.ones(len(all_rows), bool))["smiles"], all_rows["smiles"]
    )


def test_matching_reader_receipt_still_has_to_match_the_original_acquisitions(tmp_path):
    import json

    from casmi.receipt import file_digest

    side = tmp_path / "native"
    read = side / "read"
    read.mkdir(parents=True)
    (side / "cands").mkdir()
    for name in c.judge.SIDE_INPUTS:
        (side / name).write_bytes(name.encode())
    (tmp_path / "membership.parquet").write_bytes(b"membership")
    files = {"membership.parquet": file_digest(tmp_path / "membership.parquet")}
    files.update({f"native/{name}": file_digest(side / name) for name in c.judge.SIDE_INPUTS})
    (tmp_path / "manifest.json").write_text(json.dumps({"files": files}))
    (side / "bags.parquet").write_bytes(b"replaced acquisitions, unchanged pair ids")
    for name in c.judge.SIDE_OUTPUTS:
        (read / name).write_bytes(b"values")
    binding = {
        "inputs": {name: c.judge._digest(side / name) for name in c.judge.SIDE_INPUTS},
        "outputs": {name: c.judge._digest(read / name) for name in c.judge.SIDE_OUTPUTS},
        "checkpoint_sha256": c.C2,
    }
    (read / "read.json").write_text(json.dumps(binding))
    with pytest.raises(ValueError, match="different frozen curriculum inputs: bags.parquet"):
        c.finalize(tmp_path)
