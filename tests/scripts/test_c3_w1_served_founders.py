import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch.c3_neighbor_w1 import ISSUED, _served_db


def test_guarded_served_db_uses_issued_rank_without_spec2fp(tmp_path):
    path = tmp_path / ISSUED
    path.mkdir(parents=True)
    letters = "AABBCDEFGHIJK"
    keys = [c * 14 for c in letters]
    count = len(keys)
    pl.DataFrame({"qid": [12]}).write_parquet(path / "queries.parquet")
    pl.DataFrame({
        "qid": [12] * count, "ik14": [str(i) for i in range(count)], "formula": ["CH4"] * count,
        "metric_key": keys, "issued_smiles": ["C"] * count, "w1_score": list(range(count)),
        "w1_raw_rank": list(range(1, count + 1)), "source": ["listed"] * 4 + ["generated"] + ["listed"] * 8,
        "in_pubchem": [True] * count, "in_coconut": [False] * count, "in_lotus": [False] * count,
    }).write_parquet(path / "rows.parquet")
    files = {p.name: receipt.file_digest(p) for p in path.glob("*.parquet")}
    receipt.write(path / "build.json", {"outputs": files})
    qids = pl.DataFrame({"qid": [12]})
    rows, proof = _served_db(tmp_path, qids, pl.Series([keys[0]]), files["queries.parquet"])
    assert rows["mkey"].to_list() == [c * 14 for c in "BDEFGHIJ"]
    assert rows["rank"].to_list() == list(range(1, 9))
    assert "spec2fp_receipt" not in proof
    with pytest.raises(ValueError, match="another issued query"):
        _served_db(tmp_path, qids, pl.Series([keys[0]]), files["rows.parquet"])
