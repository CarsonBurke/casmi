import polars as pl
import pytest

from casmi import receipt
from scripts.specworld.w1_c3_seed_roles import COLUMNS, _bind, _order


def test_engine_rank_respects_width_ties_and_acquisition_bit():
    rows = pl.DataFrame({
        "qid": [11] * 18 + [12],
        "key": [f"key-{i:02d}" for i in reversed(range(18))] + ["bypassed"],
        "smiles": ["C"] * 19,
        "p": [0.25] * 19,
        "admitted": [True] * 18 + [False],
    })
    ordered = _order(rows, "engine", "p")
    assert tuple(ordered.columns) == COLUMNS
    assert ordered["rank"].dtype == pl.Int64
    assert ordered.filter(qid=11)["key"].to_list() == [f"key-{i:02d}" for i in range(16)]
    assert ordered["rank"].to_list() == list(range(1, 17)) + [1]
    assert ordered.filter(qid=12)["admitted"].item() is False
    archive = _order(rows.with_row_index("archive_row"), "v5", "p", tie_break="archive_row")
    assert archive.filter(qid=11)["key"].head(2).to_list() == ["key-17", "key-16"]
    with pytest.raises(ValueError, match="repeats a query/key pair"):
        _order(pl.concat([rows, rows.head(1)]), "engine", "p")


def test_engine_binding_rejects_changed_historical_input(tmp_path):
    path = tmp_path / "archive"
    path.write_bytes(b"frozen")
    sha = receipt.file_digest(path)["sha256"]
    roles = {}
    assert _bind(roles, "archive", path, sha) == path
    assert roles == {"archive": path}
    path.write_bytes(b"edited")
    with pytest.raises(ValueError, match="historical W1 artifact changed"):
        _bind(roles, "archive", path, sha)
