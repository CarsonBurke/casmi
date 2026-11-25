import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch import c3_neighbor_widen_inputs as widen


def _slates() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    w1_q = pl.DataFrame({"panel": ["w1"], "qid": [1], "pool": ["w1_c3"], "subset": ["pub"],
                        "formula": ["C2H6"], "spectra": [[5, 7]], "exclude_from_strict_w1": [False]})
    clean_q = pl.DataFrame({"panel": ["clean_z"], "qid": [1], "pool": ["z_np"], "formula": ["C4H8"],
                           "spectra": [[8]], "stratum": [0]})
    db = [("w1", 1, "db_spec2fp", rank, "A" * 12 + chr(65 + rank // 26) + chr(65 + rank % 26), "CC", "C2H6", 40. - rank)
          for rank in range(1, 33)]
    spectral = [("w1", 1, "spectral", 3, "B" * 14, "CO", "CH4O", .4)]
    clean = [("clean_z", 1, "spectral", 1, "C" * 14, "CCC", "C3H8", .5)]
    return (
        pl.concat([clean_q, w1_q], how="diagonal_relaxed"),
        pl.DataFrame([*clean, *db[:8], *spectral], schema=widen.SEEDS, orient="row"),
        w1_q,
        pl.DataFrame([*db, *spectral], schema=widen.SEEDS, orient="row"),
    )


def test_widen_freezes_all_queries_and_reproduces_exact_old_positions(tmp_path, monkeypatch):
    queries, seeds, w1_q, w1_seeds = _slates()
    c3 = tmp_path / widen.C3
    c3.mkdir(parents=True)
    authority, guard = c3 / "manifest.json", c3 / "guard_keys.parquet"
    authority.write_text("{}")
    guard.write_bytes(b"guarded")
    old, target = tmp_path / "baseline", tmp_path / "wide"
    old.mkdir()
    target.mkdir()
    queries.write_parquet(old / "queries.parquet")
    seeds.write_parquet(old / "seeds.parquet")
    signed = {"native": {"signed_spectra": "snapshot"}, "db": {"model": "same deployment"}}
    receipt.write(old / "slates.json", {"inputs": {"c3": receipt.file_digest(authority), "guard": receipt.file_digest(guard),
                                                    "clean_adapter": {"sha256": "archived"}},
                                      "outputs": {p.name: receipt.file_digest(p) for p in old.iterdir()},
                                      "config": {"format": "c3-neighbor-slates-v1", "cap": 8,
                                                 "w1": signed, "clean_z": {"guarded": True}}})
    monkeypatch.setattr(widen, "w1_inputs", lambda data, db_cap: (w1_q, w1_seeds, signed | {"db_cap": db_cap}))
    report = widen.stage(tmp_path, old, target)
    result = pl.read_parquet(target / "seeds.parquet")
    assert receipt.file_digest(target / "queries.parquet") == receipt.file_digest(old / "queries.parquet")
    assert result.filter(pl.col("rank") <= 8).equals(seeds.sort(widen.POSITION))
    assert result.filter(source="db_spec2fp")["rank"].to_list() == list(range(1, 33))
    assert result.filter(source="spectral")["rank"].to_list() == [1, 3]
    assert report["config"]["w1_db_rows"]["16"][0]["rows"] == 16
    assert report["config"]["clean_z"] == {"guarded": True}


def test_widen_rejects_shifted_spectral_slots_and_acquisitions():
    queries, seeds, w1_q, w1_seeds = _slates()
    bad = w1_seeds.with_columns(rank=pl.when(pl.col("source") == "spectral").then(1).otherwise(pl.col("rank")))
    with pytest.raises(ValueError, match="every signed W1 K8"):
        widen.merge_prefix(queries, seeds, w1_q, bad, 32)
    bad_q = w1_q.with_columns(spectra=pl.Series([[7, 5]]))
    with pytest.raises(ValueError, match="acquisitions"):
        widen.merge_prefix(queries, seeds, bad_q, w1_seeds, 32)
