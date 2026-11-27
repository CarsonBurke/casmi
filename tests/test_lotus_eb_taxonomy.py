import gzip
from pathlib import Path

import polars as pl

from casmi import receipt
from scripts.lotus_eb.taxonomy import COLLECTION_PRIOR, LOTUS_COLUMNS, RANKS, RAW_LOTUS, build


def test_taxonomy_preserves_observed_and_inferred_ranks(tmp_path: Path):
    exact, pooled = "A" * 14, "B" * 14
    raw_path = tmp_path / RAW_LOTUS
    raw_path.parent.mkdir(parents=True)
    raw = pl.DataFrame({
        "structure_inchikey": [exact + "-AAAAAAAAAA-A", exact + "-BBBBBBBBBB-B", "INVALID"],
        **{
            column: {"family": [" Rosaceae ", "ROSACEAE", "invalidaceae"],
                     "species": ["Rosa   canina", "na", "Broken name"]}.get(rank, [None] * 3)
            for rank, column in LOTUS_COLUMNS.items()
        },
    })
    raw_path.write_bytes(gzip.compress(raw.write_csv().encode()))
    pooled_path = tmp_path / COLLECTION_PRIOR
    pooled_path.parent.mkdir(parents=True)
    pl.DataFrame({
        "ik14": [exact, pooled],
        "family": [["Poaceae"], ["Asteraceae"]],
        "genus": [["Rosa"], ["Achillea"]],
        "species": [["Rosa canina"], ["Achillea millefolium"]],
        "coll": [[], ["Collection"]],
    }).write_parquet(pooled_path)

    out = tmp_path / "built"
    report = build(tmp_path, out)
    table = pl.read_parquet(out / "taxonomy.parquet")
    assert report["config"]["ranks"] == list(RANKS)
    assert report["census"]["raw_rows_valid_key"] == 2
    assert report["census"]["ranks"]["family"]["keys_pooled_fallback"] == 1
    assert report["outputs"]["taxonomy.parquet"] == receipt.file_digest(out / "taxonomy.parquet")
    assert table["ik14"].to_list() == [exact, pooled]
    assert table["family"].to_list() == [["rosaceae"], []]
    assert table["species"].to_list() == [["rosa canina"], []]
    assert table["genus"].to_list() == [[], []]
    assert table["pooled_family"].to_list() == [["poaceae"], ["asteraceae"]]
    assert table["coconut_collection"].to_list() == [False, True]
    assert table["lotus"].to_list() == [True, False]
