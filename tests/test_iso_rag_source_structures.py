from zipfile import ZipFile

import polars as pl

from casmi.data import corpus
from scripts.iso_rag.source_structures import COCONUT_COLUMNS, curated_batches, lipidmaps_current, raw_batches


def test_catalogue_archive_preserves_accessions_and_scope(tmp_path):
    path = tmp_path / "release.zip"
    payload = ",".join(COCONUT_COLUMNS) + "\n"
    payload += "has-drawing,CCCCCCCC,TVMXDCGIABBOFY-UHFFFAOYSA-N,C8H18,114.14\n"
    payload += "no-drawing,,BUZMEBPBBYXDBZ-UHFFFAOYSA-N,C8H18,114.14\n"
    payload += "salt,CCCCCCCC.[Na+],TVMXDCGIABBOFY-UHFFFAOYSA-N,C8H18Na,137.14\n"
    with ZipFile(path, "w") as archive:
        archive.writestr("Release/catalog.csv", payload)
    got = pl.concat(raw_batches("coconut-2026-11", path))
    assert got["admissible"].to_list() == [True, False, False]
    assert got["ik14"].to_list() == ["TVMXDCGIABBOFY", "BUZMEBPBBYXDBZ", "TVMXDCGIABBOFY"]
    assert got["metric_key"].null_count() == 3
    assert got["record_id"].to_list() == ["has-drawing", "no-drawing", "salt"]


def test_curated_keeps_metric_key_distinct_from_standard_key(tmp_path):
    path = tmp_path / "npatlas.parquet"
    pl.DataFrame({
        "source_id": ["NPA000002"], "smiles": ["CC1(C)CCCO1"], "ik14": ["MMWCHIIGAIJQMV"],
        "metric_key": ["ZPPQIEBDQSOOGN"], "formula": ["C24H32O6"], "mono": [416.22],
        "admissible": [True],
    }).write_parquet(path)
    got = pl.concat(curated_batches("npatlas", path))
    assert got.select("source", "record_id", "metric_key").row(0) == ("npatlas", "NPA000002", "ZPPQIEBDQSOOGN")


def test_lipidmaps_reuses_exact_drawings_and_rekeys_revised_accessions(tmp_path, monkeypatch):
    path = tmp_path / "lipids.tsv"
    path.write_text(
        "lm_id\tinchi_key\tsmiles\n"
        "old\tTVMXDCGIABBOFY-UHFFFAOYSA-N\tCCCCCCCC\n"
        "updated\tTVMXDCGIABBOFY-UHFFFAOYSA-N\tCCCCCCCO\n"
    )
    archived = tmp_path / "old.parquet"
    pl.DataFrame({
        "smiles": ["CCCCCCCC"], "metric_key": ["TVMXDCGIABBOFY"], "formula": ["C8H18"], "mono": [114.14],
    }).write_parquet(archived)

    def derive(drawings, _workers):
        assert drawings["normalized_smiles"].to_list() == ["CCCCCCCO"]
        return drawings.with_columns(key=pl.lit("CFIBWDZUSXRGEO"), formula=pl.lit("C7H16O"), mass=pl.lit(116.12))

    monkeypatch.setattr(corpus, "build_structures", derive)
    projected = lipidmaps_current(path, archived).sort("record_id")
    assert projected["metric_key"].to_list() == ["TVMXDCGIABBOFY", "CFIBWDZUSXRGEO"]
    assert projected["admissible"].to_list() == [True, True]
