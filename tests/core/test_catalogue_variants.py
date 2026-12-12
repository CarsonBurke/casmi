import csv
import gzip

import polars as pl
import pytest

from casmi.core.cache import CACHE
from casmi.core.chem import metric_key
from casmi.core.data.catalogue_variants import DrawingVariants, cache_directory, publish
from casmi.core.data.structure_db import main

CROSSED = "NNPPMTNAJDCUHE"
UNINDEXED = "IIDLHOAMUUXMFA"
CROWN = "C1CCCCC1O"
EQUIVALENT = "OC1CCCCC1"
ALTERNATE = "CC(=O)OC(C)C"
SECOND = "CC(C)C(=O)OCC"


def _csv(path, header, rows, *, delimiter=","):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerow(header)
        writer.writerows(rows)


def test_database_variants_bind_each_drawings_key_formula_and_source(tmp_path, monkeypatch):
    db = tmp_path / "db/structures.parquet"
    db.parent.mkdir()
    pl.DataFrame({"ik14": [CROSSED], "smiles": [CROWN]}).write_parquet(db)
    old = db.read_bytes()
    coconut = tmp_path / "raw/coconut/coconut_csv-10-2026.csv"
    chebi = tmp_path / "raw/chebi/structures.tsv.gz"
    compounds = tmp_path / "raw/chebi/compounds.tsv.gz"
    _csv(coconut, ["standard_inchi_key", "identifier", "canonical_smiles"], [
        (CROSSED, "CNP001", CROWN), (CROSSED, "CNP002", EQUIVALENT),
        (CROSSED, "CNP003", ALTERNATE), (CROSSED, "CNP004", ALTERNATE),
        (UNINDEXED, "CNP005", "CC(C)O.CCCCCCO"),
    ])
    _csv(chebi, ["id", "compound_id", "molfile", "standard_inchi_key", "smiles", "default_structure"], [
        ("100", "1", "old\nMDL", CROSSED, CROWN, "1"),
        ("101", "1", "alternative\nMDL", CROSSED, ALTERNATE, "0"),
        ("102", "1", "second\nMDL", CROSSED, SECOND, "0"),
        ("200", "2", "unique\nMDL", UNINDEXED, CROWN, "1"),
    ], delimiter="\t")
    _csv(compounds, ["id", "chebi_accession"], [("1", "CHEBI:1"), ("2", "CHEBI:2")], delimiter="\t")

    out = db.with_name("drawing_variants.parquet")
    monkeypatch.setattr("sys.argv", ["structure_db", "--data", str(tmp_path), "--variants-only", "--threads", "1"])
    main()
    assert db.read_bytes() == old
    assert cache_directory(tmp_path) == CACHE
    assert not (tmp_path / "cache").exists()
    reader = DrawingVariants(out, db)
    assert reader.binding["config"]["scope"] == "complete"
    staged = pl.read_parquet(out)
    assert staged.height == 4
    assert EQUIVALENT in staged["smiles"]
    assert "metric_key" not in staged
    window = reader.window(120.0, ppm=400_000)
    variants = {(r["source_ik14"], r["smiles"]): r for r in window.iter_rows(named=True)}
    assert set(variants) == {(CROSSED, ALTERNATE), (CROSSED, SECOND), (UNINDEXED, CROWN)}
    alternate = variants[CROSSED, ALTERNATE]
    assert alternate["formula"] == "C5H10O2"
    assert alternate["metric_key"] == metric_key(ALTERNATE)
    assert alternate["primary_metric_key"] == metric_key(CROWN)
    assert alternate["provenance"] == [
        {"source": "chebi", "accession": "CHEBI:1", "structure_id": "101"},
        {"source": "coconut", "accession": "CNP003", "structure_id": "CNP003"},
        {"source": "coconut", "accession": "CNP004", "structure_id": "CNP004"},
    ]
    assert reader.window(alternate["mono"], ppm=0).get_column("smiles").to_list() == [ALTERNATE]
    assert reader.window(700.0, ppm=10).is_empty()
    with pytest.raises(ValueError, match="nonnegative ppm"):
        reader.window(120.0, ppm=-1)

    invalid = staged.with_columns(primary_smiles=pl.when(pl.col("smiles") == ALTERNATE)
                                  .then(pl.lit(SECOND)).otherwise(pl.col("primary_smiles")))
    publish(tmp_path / "bad-mapping.parquet", invalid, reader.binding)
    with pytest.raises(ValueError, match="invalid mass or identity"):
        DrawingVariants(tmp_path / "bad-mapping.parquet", db)

    pl.DataFrame({"ik14": [CROSSED], "smiles": [SECOND]}).write_parquet(db)
    with pytest.raises(ValueError, match="another catalogue"):
        DrawingVariants(out, db)

    monkeypatch.delenv("CASMI_CACHE_ROOT")
    assert cache_directory(tmp_path) == tmp_path / "cache" / CACHE.name


def test_primary_build_publishes_legacy_rows_and_exact_variant_lookup(tmp_path, monkeypatch):
    pubchem = tmp_path / "raw/pubchem"
    pubchem.mkdir(parents=True)
    tables = {
        "CID-Mass.gz": "1\tC6H12O\t100.0888\t100.0888\n",
        "CID-SMILES.gz": f"1\t{CROWN}\n",
        "CID-InChI-Key.gz": f"1\tInChI=1S/C6H12O\t{CROSSED}-UHFFFAOYSA-N\n",
        "cid_literature.tsv.gz": "pclid\tcid\n1\t1\n",
        "CID-Patent.gz": "1\tpatent\n",
        "CID-Synonym-filtered.gz": "1\tsynonym\n",
    }
    for name, content in tables.items():
        with gzip.open(pubchem / name, "wt") as stream:
            stream.write(content)
    _csv(tmp_path / "raw/coconut/coconut_csv-10-2026.csv", [
        "standard_inchi_key", "identifier", "canonical_smiles", "molecular_formula",
        "exact_molecular_weight", "np_likeness", "organisms", "collections",
        "np_classifier_pathway", "np_classifier_superclass", "np_classifier_class",
    ], [(CROSSED, "CNP001", ALTERNATE, "C5H10O2", 102.068, 1, "", "", "", "", "")])
    _csv(tmp_path / "raw/chebi/structures.tsv.gz",
         ["id", "compound_id", "standard_inchi_key", "smiles"], [], delimiter="\t")
    _csv(tmp_path / "raw/chebi/compounds.tsv.gz", ["id", "chebi_accession"], [], delimiter="\t")
    _csv(tmp_path / "raw/lotus/260413_frozen_metadata.csv.gz", [
        "structure_inchikey", "structure_smiles_2D", "structure_molecular_formula",
        "structure_exact_mass", "organism_name",
    ], [(CROSSED, CROWN, "C6H12O", 100.0888, "organism")])

    monkeypatch.setattr("sys.argv", ["structure_db", "--data", str(tmp_path), "--threads", "1"])
    main()
    primary = tmp_path / "db/structures.parquet"
    rows = pl.read_parquet(primary)
    assert rows.select("ik14", "smiles").rows() == [(CROSSED, CROWN)]
    index = DrawingVariants(primary.with_name("drawing_variants.parquet"), primary)
    assert index.window(102.068, ppm=10).select("metric_key", "primary_metric_key").rows() == [
        (metric_key(ALTERNATE), metric_key(CROWN)),
    ]
