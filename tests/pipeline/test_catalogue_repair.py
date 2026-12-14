from __future__ import annotations

import gzip
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDConfig

from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import OUT, catalogue, lists


def _build_synthetic_store_and_db(root: Path) -> tuple[Path, Path, Path, Path]:
    store = root / "store"
    store.mkdir(parents=True, exist_ok=True)

    smis = [
        "CCO",
        "CC=O",
        "CCC=O",
        "CC(=O)C",
        "c1ccccc1O",
        "O=C1C=CC=CC1",
        "CCCCO",
    ]
    ik14s = [Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in smis]
    n = len(smis)

    db = pl.DataFrame(
        {
            "ik14": ik14s,
            "smiles": smis,
            "pc_n_cids": [1, 4, 2, 10, 3, 5, 1],
            "pc_literature": [0.0, 20.0, 5.0, 100.0, 0.0, 50.0, 1.0],
            "pc_patents": [0.0, 10.0, 3.0, 30.0, 2.0, 8.0, 0.0],
            "pc_synonyms": [1, 40, 12, 80, 5, 25, 2],
            "coconut_organisms": [0, 3, 2, 9, 0, 4, 0],
            "coconut_collections": [0, 2, 1, 5, 0, 3, 0],
            "lotus_organisms": [0, 6, 4, 15, 0, 7, 0],
        }
    )
    db_path = root / "structures.parquet"
    db.write_parquet(db_path)

    ident = np.array([0, 0, 2, 2, 4, 4, 6], dtype=np.uint32)
    flags = np.array([1, 2, 1, 4, 1, 2, 1], dtype=np.uint8)
    npl = np.array([np.nan, -1.25, 0.5, 1.75, np.nan, np.nan, np.nan], dtype=np.float32)
    atoms = np.array([3, 3, 4, 4, 7, 7, 5], dtype=np.uint8)
    db_row = np.arange(n, dtype=np.int32)

    np.save(store / "db_row.npy", db_row)
    np.save(store / "ident.npy", ident)
    np.save(store / "flags.npy", flags)
    np.save(store / "np_likeness.npy", npl)
    np.save(store / "atoms.npy", atoms)
    np.save(store / "ik14.npy", np.array(ik14s, dtype="S14"))
    np.save(store / "key_rows.npy", np.array([4], dtype=np.int32))
    np.save(store / "key.npy", np.array(["SYNTHMETRICKEY"], dtype="S14"))
    np.save(store / "fp.npy", np.zeros((n, 32), dtype=np.uint64))
    np.save(store / "group_off.npy", np.array([0, 2, 4, 6, 7], dtype=np.int64))
    np.save(store / "group_mass.npy", np.array([46.0, 58.0, 94.0, 74.0], dtype=np.float64))
    np.save(store / "group_formula.npy", np.ones((4, 16), dtype=np.int16))
    (store / "meta.json").write_text(json.dumps({"build": "syn-cat-repair-1", "rows": n}), encoding="utf-8")

    curated_prior = pl.DataFrame(
        {
            "metric_key": ["DUMMYKEY000001", "SYNTHMETRICKEY", ik14s[6], None],
            "ik14": [ik14s[1], "DIFFTAUTOMERIK", "UNKEYEDTAUTOM1", None],
            "in_chebi": [True, False, True, True],
            "in_hmdb": [False, True, False, False],
            "in_lipidmaps": [True, False, False, False],
            "in_npatlas": [False, True, False, False],
        }
    )
    cp_path = root / "curated_prior.parquet"
    curated_prior.write_parquet(cp_path)

    ext_smis = [
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(=O)Nc1ccc(O)cc1",
        None,
        "CCCC",
    ]
    ext_rows = pl.DataFrame(
        {
            "metric_key": [
                metric_key(ext_smis[0]) or "K0",
                metric_key(ext_smis[1]) or "K1",
                metric_key(ext_smis[2]) or "K2",
                metric_key(ext_smis[3]) or "K3",
                "INVALIDKEY0001",
                "EXCLUDEDKEY001",
            ],
            "ik14": ["IK0", "IK1", "IK2", "IK3", "IK4", "IK5"],
            "smiles": pl.Series(ext_smis, dtype=pl.String),
            "formula": ["C8H10N4O2", "C15H10O7", "C9H8O4", "C8H9NO2", "C5H5", "C4H10"],
            "charge": pl.Series([0, 0, 0, 0, 0, 0], dtype=pl.Int32),
            "charge_adj_mass": [194.08, 302.04, 180.04, 151.06, 65.04, 58.08],
            "primary_source": ["hmdb", "massbank_2026", "massspecgym_15", "coconut_2026", "chebi", "unknown_src"],
            "in_coconut": [False, True, False, True, False, False],
            "in_lotus": [False, False, False, False, False, False],
            "in_chebi": [False, False, False, False, True, False],
            "in_hmdb": [True, False, False, False, False, False],
            "in_lipidmaps": [False, False, False, False, False, False],
            "in_npatlas": [False, False, False, False, False, False],
        }
    )
    cur_path = root / "curated_missing.parquet"
    ext_rows.write_parquet(cur_path)
    return store, db_path, cur_path, cp_path


def test_catalogue_sources_and_versioned_dir_safety():
    assert "massbank_2026" in catalogue.CATALOGUE_SOURCES
    assert "massspecgym_15" in catalogue.CATALOGUE_SOURCES
    assert catalogue.SCHEMA == "catalogue-v2"
    assert catalogue.DIR == OUT / "catalogue"
    assert catalogue.VERSIONED_DIR != catalogue.DIR


def test_compute_np_likeness_parity_with_rdkit_and_store_scale():
    np_dir = os.path.join(RDConfig.RDContribDir, "NP_Score")
    if np_dir not in sys.path:
        sys.path.append(np_dir)
    import npscorer

    with gzip.open(os.path.join(np_dir, "publicnp.model.gz"), "rb") as fh:
        fscore = pickle.load(fh)

    smis = [
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(=O)Oc1ccccc1C(=O)O",
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
        "",
        None,
        "invalid_smiles",
    ]
    got = catalogue.compute_np_likeness(smis, workers=1)
    assert got.dtype == np.float32
    assert np.isnan(got[4]) and np.isnan(got[5]) and np.isnan(got[6])
    for i in range(4):
        expected = npscorer.scoreMol(Chem.MolFromSmiles(smis[i]), fscore)
        assert abs(float(got[i]) - expected) < 1e-6

    db_path = catalogue.DB
    if not db_path.is_file():
        db_path = Path(__file__).resolve().parents[4] / "data/db/structures.parquet"
    if db_path.is_file():
        sample = pl.scan_parquet(db_path).filter(pl.col("np_likeness").is_not_null()).head(100).collect()
        pred = catalogue.compute_np_likeness(sample["smiles"].to_list(), workers=1)
        ref = sample["np_likeness"].to_numpy()
        valid = np.isfinite(pred)
        assert float(np.corrcoef(pred[valid], ref[valid])[0, 1]) > 0.98
        assert float(np.median(np.abs(pred[valid] - ref[valid]))) < 0.02


def test_build_tautomer_ident_aggregation_and_extension_np_likeness_store_parity(tmp_path: Path):
    store, db_path, cur_path, cp_path = _build_synthetic_store_and_db(tmp_path)
    out_dir = tmp_path / "cat_v2"
    manifest = catalogue.rebuild_catalogue(
        workers=1,
        out_dir=out_dir,
        store_dir=store,
        db_path=db_path,
        curated_path=cur_path,
        curated_prior_path=cp_path,
    )
    assert manifest["schema"] == catalogue.SCHEMA
    assert manifest["store_rows"] == 7
    assert manifest["extension_rows"] == 5
    assert manifest["extension_unreadable"] == 1
    assert not list(out_dir.glob(".*.tmp"))

    cat = catalogue.Catalogue(store=store, directory=out_dir)
    col = {name: i for i, name in enumerate(catalogue.PRIOR)}
    p = np.asarray(cat.prior, dtype=np.float32)

    assert set(cat.ext["primary_source"].to_list()) == {
        "hmdb",
        "massbank_2026",
        "massspecgym_15",
        "coconut_2026",
        "chebi",
    }

    for rep, dup in ((0, 1), (2, 3), (4, 5)):
        assert np.allclose(p[rep, : col["atoms"]], p[dup, : col["atoms"]])

    assert np.isclose(p[0, col["log1p_pc_n_cids"]], np.float16(np.log1p(5.0)))
    assert np.isclose(p[0, col["log1p_pc_literature"]], np.float16(np.log1p(20.0)))
    assert np.isclose(p[0, col["log1p_pc_patents"]], np.float16(np.log1p(10.0)))
    assert np.isclose(p[0, col["log1p_pc_synonyms"]], np.float16(np.log1p(40.0)))
    assert np.isclose(p[0, col["log1p_coconut_organisms"]], np.float16(np.log1p(3.0)))
    assert np.isclose(p[0, col["log1p_coconut_collections"]], np.float16(np.log1p(2.0)))
    assert np.isclose(p[0, col["log1p_lotus_organisms"]], np.float16(np.log1p(6.0)))
    assert p[0, col["in_pubchem"]] == 1.0
    assert p[0, col["in_coconut"]] == 1.0
    assert p[0, col["in_chebi"]] == 1.0
    assert p[0, col["in_lipidmaps"]] == 1.0
    assert p[0, col["has_np_likeness"]] == 1.0
    assert np.isclose(p[0, col["np_likeness"]], np.float16(-1.25))

    assert np.isclose(p[2, col["log1p_pc_n_cids"]], np.float16(np.log1p(12.0)))
    assert np.isclose(p[2, col["log1p_pc_literature"]], np.float16(np.log1p(105.0)))
    assert np.isclose(p[2, col["log1p_pc_patents"]], np.float16(np.log1p(33.0)))
    assert np.isclose(p[2, col["log1p_pc_synonyms"]], np.float16(np.log1p(80.0)))
    assert np.isclose(p[2, col["log1p_coconut_organisms"]], np.float16(np.log1p(9.0)))
    assert np.isclose(p[2, col["log1p_coconut_collections"]], np.float16(np.log1p(5.0)))
    assert np.isclose(p[2, col["log1p_lotus_organisms"]], np.float16(np.log1p(15.0)))
    assert np.isclose(p[2, col["np_likeness"]], np.float16(1.75))

    assert p[4, col["in_hmdb"]] == 1.0
    assert p[4, col["in_npatlas"]] == 1.0
    assert p[5, col["in_hmdb"]] == 1.0
    assert p[5, col["in_npatlas"]] == 1.0
    assert p[4, col["has_np_likeness"]] == 0.0
    assert p[4, col["np_likeness"]] == 0.0

    assert p[6, col["in_chebi"]] == 1.0

    ext_npl = catalogue.compute_np_likeness(cat.ext["smiles"].to_list(), workers=1)
    for i, ok in enumerate(cat.ext_ok.tolist()):
        row = cat.n + i
        in_coc = p[row, col["in_coconut"]] > 0.5
        if ok and in_coc:
            assert p[row, col["has_np_likeness"]] == 1.0
            assert np.isclose(p[row, col["np_likeness"]], np.float16(ext_npl[i]), atol=1e-2)
            assert abs(float(p[row, col["np_likeness"]])) > 0.05
        else:
            assert p[row, col["has_np_likeness"]] == 0.0
            assert p[row, col["np_likeness"]] == 0.0

    assert not ((p[cat.n :, col["has_np_likeness"]] > 0.5) & (p[cat.n :, col["in_coconut"]] < 0.5)).any()

    np.save(out_dir / "ext_skel.npy", np.zeros(1, dtype=np.uint64))
    skel = lists.ext_skeletons(cat)
    assert len(skel) == cat.x
    assert (out_dir / "ext_skel.npy").is_file()


def test_build_missing_curated_fallback_and_legacy_manifest_compat(tmp_path: Path):
    store, db_path, _, _ = _build_synthetic_store_and_db(tmp_path)
    out_dir = tmp_path / "cat_empty"
    manifest = catalogue.rebuild_catalogue(
        workers=1,
        out_dir=out_dir,
        store_dir=store,
        db_path=db_path,
        curated_path=tmp_path / "missing_curated.parquet",
        curated_prior_path=tmp_path / "missing_prior.parquet",
    )
    assert manifest["extension_rows"] == 0
    assert manifest["extension_unreadable"] == 0

    cat = catalogue.Catalogue(store=store, directory=out_dir)
    assert cat.x == 0
    assert cat.ext.height == 0

    legacy_manifest = {k: v for k, v in manifest.items() if k != "schema"}
    (out_dir / "manifest.json").write_text(json.dumps(legacy_manifest), encoding="utf-8")
    legacy_cat = catalogue.Catalogue(store=store, directory=out_dir)
    assert legacy_cat.n == 7 and legacy_cat.x == 0
