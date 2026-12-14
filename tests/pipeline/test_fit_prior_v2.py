from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from casmi.pipeline.crossfit import ROOT, catalogue


def _load_mod():
    spec = importlib.util.spec_from_file_location("fit_prior_v2", ROOT / "scripts/crossfit/fit_prior_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_env(tmp_path: Path):
    store_dir = tmp_path / "store"
    cat_dir = tmp_path / "catalogue_v2"
    store_dir.mkdir()
    cat_dir.mkdir()

    n_store = 240
    n_ext = 20
    dim = len(catalogue.PRIOR)
    col = {name: i for i, name in enumerate(catalogue.PRIOR)}
    rng = np.random.default_rng(1234)

    group_mass = np.linspace(300.0, 300.002, 12, dtype=np.float64)
    group_off = np.linspace(0, n_store, 13, dtype=np.int64)
    group_formula = np.zeros((12, 16), dtype=np.int16)
    ident = np.arange(n_store, dtype=np.uint32)
    ident[5] = 4
    fp = np.ones((n_store, 32), dtype=np.uint64)

    np.save(store_dir / "group_mass.npy", group_mass)
    np.save(store_dir / "group_off.npy", group_off)
    np.save(store_dir / "group_formula.npy", group_formula)
    np.save(store_dir / "ident.npy", ident)
    np.save(store_dir / "fp.npy", fp)
    (store_dir / "meta.json").write_text(json.dumps({"build": "test-build-1", "rows": n_store}))

    prior = np.zeros((n_store + n_ext, dim), dtype=np.float16)
    prior[:n_store, col["in_pubchem"]] = 1.0
    prior[:n_store, col["log1p_pc_n_cids"]] = rng.uniform(0.6, 1.5, n_store).astype(np.float16)
    prior[:n_store, col["log1p_pc_literature"]] = rng.uniform(0.0, 2.0, n_store).astype(np.float16)
    prior[:n_store, col["log1p_pc_patents"]] = rng.uniform(0.0, 2.5, n_store).astype(np.float16)
    prior[:n_store, col["log1p_pc_synonyms"]] = rng.uniform(0.0, 3.0, n_store).astype(np.float16)
    prior[:n_store, col["atoms"]] = rng.uniform(0.6, 1.0, n_store).astype(np.float16)

    np_store_rows = np.arange(0, n_store, 10)
    prior[np_store_rows, col["in_coconut"]] = 1.0
    prior[np_store_rows, col["has_np_likeness"]] = 1.0
    prior[np_store_rows, col["np_likeness"]] = 1.5
    prior[np_store_rows, col["in_chebi"]] = 1.0
    prior[np_store_rows, col["in_lotus"]] = 1.0
    prior[np_store_rows, col["log1p_coconut_organisms"]] = 1.2
    prior[np_store_rows, col["log1p_coconut_collections"]] = 1.4
    prior[np_store_rows, col["log1p_lotus_organisms"]] = 0.9

    prior[n_store:, col["in_pubchem"]] = 0.0
    prior[n_store:, col["in_coconut"]] = 1.0
    prior[n_store:, col["has_np_likeness"]] = 1.0
    prior[n_store:, col["np_likeness"]] = 1.2
    prior[n_store:, col["in_chebi"]] = 1.0
    prior[n_store:, col["in_hmdb"]] = 1.0
    prior[n_store:, col["atoms"]] = 0.85

    ext_keys = [f"EXTKEY{i:08d}" for i in range(n_ext)]
    ext_mass = np.linspace(300.0, 300.002, n_ext, dtype=np.float64)
    ext_ok = np.ones(n_ext, dtype=bool)
    ext_ok[-1] = False

    np.save(cat_dir / "prior.npy", prior)
    np.save(cat_dir / "ext_fp.npy", np.ones((n_ext, 32), dtype=np.uint64))
    np.save(cat_dir / "ext_formula.npy", np.zeros((n_ext, 16), dtype=np.int16))
    np.save(cat_dir / "ext_mass.npy", ext_mass)
    np.save(cat_dir / "ext_ok.npy", ext_ok)
    pl.DataFrame({
        "metric_key": ext_keys,
        "ik14": ext_keys,
        "smiles": ["CCO"] * n_ext,
        "formula": ["C2H6O"] * n_ext,
        "charge": pl.Series([0] * n_ext, dtype=pl.Int32),
        "primary_source": ["coconut_2026"] * n_ext,
    }).write_parquet(cat_dir / "ext.parquet")
    (cat_dir / "manifest.json").write_text(
        json.dumps({
            "schema": "catalogue-v2",
            "store_build": "test-build-1",
            "store_rows": n_store,
            "extension_rows": n_ext,
            "extension_unreadable": 1,
            "prior": list(catalogue.PRIOR),
            "sources": list(catalogue.CATALOGUE_SOURCES),
        })
    )

    rows = []
    fold_rows = []
    mol_id = 0
    bag = 0
    for r in np_store_rows.tolist():
        f_id = mol_id % 5
        buf = 1 if (f_id == 1 and mol_id % 2 == 1) else 0
        fold_rows.append({"mol_id": mol_id, "fold": f_id, "buffer": buf})
        for dom in ("orbitrap", "qtof") if mol_id % 3 == 0 else ("orbitrap",):
            rows.append({
                "bag": bag,
                "mol_id": mol_id,
                "domain": dom,
                "source": "gnps",
                "key": f"STKEY{r:09d}",
                "query_mass": 300.001,
                "truth_row": r,
                "np": True,
                "synth": False,
                "mass_ok": True,
                "store_dropped": False,
                "fold": f_id,
                "buffer": buf,
            })
            bag += 1
        mol_id += 1

    for i in range(10):
        f_id = (i % 4) + 1
        fold_rows.append({"mol_id": mol_id, "fold": f_id, "buffer": 0})
        rows.append({
            "bag": bag,
            "mol_id": mol_id,
            "domain": "qtof",
            "source": "massbank",
            "key": ext_keys[i],
            "query_mass": float(ext_mass[i]),
            "truth_row": n_store + 99 if i % 2 == 0 else -1,
            "np": True,
            "synth": False,
            "mass_ok": True,
            "store_dropped": False,
            "fold": f_id,
            "buffer": 0,
        })
        bag += 1
        mol_id += 1

    for i in range(10):
        f_id = (i % 4) + 1
        fold_rows.append({"mol_id": mol_id, "fold": f_id, "buffer": 0})
        rows.append({
            "bag": bag,
            "mol_id": mol_id,
            "domain": "orbitrap",
            "source": "pluskal_ms2",
            "key": f"OTHKEY{i:08d}",
            "query_mass": 300.001,
            "truth_row": i * 10 + 2,
            "np": False,
            "synth": False,
            "mass_ok": True,
            "store_dropped": False,
            "fold": f_id,
            "buffer": 0,
        })
        bag += 1
        mol_id += 1

    for src, syn in (("enveda-180", False), ("gnps", True)):
        for j in range(5):
            fold_rows.append({"mol_id": mol_id, "fold": 2, "buffer": 0})
            rows.append({
                "bag": bag,
                "mol_id": mol_id,
                "domain": "timstof",
                "source": src,
                "key": f"EXCL{src[:3]}{j:06d}",
                "query_mass": 300.001,
                "truth_row": 20 + j,
                "np": False,
                "synth": syn,
                "mass_ok": True,
                "store_dropped": False,
                "fold": 2,
                "buffer": 0,
            })
            bag += 1
            mol_id += 1

    roster_path = tmp_path / "roster.parquet"
    folds_path = tmp_path / "folds.parquet"
    folds_meta = tmp_path / "folds.json"
    pl.DataFrame(rows).write_parquet(roster_path)
    pl.DataFrame(fold_rows).write_parquet(folds_path)
    folds_meta.write_text(json.dumps({"generation": "s2-test"}))
    return store_dir, cat_dir, roster_path, folds_path, folds_meta


def test_feature_bounds_nofame_and_capped():
    mod = _load_mod()
    pnames = list(catalogue.PRIOR)
    b_nf = dict(zip(pnames, mod.feature_bounds(pnames, mode="nofame"), strict=True))
    b_cap = dict(zip(pnames, mod.feature_bounds(pnames, mode="capped", max_fame_w=0.12), strict=True))
    for c in mod.FAME_FEATURES:
        assert b_nf[c] == (0.0, 0.0)
        assert b_cap[c] == (0.0, 0.12)
    for c in mod.BIO_NONNEG_FEATURES:
        assert b_nf[c] == (0.0, None)
        assert b_cap[c] == (0.0, None)
    assert b_nf["in_pubchem"] == (-0.1, 0.2)
    assert b_cap["in_pubchem"] == (-0.1, 0.15)
    assert b_nf["atoms"] == (-0.25, 0.25)
    assert b_cap["atoms"] == (-0.25, 0.25)
    with pytest.raises(ValueError):
        mod.feature_bounds(pnames, mode="bogus")
    with pytest.raises(ValueError):
        mod.feature_bounds(pnames, mode="capped", max_fame_w=-0.01)


def test_solve_constrained_prior_enforces_physical_bounds():
    mod = _load_mod()
    pnames = list(catalogue.PRIOR)
    dim = len(pnames)
    col = {n: i for i, n in enumerate(pnames)}
    rng = np.random.default_rng(7)
    n_bags, k = 120, 32
    x = rng.normal(0.0, 1.0, size=(n_bags, k, dim)).astype(np.float32)
    x[:, 0, col["log1p_pc_synonyms"]] += 5.0
    x[:, 0, col["log1p_pc_literature"]] += 5.0
    x[:, 0, col["in_coconut"]] -= 4.0
    x[:, 0, col["in_npatlas"]] -= 4.0
    x[:, 0, col["np_likeness"]] -= 4.0
    x[:, 0, col["in_pubchem"]] += 6.0
    x[:, 0, col["atoms"]] -= 5.0
    x[:, :, col["log1p_lotus_organisms"]] = 0.0
    mask = np.ones((n_bags, k), dtype=bool)
    mask[:, -4:] = False
    x[~mask] = np.nan
    sw = np.ones(n_bags, dtype=np.float64)

    _, spread_nf, w_nf, loss_nf, info_nf = mod.solve_constrained_prior(
        x, mask, sw, pnames, mode="nofame", decay=1e-3
    )
    assert info_nf["success"]
    assert np.isfinite(loss_nf)
    assert np.all(np.isfinite(w_nf))
    assert spread_nf[col["log1p_lotus_organisms"]] == pytest.approx(1e-6)
    for c in mod.FAME_FEATURES:
        assert w_nf[col[c]] == 0.0
    for c in mod.BIO_NONNEG_FEATURES:
        assert w_nf[col[c]] >= 0.0
    assert -0.1 <= w_nf[col["in_pubchem"]] <= 0.2
    assert -0.25 <= w_nf[col["atoms"]] <= 0.25

    _, _, w_cap, loss_cap, info_cap = mod.solve_constrained_prior(
        x, mask, sw, pnames, mode="capped", max_fame_w=0.12, decay=1e-3
    )
    assert info_cap["success"]
    assert np.isfinite(loss_cap)
    for c in mod.FAME_FEATURES:
        assert 0.0 <= w_cap[col[c]] <= 0.12
    for c in mod.BIO_NONNEG_FEATURES:
        assert w_cap[col[c]] >= 0.0
    assert -0.1 <= w_cap[col["in_pubchem"]] <= 0.15
    assert -0.25 <= w_cap[col["atoms"]] <= 0.25


def test_select_bio_fit_table_leak_free_and_remaps_ext(tmp_path):
    mod = _load_mod()
    store_dir, cat_dir, roster_path, folds_path, _ = _make_synthetic_env(tmp_path)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir)
    table = pl.read_parquet(roster_path)
    fold_tbl = pl.read_parquet(folds_path)

    fit_f0 = mod.select_bio_fit_table(table, fold_tbl, cat, held=0)
    assert fit_f0.height > 0
    assert not fit_f0.filter(pl.col("fold") == 0).height
    assert not ((fit_f0["buffer"].to_numpy() & 1) != 0).any()
    assert not fit_f0.filter(pl.col("source") == "enveda-180").height
    assert not fit_f0.filter(pl.col("synth")).height
    assert fit_f0["mol_id"].n_unique() == fit_f0.height
    ext_selected = fit_f0.filter(pl.col("truth_row_v2") >= cat.n)
    assert ext_selected.height == 10

    fit_all = mod.select_bio_fit_table(table, fold_tbl, cat, held=-1)
    assert fit_all.filter(pl.col("fold") == 0).height > 0
    assert not fit_all.filter(pl.col("source") == "enveda-180").height
    assert not fit_all.filter(pl.col("synth")).height


def test_fit_prior_v2_end_to_end_serve_parity_and_ext_margin(tmp_path):
    mod = _load_mod()
    store_dir, cat_dir, roster_path, folds_path, folds_meta = _make_synthetic_env(tmp_path)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir)

    required_keys = {
        "fold_generation",
        "held",
        "prior_names",
        "mean",
        "spread",
        "weight",
        "loss",
        "alpha",
        "w_lib",
        "lib_floor",
        "lib_absent_thr",
    }
    for mode in ("nofame", "capped"):
        res = mod.fit_prior_v2(
            held=0,
            mode=mode,
            max_fame_w=0.12,
            np_weight=3.0,
            n_bags=200,
            negatives=32,
            cat_dir=cat_dir,
            store_dir=store_dir,
            roster_path=roster_path,
            folds_path=folds_path,
            folds_meta_path=folds_meta,
        )
        assert required_keys.issubset(res.keys())
        assert res["fold_generation"] == "s2-test"
        assert res["held"] == 0
        assert res["prior_names"] == list(cat.manifest["prior"])
        assert len(res["mean"]) == len(catalogue.PRIOR)
        assert len(res["spread"]) == len(catalogue.PRIOR)
        assert len(res["weight"]) == len(catalogue.PRIOR)
        assert np.isfinite(res["loss"])

        p_mean = torch.tensor(res["mean"], dtype=torch.float32)
        p_spread = torch.tensor(res["spread"], dtype=torch.float32)
        p_weight = torch.tensor(res["weight"], dtype=torch.float32)
        pr_np = np.asarray(cat.prior[:], dtype=np.float32)
        serve_scores = (((torch.from_numpy(pr_np) - p_mean) / p_spread) @ p_weight).numpy()
        helper_scores = mod.score_prior(pr_np, res)
        np.testing.assert_allclose(helper_scores, serve_scores, rtol=1e-4, atol=1e-4)

        ext_scores = serve_scores[cat.n : cat.n + 10]
        store_med = float(np.median(serve_scores[: cat.n]))
        assert float(np.median(ext_scores)) > store_med

        out_file = tmp_path / f"prior_{mode}.json"
        out_file.write_text(json.dumps(res))
        loaded = json.loads(out_file.read_text())
        assert loaded["prior_names"] == list(catalogue.PRIOR)


def test_cli_writes_compatible_json(tmp_path, monkeypatch):
    mod = _load_mod()
    store_dir, cat_dir, roster_path, folds_path, folds_meta = _make_synthetic_env(tmp_path)
    out_path = tmp_path / "out" / "prior_v2_capped_f0.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "fit_prior_v2.py",
            "--held",
            "0",
            "--mode",
            "capped",
            "--n-bags",
            "64",
            "--negatives",
            "16",
            "--cat-dir",
            str(cat_dir),
            "--store-dir",
            str(store_dir),
            "--roster",
            str(roster_path),
            "--folds",
            str(folds_path),
            "--folds-meta",
            str(folds_meta),
            "--out",
            str(out_path),
        ],
    )
    mod.main()
    assert out_path.is_file()
    payload = json.loads(out_path.read_text())
    assert payload["held"] == 0
    assert payload["mode"] == "capped"
    assert payload["fold_generation"] == "s2-test"
    assert payload["prior_names"] == list(catalogue.PRIOR)
    assert len(payload["weight"]) == len(catalogue.PRIOR)
    for c in mod.BIO_NONNEG_FEATURES:
        assert payload["weight"][payload["prior_names"].index(c)] >= 0.0
    for c in mod.FAME_FEATURES:
        w = payload["weight"][payload["prior_names"].index(c)]
        assert 0.0 <= w <= 0.12


def test_drop_duplicate_has_npl_and_max_atoms_w_bounds_and_solve():
    mod = _load_mod()
    pnames = list(catalogue.PRIOR)
    col = {n: i for i, n in enumerate(pnames)}
    b_fix = dict(
        zip(
            pnames,
            mod.feature_bounds(pnames, mode="capped", max_atoms_w=0.05, drop_duplicate_has_npl=True),
            strict=True,
        )
    )
    assert b_fix["has_np_likeness"] == (0.0, 0.0)
    assert b_fix["in_coconut"] == (0.0, None)
    assert b_fix["atoms"] == (-0.05, 0.05)

    for bad_atoms in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mod.feature_bounds(pnames, mode="capped", max_atoms_w=bad_atoms)

    rng = np.random.default_rng(19)
    n_bags, k, dim = 160, 32, len(pnames)
    x = rng.normal(0.0, 1.0, size=(n_bags, k, dim)).astype(np.float32)
    coc = (rng.random((n_bags, k)) < 0.05).astype(np.float32)
    coc[:100, 0] = 1.0
    x[:, :, col["in_coconut"]] = coc
    x[:, :, col["has_np_likeness"]] = coc
    x[:, 0, col["atoms"]] += 3.0
    mask = np.ones((n_bags, k), dtype=bool)
    sw = np.ones(n_bags, dtype=np.float64)

    for bad_decay in (-1e-4, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            mod.solve_constrained_prior(x, mask, sw, pnames, decay=bad_decay)

    _, _, w_def, _, info_def = mod.solve_constrained_prior(x, mask, sw, pnames, mode="capped", decay=1e-3)
    assert info_def["success"]
    assert w_def[col["in_coconut"]] > 0.05
    assert w_def[col["has_np_likeness"]] == pytest.approx(w_def[col["in_coconut"]], rel=1e-4, abs=1e-4)
    assert w_def[col["atoms"]] > 0.05

    _, _, w_fix, _, info_fix = mod.solve_constrained_prior(
        x,
        mask,
        sw,
        pnames,
        mode="capped",
        decay=1e-3,
        max_atoms_w=0.05,
        drop_duplicate_has_npl=True,
    )
    assert info_fix["success"]
    assert w_fix[col["has_np_likeness"]] == 0.0
    assert w_fix[col["in_coconut"]] > 0.05
    assert abs(w_fix[col["atoms"]]) <= 0.05 + 1e-12


def test_cli_drop_duplicate_has_npl_and_max_atoms_w(tmp_path, monkeypatch):
    mod = _load_mod()
    store_dir, cat_dir, roster_path, folds_path, folds_meta = _make_synthetic_env(tmp_path)
    out_path = tmp_path / "out" / "prior_v2_clean_f0.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "fit_prior_v2.py",
            "--held",
            "0",
            "--mode",
            "capped",
            "--drop-duplicate-has-npl",
            "--max-atoms-w",
            "0.05",
            "--decay",
            "0.05",
            "--n-bags",
            "64",
            "--negatives",
            "16",
            "--cat-dir",
            str(cat_dir),
            "--store-dir",
            str(store_dir),
            "--roster",
            str(roster_path),
            "--folds",
            str(folds_path),
            "--folds-meta",
            str(folds_meta),
            "--out",
            str(out_path),
        ],
    )
    mod.main()
    assert out_path.is_file()
    payload = json.loads(out_path.read_text())
    names = payload["prior_names"]
    w = payload["weight"]
    assert payload["drop_duplicate_has_npl"] is True
    assert payload["max_atoms_w"] == pytest.approx(0.05)
    assert payload["decay"] == pytest.approx(0.05)
    assert w[names.index("has_np_likeness")] == 0.0
    assert abs(w[names.index("atoms")]) <= 0.05 + 1e-12

