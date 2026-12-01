"""Unit tests for C1 library fixes: W1 flash_entropy parity and V4-clean candidate-anchored lookup."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.analogs import MAX_TOL_DA, TOL_DA, _clean
from casmi.isoformer.candidate_library import score_candidate_anchored_pairs
from casmi.spectra import SpectrumStore
from scripts.iso_rag.flash_fields import flash_fields
from scripts.iso_rag.reference_guard import c1_pairs, copy_components, eligible_reference_rows


def _write_mini_store(
    path: Path,
    *,
    precursors: list[float],
    peaks_list: list[list[tuple[float, float]]],
    adducts: list[str],
    modes: list[str],
    libs: list[str],
    mol_ids: list[int],
    high_res: list[bool] | None = None,
) -> SpectrumStore:
    path.mkdir(parents=True, exist_ok=True)
    n = len(precursors)
    if high_res is None:
        high_res = [True] * n
    mz_parts = [np.array([p[0] for p in pks], dtype=np.float32) for pks in peaks_list]
    in_parts = [np.array([p[1] for p in pks], dtype=np.float32) for pks in peaks_list]
    off = np.zeros(n + 1, dtype=np.int64)
    for i, m in enumerate(mz_parts):
        off[i + 1] = off[i] + len(m)
    mz = np.concatenate(mz_parts) if any(len(m) for m in mz_parts) else np.zeros(0, dtype=np.float32)
    inten = np.concatenate(in_parts) if any(len(x) for x in in_parts) else np.zeros(0, dtype=np.float32)

    adduct_vocab = sorted(set(adducts))
    adduct_idx = {a: i for i, a in enumerate(adduct_vocab)}
    (path / "adducts.txt").write_text("\n".join(adduct_vocab))
    np.save(path / "peak_off.npy", off)
    np.save(path / "mz.npy", mz)
    np.save(path / "intensity.npy", inten)
    np.save(path / "ce.npy", np.full(n, 20.0, dtype=np.float32))
    meta = pl.DataFrame({
        "spec_row": np.arange(n, dtype=np.int64),
        "spec_id": [f"S{i}" for i in range(n)],
        "mol_id": np.array(mol_ids, dtype=np.int64),
        "precursor_mz": np.array(precursors, dtype=np.float64),
        "adduct_id": np.array([adduct_idx[a] for a in adducts], dtype=np.int16),
        "lib_id": np.zeros(n, dtype=np.int8),
        "domain_id": np.zeros(n, dtype=np.int8),
        "mode": modes,
        "adduct": adducts,
        "lib": libs,
        "high_res": high_res,
    })
    meta.write_parquet(path / "meta.parquet")
    return SpectrumStore(path)


def test_w1_flash_entropy_recovery_matches_fit_and_live_parity(tmp_path: Path):
    """Verify W1 flash_fields recovers exact Flash-Entropy on missing exact_eligible donors (matching fit/live)."""
    from ms_entropy.entropy_search.flash_entropy_search_core import FlashEntropySearchCore

    q_peaks = [(100.05, 0.4), (150.08, 0.9), (210.12, 1.0)]
    r_exact_peaks = [(100.052, 0.35), (150.081, 0.85), (210.119, 1.0)]
    r_empty_peaks = [(299.5, 1.0)]  # above precursor - 1.6 -> empty after _clean
    r_analog_peaks = [(100.05, 0.5), (170.00, 1.0)]

    q_dir = tmp_path / "qstore"
    r_dir = tmp_path / "rstore"
    _write_mini_store(
        q_dir,
        precursors=[300.15],
        peaks_list=[q_peaks],
        adducts=["[M+H]+"],
        modes=["positive"],
        libs=["massbank"],
        mol_ids=[1],
    )
    _write_mini_store(
        r_dir,
        precursors=[300.15, 300.15, 314.17],
        peaks_list=[r_exact_peaks, r_empty_peaks, r_analog_peaks],
        adducts=["[M+H]+", "[M+H]+", "[M+H]+"],
        modes=["positive", "positive", "positive"],
        libs=["gnps", "gnps", "gnps"],
        mol_ids=[1, 2, 3],
    )

    # Expected exact Flash-Entropy for (q=0, r=0)
    core = FlashEntropySearchCore(max_ms2_tolerance_in_da=MAX_TOL_DA)
    core.build_index([{"precursor_mz": 300.15, "peaks": _clean(np.array([p[0] for p in r_exact_peaks], np.float32), np.array([p[1] for p in r_exact_peaks], np.float32), 300.15)}])
    qpk = _clean(np.array([p[0] for p in q_peaks], np.float32), np.array([p[1] for p in q_peaks], np.float32), 300.15)
    expected_exact = float(core.search_hybrid(precursor_mz=300.15, peaks=qpk, ms2_tolerance_in_da=TOL_DA)[0])
    assert expected_exact > 0.9

    keys = {"A": "A" * 14, "B": "B" * 14, "C": "C" * 14}
    tables = {
        "bags": pl.DataFrame({"bag_id": [10], "spectra": [[0]]}),
        "candidates": pl.DataFrame({"bag_id": [10, 10], "qid": [50, 50], "row": [1, 2], "key": [keys["A"], keys["C"]]}),
        "donors": pl.DataFrame({
            "bag_id": [10, 10, 10],
            "lib_row": [0, 1, 2],
            "query_row": [0, 0, 0],
            "key": [keys["A"], keys["B"], keys["C"]],
            "rank": [0, 1, 2],
            "exact_eligible": [True, True, False],
            "sim": [0.95, 0.50, 0.42],
        }),
    }
    names = {"bags": "bags.parquet", "candidates": "lists_s3.parquet", "donors": "donors.parquet"}
    bindings, inputs = {}, {}
    for role, fname in names.items():
        p = tmp_path / fname
        tables[role].write_parquet(p)
        inputs[fname] = receipt.file_digest(p)
        bindings[role] = {"digest": inputs[fname], "path": fname}

    # W1 analog archive contains ONLY the analog donor (lib_row=2), NOT exact donors (lib_row=0, 1)
    archive = tmp_path / "archive"
    archive.mkdir()
    arch_donors = archive / "donors.parquet"
    pl.DataFrame({
        "qid": [50], "lib_row": [2], "metric_key": [keys["C"]], "query_row": [0], "sim": [0.42],
    }).write_parquet(arch_donors)
    coverage = archive / "eval-pack.json"
    receipt.write(coverage, {"panel": "w1", "donors": receipt.file_digest(arch_donors)})

    spec = {
        "format": "iso-rag-input-v1",
        "donor_width": 5,
        "peak_width": 4,
        "tables": bindings,
        "stores": {
            "query_store": {"path": str(q_dir)},
            "reference_store": {"path": str(r_dir)},
        },
        "exact_library": {"copy_replay": {}},
        "donor_source": receipt.file_digest(coverage),
    }
    spec_path = tmp_path / "input.json"
    receipt.write(spec_path, spec)

    sc = tmp_path / "sidecar"
    sc.mkdir()
    presence = np.array([[True, True, True, False, False]], dtype=bool)
    same_key = np.zeros((2, 5), dtype=bool)
    same_key[0, 0] = True
    arrays = {
        "bag_ids": np.array([10]),
        "candidate_keys": np.array([[10, 1], [10, 2]]),
        "same_key": same_key,
        "donor_present": presence,
    }
    outputs = {}
    for name, arr in arrays.items():
        p = sc / f"{name}.npy"
        np.save(p, arr, allow_pickle=False)
        outputs[p.name] = receipt.file_digest(p)
    receipt.write(sc / "manifest.json", {
        "format": "iso-rag-sidecar-v2",
        "width": 5,
        "peak_width": 4,
        "inputs": inputs | {"origin": receipt.file_digest(spec_path)},
        "outputs": outputs,
    })

    flash, literal, proof = flash_fields(spec_path, sc, w1_coverage=coverage)
    # Exact donor 0 recovered (NOT zeroed!), empty-fragment donor 1 safely 0.0, analog donor 2 preserved
    np.testing.assert_allclose(flash[0, 0], expected_exact, atol=1e-6)
    assert flash[0, 1] == 0.0
    np.testing.assert_allclose(flash[0, 2], 0.42, atol=1e-6)
    assert proof["flash"]["recovered_missing_prefix"] == 2
    assert proof["flash"]["recovered_missing_nonzero"] == 1
    assert bool(literal[0, 0]) and bool(literal[1, 2])


def test_candidate_anchored_lookup_v4_zero_leakage_and_cross_instrument(tmp_path: Path):
    """Verify V4 embargo (copy component, same-lib, held-key) + cross-instrument/adduct recovery + decoy rejection."""
    # Single store containing query scan (row 0) and 5 reference spectra (rows 1..5):
    # row 0: query [M+H]+ (neutral mass = 300.142724), massbank
    # row 1: truth key T, [M+NH4]+ (cross-adduct, +17.02655 Da), gnps, +18 mDa QTOF drift -> MUST RECOVER!
    # row 2: truth key T, [M+H]+, massbank (SAME collection as query!) -> MUST EXCLUDE!
    # row 3: truth key T, [M+H]+, gnps, IN COPY COMPONENT of row 0 -> MUST EXCLUDE!
    # row 4: held key H (not in W1 exceptions), [M+H]+, gnps -> MUST EXCLUDE!
    # row 5: decoy key D, [M+H]+, gnps, unrelated peaks -> MUST HAVE 0 MATCHED PEAKS!
    mh = 301.1500
    mnh4 = mh + 17.02655
    q_peaks = [(105.034, 0.5), (149.060, 0.8), (205.090, 1.0), (241.110, 0.6)]
    # Cross-adduct ref: two direct fragments with +18 mDa drift + two neutral-loss-shifted fragments
    r_cross_peaks = [(105.052, 0.4), (149.078, 0.7), (205.090 + 17.02655 + 0.015, 0.9), (241.110 + 17.02655, 0.5)]
    r_decoy_peaks = [(88.111, 0.9), (133.222, 0.8), (191.333, 1.0)]

    store_dir = tmp_path / "store"
    store = _write_mini_store(
        store_dir,
        precursors=[mh, mnh4, mh, mh, mh, mh],
        peaks_list=[q_peaks, r_cross_peaks, q_peaks, q_peaks, q_peaks, r_decoy_peaks],
        adducts=["[M+H]+", "[M+NH4]+", "[M+H]+", "[M+H]+", "[M+H]+", "[M+H]+"],
        modes=["positive"] * 6,
        libs=["massbank", "gnps", "massbank", "gnps", "gnps", "gnps"],
        mol_ids=[10, 10, 10, 10, 20, 30],
    )
    key_t, key_h, key_d = "T" * 14, "H" * 14, "D" * 14
    meta = store.meta.with_columns(
        key=pl.Series([key_t, key_t, key_t, key_t, key_h, key_d], dtype=pl.String)
    )

    # Copy component links query row 0 <-> ref row 3
    exact_groups = np.arange(6, dtype=np.int64)
    components = copy_components(exact_groups, np.array([[0, 3]], dtype=np.int64))
    assert components[0] == components[3]

    # V4 eligible references: key_t is in W1 exceptions; key_h is held without exception
    eligible = eligible_reference_rows(
        meta.filter(pl.col("spec_row") > 0),
        role_rows=np.arange(1, 6, dtype=np.int64),
        held_keys=[key_t, key_h],
        lane="w1",
        blocked_rows=[],
        w1_held_keys=[key_t],
    )
    assert set(eligible["spec_row"].to_list()) == {1, 2, 3, 5}  # row 4 (held H) excluded

    bags = pl.DataFrame({"bag_id": [1], "spectra": [[0]]})
    cands = pl.DataFrame({
        "bag_id": [1, 1, 1],
        "row": [100, 101, 102],
        "key": [key_t, key_h, key_d],
    })
    pairs = c1_pairs(bags, cands, meta, eligible, components, precursor_da=0.02, cross_adduct=True)
    # Row 2 (same lib massbank) and row 3 (copy component of row 0) MUST be excluded!
    assert set(pairs["lib_row"].to_list()) == {1, 5}
    assert key_h not in pairs["key"].to_list()

    feats = score_candidate_anchored_pairs(pairs, store, store, tol_wide=0.025)
    by_key = {r["key"]: r for r in feats.iter_rows(named=True)}

    # Truth candidate recovers strong cross-instrument & cross-adduct match
    t_row = by_key[key_t]
    assert t_row["ca_n_matched"] >= 3
    assert t_row["ca_mod_cos"] > 0.70
    assert t_row["ca_flash_hybrid"] > 0.50
    assert t_row["ca_nl_cos"] > 0.30

    # Decoy candidate in library gets ZERO spectral match (SwapGuard / disjoint_1713 FP guard)
    d_row = by_key[key_d]
    assert d_row["ca_n_matched"] == 0
    assert d_row["ca_mod_cos"] == 0.0
    assert d_row["ca_flash_hybrid"] == 0.0
    assert d_row["ca_ent_wide"] == 0.0
