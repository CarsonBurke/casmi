"""The live spectral ledger cannot preserve a hidden acquisition as a donor."""

import json

import polars as pl
import pytest
from test_iso_rag_pack import _persist_spectrum_store, _Spectra

from casmi.isoformer.library_live import build_live_library, hybrid_binding, live_donor_width, live_donors
from casmi.spectra import SpectrumStore


def test_hybrid_slots_block_copies_of_inactive_bags_and_keep_independent_ions(tmp_path):
    q, ref = tmp_path / "q", tmp_path / "ref"
    _persist_spectrum_store(_Spectra([([50, 63, 90, 199], 200), ([80, 120], 200)], [8, 9]), q)
    _persist_spectrum_store(_Spectra([([80, 120], 300), ([50, 90], 200), ([40, 80], 190)], [3, 5, 7]), ref)
    # Hidden and reference releases carry different physical acquisition collection names.
    for store, collection in ((q, "enveda-np-examples"), (ref, "massbank")):
        meta_path = store / "meta.parquet"
        pl.read_parquet(meta_path).with_columns(lib=pl.lit(collection)).write_parquet(meta_path)
    qstore, library = SpectrumStore(q), SpectrumStore(ref)
    active = pl.DataFrame({"qid": [15], "spectra": [[0]]})
    searched = pl.DataFrame({"qid": [15, 16], "spectra": [[0], [1]]})
    hits = pl.DataFrame({"qid": [15, 15, 15], "mol_id": [3, 5, 7], "lib_row": [0, 1, 2],
                         "sim": [.95, .8, .7], "is_true": [True, False, False]})
    owners = pl.DataFrame({"mol_id": [3, 5, 7], "formula": ["CH4"] * 3,
                           "metric_key": ["A" * 14, "B" * 14, "C" * 14]})
    donors, read = live_donors(active, searched, hits, qstore, library, owners)
    assert donors.select("bag_id", "lib_row", "rank", "exact_eligible").rows() == [
        (15, 1, 0, True), (15, 2, 1, False),
    ]
    assert (read["queried_scans"], read["prospective_rows"], read["vetoed_rows"]) == (2, 3, 1)
    assert "is_true" not in donors.columns
    with pytest.raises(ValueError, match="absent from the hybrid search roster"):
        live_donors(active.with_columns(spectra=pl.lit([1])), searched, hits, qstore, library, owners)
    with pytest.raises(ValueError, match="invalid physical donor"):
        live_donors(active, searched, hits.with_columns(mol_id=pl.col("mol_id") + 1), qstore, library, owners)


def test_wide_donor_ledger_keeps_its_aligned_prefix_and_never_enables_tail_identity(tmp_path):
    q, ref = tmp_path / "q", tmp_path / "ref"
    _persist_spectrum_store(_Spectra([([50, 63, 90, 199], 200)], [0]), q)
    _persist_spectrum_store(_Spectra([([100 + i, 180], 200) for i in range(28)], list(range(1, 29))), ref)
    for path, collection in ((q, "enveda-np-examples"), (ref, "massbank")):
        meta = path / "meta.parquet"
        pl.read_parquet(meta).with_columns(lib=pl.lit(collection)).write_parquet(meta)
    owners = pl.DataFrame({"mol_id": range(1, 29), "formula": ["CH4"] * 28,
                           "metric_key": [f"{i:014d}" for i in range(28)]})
    active = pl.DataFrame({"qid": [15], "spectra": [[0]]})
    hits = pl.DataFrame({"qid": [15] * 28, "mol_id": range(1, 29), "lib_row": range(28),
                         "sim": [1 - i / 30 for i in range(28)]})
    stores = SpectrumStore(q), SpectrumStore(ref)
    aligned, _ = live_donors(active, active, hits, *stores, owners)
    wide, report = live_donors(active, active, hits, *stores, owners, donor_width=25)
    assert wide.head(4).equals(aligned)
    assert wide["exact_eligible"].to_list() == [True] * 4 + [False] * 21
    assert (report["donor_width"], report["tail_slots"], report["tail_bags"]) == (25, 21, 1)
    with pytest.raises(ValueError, match="library-enabled"):
        live_donor_width({"live_donor_width": 16})


def test_live_pack_refuses_an_edited_hybrid_ledger(tmp_path):
    query, reference = tmp_path / "q", tmp_path / "corpus"
    physical = reference / "spectra_store"
    reference.mkdir()
    _persist_spectrum_store(_Spectra([([50, 90], 200)], [0]), query)
    _persist_spectrum_store(_Spectra([([40, 90], 190)], [1]), physical)
    hits, queries, signature = (tmp_path / name for name in ("hits.parquet", "q.parquet", "receipt.json"))
    pl.DataFrame({"qid": [0], "mol_id": [1], "lib_row": [0], "sim": [.9]}).write_parquet(hits)
    pl.DataFrame({"qid": [0], "spectra": [[0]]}).write_parquet(queries)
    signature.write_text(json.dumps(hybrid_binding(query, physical, hits, queries)))
    pl.read_parquet(hits).with_columns(sim=pl.lit(.8)).write_parquet(hits)
    with pytest.raises(ValueError, match="hybrid search receipt"):
        build_live_library(tmp_path, tmp_path / "slate.parquet", pl.DataFrame(), query, reference, hits,
                           queries, tmp_path / "sidecar", 1, hybrid_manifest=signature)


def test_library_query_map_allow_subset_for_chunked_e2e(tmp_path):
    """Chunked E2E slates pass signed subset rosters without dropping LibrarySidecar RAG."""
    import numpy as np

    from casmi.isoformer.serve import library_query_map
    from casmi.omni import data as odata

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pl.DataFrame({
        "bag_id": [10, 10, 10],
        "qid": [1, 1, 1],
        "ik14": ["R0", "R1", "R2"],
        "row": [0, 1, 2],
        "formula": ["CH4", "CH4", "C2H6"],
        "ok": [True, True, True],
        "rank": [0, 1, 2],
    }).write_parquet(inputs / "lists_s3.parquet")
    pl.DataFrame({"bag_id": [10], "spectra": [[0, 1]]}).write_parquet(inputs / "bags.parquet")

    sub_rows = pl.DataFrame({
        "qid": [1, 1],
        "ik14": ["R0", "R2"],
        "row": [0, 2],
        "formula": ["CH4", "C2H6"],
    })
    queries = pl.DataFrame({"qid": [1], "spectra": [[0, 1]]})
    cells = odata.QueryCells(
        cell=np.array([0, 1], dtype=np.int64),
        query=np.array([0, 0], dtype=np.int64),
        row=np.array([0, 2], dtype=np.int64),
        spec_off=np.array([0, 2], dtype=np.int64),
        spec=np.array([0, 1], dtype=np.int64),
    )

    with pytest.raises(ValueError, match="complete signed candidate roster"):
        library_query_map(inputs, sub_rows, queries, cells, allow_subset=False)

    q2b = library_query_map(inputs, sub_rows, queries, cells, allow_subset=True)
    np.testing.assert_array_equal(q2b, np.array([10], dtype=np.int64))

    bad_rows = pl.DataFrame({"qid": [1], "ik14": ["R99"], "row": [99], "formula": ["CH4"]})
    with pytest.raises(ValueError, match="absent from the signed roster"):
        library_query_map(inputs, bad_rows, queries, cells, allow_subset=True)


def test_r4_p1_2_build_live_library_reads_train_ik14s_and_excludes_raw_enol_donor(tmp_path):
    """R4-P1-2: `build_live_library` reads `train_ik14s` from `structures.parquet` and excludes a keto-keyed
    donor whose `train_ik14s` matches a raw enol exclusion key BEFORE RAG donor ranking & packing."""
    from unittest import mock

    query_dir = tmp_path / "q"
    ref_root = tmp_path / "corpus"
    physical = ref_root / "spectra_store"
    ref_root.mkdir()
    _persist_spectrum_store(_Spectra([([50, 90, 150], 200)], [0]), query_dir)
    _persist_spectrum_store(_Spectra([([50, 90, 140], 200), ([40, 80, 130], 190)], [10, 11]), physical)
    for store, collection in ((query_dir, "enveda-np-examples"), (physical, "massbank")):
        meta_path = store / "meta.parquet"
        pl.read_parquet(meta_path).with_columns(lib=pl.lit(collection)).write_parquet(meta_path)

    keto_key = "KETOKEYAAAAAAA"
    enol_key = "ENOLKEYBBBBBBB"
    ctrl_key = "CTRLKEYCCCCCCC"
    pl.DataFrame(
        {
            "mol_id": [10, 11],
            "smiles": ["CC(=O)CC(=O)C", "CCO"],
            "formula": ["C5H8O2", "C2H6O"],
            "key": [keto_key, ctrl_key],
            "train_ik14s": [[keto_key, enol_key], [ctrl_key]],
        }
    ).write_parquet(ref_root / "structures.parquet")

    table_dir = tmp_path / "table"
    table_dir.mkdir()
    pl.DataFrame({"qid": [1], "spectra": [[0]]}).write_parquet(table_dir / "queries.parquet")
    slate_p = tmp_path / "slate.parquet"
    pl.DataFrame({"qid": [1]}).write_parquet(slate_p)
    hits_p = tmp_path / "hits.parquet"
    pl.DataFrame({"qid": [1, 1], "mol_id": [10, 11], "lib_row": [0, 1], "sim": [0.95, 0.70]}).write_parquet(hits_p)
    hq_p = tmp_path / "hq.parquet"
    pl.DataFrame({"qid": [1], "spectra": [[0]]}).write_parquet(hq_p)
    sig_p = tmp_path / "receipt.json"
    sig_p.write_text(json.dumps(hybrid_binding(query_dir, physical, hits_p, hq_p)), encoding="utf-8")

    captured_donors: list[pl.DataFrame] = []

    def _spy_pack(_t, _s, _p, _qs, _rs, _st, donors, _out, _w, **_kw):
        captured_donors.append(donors.clone())
        return {"packed": True}

    with mock.patch("casmi.isoformer.library_pack.pack_live_library", side_effect=_spy_pack):
        _, rep_g = build_live_library(
            table_dir, slate_p, pl.DataFrame(), query_dir, ref_root, hits_p, hq_p, tmp_path / "out_g", 1,
            hybrid_manifest=sig_p, quarantine=False, exclude_keys={enol_key},
        )
        _, rep_pq = build_live_library(
            table_dir, slate_p, pl.DataFrame(), query_dir, ref_root, hits_p, hq_p, tmp_path / "out_pq", 1,
            hybrid_manifest=sig_p, quarantine=False, per_qid_exclude_keys={1: {enol_key}},
        )

    assert rep_g["excluded_donor_rows"] == 1
    assert rep_pq["excluded_donor_rows"] == 1
    assert captured_donors[0]["key"].to_list() == [ctrl_key]
    assert captured_donors[1]["key"].to_list() == [ctrl_key]
