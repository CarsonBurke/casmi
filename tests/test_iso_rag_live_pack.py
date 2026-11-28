"""Bind blind live-sidecar inputs to the native scorer's candidate and scan order."""

import json

import numpy as np
import polars as pl
import pytest
from test_iso_rag_pack import _persist_spectrum_store, _Spectra

from casmi import receipt
from casmi.chem import metric_key
from casmi.e2s.kpack import PackedSpectra
from casmi.isoformer.library_data import LibrarySidecar
from casmi.isoformer.library_pack import pack_live_library
from casmi.isoformer.serve import library_query_map, select_slate
from casmi.spectra import SpectrumStore


@pytest.fixture
def inputs(tmp_path):
    query = _Spectra([([50, 63, 90, 199], 200), ([80, 120], 200)], [9, 3])
    donors = _Spectra([([50, 90], 200), ([40, 80], 190)], [51, 32])
    _persist_spectrum_store(query, tmp_path / "query")
    _persist_spectrum_store(donors, tmp_path / "refs")
    table = tmp_path / "native"
    graph = table / "packed"
    graph.mkdir(parents=True)
    receipt.write(graph / "packed.json", {"rows_id": "live-graph-order"})
    receipt.write(table / "build.json", {"rows_id": "live-graph-order", "store": str(tmp_path / "query")})
    PackedSpectra.build(query).save(table / "spectra")

    keys = {"qid": [7, 7, 7, 8], "ik14": ["a", "b", "alias-b", "other-b"]}
    frame = pl.DataFrame(keys | {"row": [12, 3, 3, 3], "formula": ["CH4", "C2H6", "C2H6", "C2H6"],
                                "ok": [True] * 4})
    frame.write_parquet(table / "table.parquet")
    queries = pl.DataFrame({"qid": [8, 7], "spectra": [[1], [1, 0]]})
    queries.write_parquet(table / "queries.parquet")
    slate = tmp_path / "slate.parquet"
    frame.select("qid", "ik14").reverse().write_parquet(slate)

    # Label and supplied key inputs cannot affect packing.
    proposals = pl.DataFrame(keys | {"smiles": ["C", "CC", "CC", "CC"],
                                    "is_true": [False, True, False, True], "mkey": ["F" * 14] * 4})
    methane, ethane = metric_key("C"), metric_key("CC")
    refs = pl.DataFrame({"mol_id": [32, 51], "smiles": ["CC", "C"], "formula": ["C2H6", "CH4"],
                         "metric_key": [ethane, methane]})
    ledger = pl.DataFrame({"bag_id": [7, 7], "lib_row": [1, 0], "key": [ethane, methane],
                           "formula": ["C2H6", "CH4"], "rank": [0, 1], "exact_eligible": [False, True]})
    return dict(table=table, slate=slate, proposals=proposals, query_store=SpectrumStore(tmp_path / "query"),
                reference_store=SpectrumStore(tmp_path / "refs"), reference_structures=refs, donors=ledger,
                output=tmp_path / "library", workers=1)


def test_live_library_binds_counted_order_and_retains_unsupported_query(inputs):
    product = pack_live_library(**inputs, retrieval_receipt={"guard": "checked"})
    table, slate = inputs["table"], inputs["slate"]
    sidecar = LibrarySidecar.open(product["library_sidecar"], product["library_inputs"],
                                  table / "spectra", table / "packed")
    manifest = product["library_sidecar"] / "manifest.json"
    assert receipt.file_digest(manifest)["sha256"] == product["library_sha"]
    bound = json.loads(manifest.read_text())["inputs"]
    assert bound["retrieval"] == {"guard": "checked"}
    assert bound["measured_donors"]["rows"] == 2
    assert bound["measured_queries"]["rows"] == 2
    rows, cells, _ = select_slate(pl.read_parquet(table / "table.parquet"),
                                  pl.read_parquet(table / "queries.parquet"), pl.read_parquet(slate), False)
    assert library_query_map(product["library_inputs"], rows,
                             pl.read_parquet(table / "queries.parquet"), cells).tolist() == [8, 7]
    assert sidecar.bag_ids.tolist() == [7, 8]
    assert sidecar.candidate_keys.tolist() == [[7, 3], [7, 12], [8, 3]]
    assert sidecar.scan_keys.tolist() == [[7, 0], [7, 1], [8, 1]]
    assert sidecar.same_key.tolist() == [[False] * 4, [False, True, False, False], [False] * 4]
    aligned = sidecar.peak_keys[:, 1] == 0
    assert sidecar.peak_valid[aligned, :2].all()
    assert sidecar.direct[aligned, :2].tolist() == [[False, True], [False, True]]
    assert not sidecar.donor[1].any()
    signed = pl.read_parquet(product["library_inputs"] / "lists_s3.parquet")
    assert signed["ik14"].to_list() == ["other-b", "alias-b", "b", "a"]
    assert {"mkey", "is_true"}.isdisjoint(signed.columns)
    with pytest.raises(FileExistsError):
        pack_live_library(**inputs)


def test_live_library_rejects_different_drawing_at_same_graph_row(inputs):
    proposals = inputs["proposals"].with_columns(
        pl.when(pl.col("ik14") == "alias-b").then(pl.lit("CCC")).otherwise(pl.col("smiles")).alias("smiles"),
    )
    with pytest.raises(ValueError, match="different nominee drawings or formulas"):
        pack_live_library(**(inputs | {"proposals": proposals}))
    assert not inputs["output"].exists()


def test_live_library_signs_intact_512_candidate_order(inputs):
    table, slate = inputs["table"], inputs["slate"]
    keys = [f"alias-{i:03}" for i in range(512)]
    candidates = pl.DataFrame({"ik14": keys}).with_columns(
        qid=pl.lit(7), row=pl.lit(3), formula=pl.lit("C2H6"), ok=pl.lit(True),
    )
    candidates.write_parquet(table / "table.parquet")
    candidates.select("qid", "ik14").reverse().write_parquet(slate)
    proposals = candidates.select("qid", "ik14", smiles=pl.lit("CC"))
    product = pack_live_library(**(inputs | {"proposals": proposals}))
    signed = pl.read_parquet(product["library_inputs"] / "lists_s3.parquet").sort("rank")
    assert signed["ik14"].to_list() == keys[::-1]


def test_live_library_wide_packs_measured_tail_and_omits_unsupported_donors(inputs):
    with pytest.raises(ValueError, match="tail slots cannot authorize exact-key"):
        pack_live_library(**inputs, donor_width=16, peak_width=1)
    inputs["donors"] = inputs["donors"].with_columns(rank=1 - pl.col("rank"))
    product = pack_live_library(**inputs, donor_width=16, peak_width=1)
    table = inputs["table"]
    sidecar = LibrarySidecar.open(product["library_sidecar"], product["library_inputs"],
                                  table / "spectra", table / "packed")
    assert sidecar.donor.shape[:2] == (2, 16)
    assert sidecar.peak.shape[1] == 1 and sidecar.same_key[1, 0]
    assert sidecar.donor_present[:, :2].tolist() == [[True, True], [False, False]]
    assert not sidecar.donor_present[:, 2:].any()


def test_live_library_rejects_altered_acquisition_peaks(inputs):
    table = inputs["table"]
    path = table / "spectra/mz.npy"
    peaks = np.load(path)
    peaks[1] += 0.25
    np.save(path, peaks)
    with pytest.raises(ValueError, match="raw measured peaks differ"):
        pack_live_library(**inputs)
    assert not inputs["output"].exists()



def test_live_library_rejects_query_store_beside_native_source(inputs):
    table = inputs["table"]
    receipt.write(table / "build.json", {"rows_id": "live-graph-order", "store": "other/spectra_store"})
    with pytest.raises(ValueError, match="spectrum store differs from the native query source"):
        pack_live_library(**inputs)
    assert not inputs["output"].exists()
