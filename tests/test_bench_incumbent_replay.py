import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.cache import KeyIndex, key_hashes
from scripts.bench.incumbent_blocks import packed_reader, save_block
from scripts.bench.incumbent_compare import issued_rr
from scripts.bench.incumbent_projection import catalogue_rows, development_ids, panel_answers
from scripts.bench.incumbent_reference import load_hits
from scripts.bench.incumbent_replay import ordered_lookup
from scripts.bench.series import c2_fit_rows


def test_ordered_inverse_lookup_preserves_physical_cache_rows(tmp_path: Path):
    keys = ["CCO", "C=O", "c1ccccc1"]
    check = key_hashes(keys)
    order = np.argsort(check[:, 0])
    sources = {"hash": check[order, 0], "check": check[order, 1], "row": order + 1500}
    want = ["c1ccccc1", "N", "CCO", "C=O"]
    expected_position, expected_row = KeyIndex(tmp_path).lookup(sources, want)
    position, row = ordered_lookup(None, sources, want)
    assert dict(zip(position, row, strict=True)) == dict(zip(expected_position, expected_row, strict=True))


def test_writer_role_veto_uses_physical_corpus_rows(tmp_path: Path):
    pack = tmp_path / "aligned/wpack2"
    pack.mkdir(parents=True)
    pl.DataFrame({"spec_id": [15, 18, 19, 101], "role": [1, 3, 4, 0]}).write_parquet(pack / "spectra.parquet")
    assert c2_fit_rows(tmp_path).to_dicts() == [{"spectrum_row": 15}, {"spectrum_row": 18}]


def test_development_hits_require_the_same_query_role(tmp_path: Path):
    from scripts.bench.incumbent_reference import PEAKS, digest, test_inputs

    reference, test, hits = (tmp_path / name for name in ("reference", "input", "hits"))
    for path in (reference, test / "spectra_store", hits):
        path.mkdir(parents=True)
    (reference / "manifest.json").write_text("{}")
    for name in ("queries.parquet", "spectra_store/meta.parquet", *(f"spectra_store/{name}" for name in PEAKS)):
        (test / name).touch()
    frame = pl.DataFrame({"qid": [1], "lib_row": [5]})
    table = hits / "analogs.parquet"
    frame.write_parquet(table)
    manifest = hits / "manifest.json"
    signature = {"reference": digest(reference / "manifest.json"), "test": test_inputs(test),
                 "outputs": {table.name: digest(table)}}
    dev = {"role": "dev", "membership": {"sha256": "membership"}}
    receipt.write(manifest, signature)
    assert load_hits(hits, reference, test).equals(frame)
    with pytest.raises(ValueError, match="another query role"):
        load_hits(hits, reference, test, dev)
    receipt.write(manifest, signature | {"development": dev})
    assert load_hits(hits, reference, test, dev).equals(frame)
    with pytest.raises(ValueError, match="another query role"):
        load_hits(hits, reference, test)


def test_packed_inverse_keeps_native_block_and_rejects_changed_bags(tmp_path: Path):
    import torch

    subdir = tmp_path / "blocks"
    subdir.mkdir()
    payload = subdir / "000000.pt"
    actual = save_block({"cand": torch.tensor([0]), "pair_cand": torch.tensor([0]),
                         "chunks": [(torch.tensor([5]), np.int64(1))]}, payload)
    assert actual["sha256"] == hashlib.sha256(payload.read_bytes()).hexdigest()
    (tmp_path / "blocks.json").write_text(json.dumps({
        "rows": 1, "block_rows": 1, "cross_peaks": 1, "fragment_cuts": 2,
        "blocks": [actual],
    }))
    arrays = {"spec_lo": [0], "spec_hi": [1], "query_n": [2], "query_mz": [[301., 101.]],
              "spec_deltas": [[1., -1.]], "ann": [[[1], [2]]]}
    for name, values in arrays.items():
        np.save(tmp_path / f"{name}.npy", np.asarray(values))
    reader = packed_reader(tmp_path, lambda: "native-shape")
    args = ([0], np.asarray([0]), np.asarray([1]), [np.asarray([101.])], np.asarray([[1., -1.]]), np.asarray([301.]))
    block = reader(*args, cross_peaks=1, fragment_cuts=2, block=1)
    assert block.shape == "native-shape"
    assert len(block) == 1
    assert block[0]["pair_cand"].tolist() == [0]
    assert block[0]["chunks"][0][1] == 1
    with pytest.raises(ValueError, match="acquisition inputs changed"):
        reader(*args[:-1], np.asarray([302.]), cross_peaks=1, fragment_cuts=2, block=1)


def test_issued_read_keeps_unparseable_slots_and_empty_bags():
    bags = pl.DataFrame({"qid": [3, 4, 5], "key": ["t", "t", "u"]})
    issued = pl.DataFrame({"qid": [3, 4], "smiles": [["bad", "matches"], ["rival"]]})
    keys = pl.DataFrame({"smiles": ["bad", "matches", "rival"], "key": [None, "t", "u"]})
    assert issued_rr(bags, issued, keys)["rank"].to_list() == [2, None, None]


def test_writer_projection_requires_the_same_drawing_and_retains_paired_scalars():
    roster = pl.DataFrame({"qid": [7], "isomer_start": [1], "isomer_stop": [4]})
    drawings = ["CCC", "NCO", "OCN", "CCC"]
    store = SimpleNamespace(
        ik14=np.array(["a", "b", "b", "d"], dtype="S14"),
        smiles=lambda rows: [drawings[i] for i in rows],
    )
    scored = pl.DataFrame({"qid": [7, 7, 7], "ik14": ["b", "b", "d"], "smiles": ["NCO", "NCO", "CCO"],
                           "spelling": ["NCO", "NCO", "CCO"], "writer": [-1., -3., -4.], "prior": [-2., -5., -6.],
                           "origin": ["shortlist", "written", "written"]})
    assert catalogue_rows(roster, scored, store).select("qid", "isomer_row", "q", "q_prior").rows() == [(7, 1, -1., -2.)]


def test_native_query_order_maps_by_molecule_id(tmp_path: Path):
    native = tmp_path / "input"
    native.mkdir()
    pl.DataFrame({"molecule_id": ["b", "a"], "spectra": [[7], [8]]}).write_parquet(native / "queries.parquet")
    pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "molecule_id": ["a", "b"],
                  "key": ["truth_a", "truth_b"], "formula": ["CH4", "C2H6"]}).write_parquet(tmp_path / "answers.parquet")
    mapped = panel_answers(native)
    assert mapped.select("qid", "panel_qid", "molecule_id", "key").rows() == [
        (0, 1, "b", "truth_b"), (1, 0, "a", "truth_a"),
    ]
    issued = pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "smiles": [["CC"], ["C"]]})
    keys = pl.DataFrame({"smiles": ["CC", "C"], "key": ["truth_b", "truth_a"]})
    assert issued_rr(mapped, issued, keys)["rank"].to_list() == [1, 1]


def test_forward_slice_accepts_sparse_signed_development_queries(tmp_path):
    from scripts.bench.refit_panel_forward import PanelSlice

    test = tmp_path / "bench/np-series/input-v1/input"
    membership = tmp_path / "bench/series-guard/confirmation-v1"
    work, rankers = tmp_path / "work", tmp_path / "rank"
    for path in (test, membership, work / "prepare", work / "shortlist", rankers / "fit-guided"):
        path.mkdir(parents=True)
    native = pl.DataFrame({"qid": pl.Series([0, 1, 2], dtype=pl.UInt32), "molecule_id": ["b", "a", "c"],
                           "mol_id": [200, 100, 300], "spectra": [[7], [8], [9, 10]]})
    native.write_parquet(test / "queries.parquet")
    pl.DataFrame({"qid": pl.Series([0, 1, 2], dtype=pl.UInt32), "molecule_id": ["a", "b", "c"]}).write_parquet(
        test.parent / "answers.parquet")
    pl.DataFrame({"arm": ["np-series"] * 3, "panel_qid": pl.Series([0, 1, 2], dtype=pl.UInt32),
                  "role": ["confirmation", "dev", "dev"]}).write_parquet(membership / "members.parquet")
    receipt.write(test.parent / "manifest.json", {"outputs": {
        "answers.parquet": receipt.file_digest(test.parent / "answers.parquet"),
        "input/queries.parquet": receipt.file_digest(test / "queries.parquet"),
    }})
    receipt.write(membership / "manifest.json", {
        "inputs": {str(test.parent / "manifest.json"): receipt.file_digest(test.parent / "manifest.json")},
        "outputs": {"members.parquet": receipt.file_digest(membership / "members.parquet")},
    })
    ids, source = development_ids(tmp_path, "np-series", test)
    assert ids.to_list() == [0, 2]
    receipt.write(rankers / "fit-guided/manifest.json", {})
    model = receipt.file_digest(rankers / "fit-guided/manifest.json")
    binding = {"query_input": receipt.file_digest(test.parent / "manifest.json"), "query_range": [0, 3],
               "reference": {}, "runtime": {}, "development": source}
    shortlist = work / "shortlist/shortlist.parquet"
    prepared = work / "prepare/queries.parquet"
    pl.DataFrame({"qid": [0, 2], "ik14": ["a", "c"], "smiles": ["CO", "CC"]}).write_parquet(shortlist)
    receipt.write(shortlist.parent / "complete.json", binding | {"phase": "shortlist", "metrics": {"ranker": model},
                  "outputs": {shortlist.name: receipt.file_digest(shortlist)}})

    def prepare(frame):
        frame.write_parquet(prepared)
        receipt.write(prepared.parent / "complete.json", binding | {
            "phase": "prepare", "outputs": {prepared.name: receipt.file_digest(prepared)}})

    prepare(native.filter(pl.col("qid").is_in(ids.implode())))
    panel = PanelSlice.open(tmp_path, "np-series", work, rankers)
    assert panel.query_spectra() == {0: [7], 2: [9, 10]}
    assert panel.binding["development"] == source
    prepare(native)
    with pytest.raises(ValueError, match="frozen blinded acquisition bags"):
        PanelSlice.open(tmp_path, "np-series", work, rankers)
