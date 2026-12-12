import json
import sys
from dataclasses import fields, replace

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from casmi.chem import ELEMENT_INDEX
from casmi.e2s.kpack import PackedSpectra
from casmi.isoformer import library_pack
from casmi.isoformer.library_data import SPECTRA_INPUTS, LibrarySidecar
from casmi.spectra import AdductVocab
from scripts.iso_rag import pack
from scripts.iso_rag.pack import FORMAT, STORE_FILES, TABLES, build_sidecar, main, write_sidecar


class _Spectra:
    def __init__(self, rows, mol_ids):
        self.adducts = AdductVocab(["[M+H]+"])
        self._peak_rows = [np.array(peaks, dtype=np.float64) for peaks, _ in rows]
        self.peak_off = np.r_[0, np.cumsum([len(p) for p in self._peak_rows])]
        self.precursor_mz = np.array([mz for _, mz in rows])
        self.adduct_id = self.lib_id = self.domain_id = np.zeros(len(rows), dtype=np.int64)
        self.ce = np.zeros((len(rows), 4), dtype=np.float32)
        self.mol_id = np.asarray(mol_ids)

    def __len__(self):
        return len(self.mol_id)

    def peaks(self, row):
        peaks = self._peak_rows[row]
        return peaks, np.ones(len(peaks), dtype=np.float32)


@pytest.fixture
def slate():
    query = _Spectra([([50, 63, 90, 199], 200), ([80, 120], 200)], [9, 3])
    donors = _Spectra([([50, 90], 200), ([40, 80], 190)], [51, 32])
    packed = PackedSpectra.build(query)
    bags = pl.DataFrame({"bag_id": [7, 4, 8], "spectra": [[1, 0], [], [0]], "truth_formula": ["ignore"] * 3})
    candidates = pl.DataFrame({
        "bag_id": [7, 7, 8, 4], "row": [12, 3, 3, 10],
        "key": ["A" * 14, "B" * 14, "B" * 14, "C" * 14],
        "formula": ["CH4", "C2H6", "C2H6", "C3H8"], "is_true": [True, False, False, True],
    })
    drawings = pl.DataFrame({"row": [3, 10, 12], "smiles": ["CC", "CCC", "C"]})
    refs = pl.DataFrame({
        "mol_id": [32, 51], "smiles": ["CC", "C"], "formula": ["C2H6", "CH4"],
        "metric_key": ["B" * 14, "A" * 14],
    })
    donor_slate = pl.DataFrame({
        "bag_id": [7, 7, 4], "lib_row": [0, 1, 0], "key": ["A" * 14, "B" * 14, "A" * 14],
        "formula": ["CH4", "C2H6", "CH4"], "rank": [2, 1, 0], "exact_eligible": [True, False, False],
    })
    return bags, candidates, drawings, donor_slate, refs, packed, query, donors


def test_sidecar_uses_native_query_indices_and_independent_exact_donor(slate, tmp_path):
    side = build_sidecar(*slate)
    assert side.bag_ids.tolist() == [4, 7, 8]
    assert side.candidate_keys.tolist() == [[4, 10], [7, 3], [7, 12], [8, 3]]
    assert side.scan_keys.tolist() == [[7, 0], [7, 1], [8, 0]]
    assert side.scan_sizes.tolist() == [4, 2, 4]
    # The first donor has two measured shifted matches. The second has two
    # direct matches. Peak position 1 remains absent and does not renumber 2.
    rows = np.flatnonzero((side.peak_keys[:, 0] == 7) & (side.peak_keys[:, 1] == 0))
    assert side.peak_keys[rows, 2].tolist() == [0, 2]
    assert side.peak_valid[rows, :2].all()
    assert side.direct[rows, :2].tolist() == [[False, True], [False, True]]
    assert side.same_key[1:3].tolist() == [[False, False, False, False], [False, True, False, False]]
    assert side.pair[1, 0, 0] == 1 and side.pair[2, 1, 0] == 1
    assert side.pair[1, 1, 1 + ELEMENT_INDEX["C"]] == 1
    assert side.pair[2, 0, 1 + ELEMENT_INDEX["H"]] == -2
    assert not side.peak_valid[:, 2:].any() and not side.donor[[0, 2]].any()

    out = tmp_path / "sidecar"
    manifest = write_sidecar(out, side, {"synthetic": True})
    assert manifest["inputs"] == {"synthetic": True}
    assert manifest["format"] == "iso-rag-sidecar-v1" and "peak_width" not in manifest
    assert "donor_present.npy" not in manifest["outputs"]
    for field in fields(LibrarySidecar):
        array = getattr(side, field.name)
        if array is None:
            continue
        file = out / f"{field.name}.npy"
        assert receipt.file_digest(file) == manifest["outputs"][file.name]
        np.testing.assert_array_equal(np.load(file, mmap_mode="r"), array)
    with pytest.raises(FileExistsError):
        write_sidecar(out, side, {"synthetic": True})


def test_wide_sidecar_preserves_aligned_prefix_and_measures_tail(slate, tmp_path, monkeypatch):
    bags, candidates, drawings, donors, refs, packed, query, _ = slate
    library = _Spectra([([50, 90], 200), ([40, 80], 190), ([50, 80], 200), ([50, 90], 200),
                        ([40, 80], 190), ([23, 26], 200)], [51, 32, 32, 51, 32, 51])
    extra = pl.DataFrame({
        "bag_id": [7] * 4, "lib_row": [2, 3, 4, 5], "key": ["B" * 14, "A" * 14] * 2,
        "formula": ["C2H6", "CH4"] * 2, "rank": [3, 4, 5, 6], "exact_eligible": [False] * 4,
    }, schema=donors.schema)
    donors = pl.concat([donors, extra])
    args = bags, candidates, drawings, donors, refs, packed, query, library
    legacy = build_sidecar(*args)
    aligned = library_pack.align_prepared_reference
    alignment_calls = []

    def count_alignment(query, donor):
        alignment_calls.append(donor.ion.mz)
        return aligned(query, donor)

    monkeypatch.setattr(library_pack, "align_prepared_reference", count_alignment)
    wide = build_sidecar(*args, width=25, peak_width=4)
    assert len(alignment_calls) == 8
    for field in ("candidate_keys", "scan_keys", "scan_sizes", "peak_keys", "peak", "peak_valid", "direct"):
        np.testing.assert_array_equal(getattr(wide, field), getattr(legacy, field))
    for field in ("donor", "pair", "same_key"):
        np.testing.assert_array_equal(getattr(wide, field)[:, :4], getattr(legacy, field))
    np.testing.assert_array_equal(wide.donor[1, 4], legacy.donor[1, 0])
    np.testing.assert_array_equal(wide.pair[1:3, 4], legacy.pair[1:3, 0])
    assert wide.donor[1, 4, 3] == np.float32(0.1)
    assert wide.donor_present.dtype == np.bool_ and wide.donor_present.shape == (3, 25)
    assert wide.donor_present[1, :5].all() and wide.donor_present.sum() == 5
    assert not wide.donor[1, 5:].any() and not wide.same_key[:, 4:].any()

    manifest = write_sidecar(tmp_path / "wide", wide, {})
    assert manifest["format"] == "iso-rag-sidecar-v2" and manifest["width"] == 25 and manifest["peak_width"] == 4
    assert manifest["outputs"]["donor_present.npy"] == receipt.file_digest(tmp_path / "wide" / "donor_present.npy")
    denied = donors.with_columns(exact_eligible=pl.col("exact_eligible") | (pl.col("lib_row") == 4))
    with pytest.raises(ValueError, match="tail slots cannot authorize exact-key"):
        build_sidecar(bags, candidates, drawings, denied, refs, packed, query, library, width=25)


def test_empty_reference_slate_and_invalid_donor_binding(slate):
    bags, candidates, drawings, donors, refs, packed, query, library = slate
    side = build_sidecar(bags, candidates, drawings, donors.head(0), refs, packed, query, library)
    assert side.peak_keys.shape == (0, 3)
    assert not side.donor.any() and not side.pair.any() and not side.same_key.any()

    corrupted = donors.with_columns(key=pl.lit("Z" * 14))
    with pytest.raises(ValueError, match="physical library owner"):
        build_sidecar(bags, candidates, drawings, corrupted, refs, packed, query, library)
    wrong_pack = replace(packed, precursor_mz=packed.precursor_mz[::-1] + 1)
    with pytest.raises(ValueError, match="native packed scan metadata"):
        build_sidecar(bags, candidates, drawings, donors, refs, wrong_pack, query, library)

    different_slots = bags.with_columns(pl.when(pl.col("bag_id") == 8)
                                        .then(pl.lit([1, 0], dtype=pl.List(pl.Int64)))
                                        .otherwise(pl.col("spectra")).alias("spectra"))
    with pytest.raises(ValueError, match="different physical donor slots"):
        build_sidecar(different_slots, candidates, drawings, donors, refs, packed, query, library)


def test_candidate_empty_bag_keeps_denominator_without_requiring_packed_spectra(slate):
    bags, candidates, drawings, donors, refs, _, _, library = slate
    query = _Spectra([([50, 63, 90, 199], 200), ([80, 120], 200), ([64, 85, 120, 143], 200)], [9, 3, 16])
    packed = PackedSpectra.build(query, ids=np.array([0, 1]))
    baseline = build_sidecar(bags, candidates, drawings, donors, refs, packed, query, library)
    added = pl.DataFrame({"bag_id": [17], "spectra": [[2]], "truth_formula": ["ignore"]}, schema=bags.schema)
    full = pl.concat([bags, added])
    extra_donor = donors.filter(bag_id=4).with_columns(bag_id=pl.lit(17, dtype=donors.schema["bag_id"]))
    donors = pl.concat([donors, extra_donor])
    result = build_sidecar(full, candidates, drawings, donors, refs, packed, query, library)
    assert result.bag_ids.tolist() == [4, 7, 8, 17]
    np.testing.assert_array_equal(result.donor[:-1], baseline.donor)
    assert not result.donor[-1].any()
    for field in ("candidate_keys", "scan_keys", "scan_sizes", "peak_keys", "peak", "peak_valid", "direct",
                  "pair", "same_key"):
        np.testing.assert_array_equal(getattr(result, field), getattr(baseline, field))

    added_candidate = candidates.filter(bag_id=4).with_columns(bag_id=pl.lit(17, dtype=candidates.schema["bag_id"]))
    with pytest.raises(ValueError, match="a spectrum PackedSpectra did not keep"):
        build_sidecar(full, pl.concat([candidates, added_candidate]), drawings, donors, refs, packed, query, library)


def _persist_spectrum_store(store, path):
    path.mkdir()
    mz = np.concatenate(store._peak_rows)
    np.save(path / "mz.npy", mz)
    np.save(path / "intensity.npy", np.ones(len(mz), np.float32))
    np.save(path / "peak_off.npy", store.peak_off)
    np.save(path / "ce.npy", store.ce)
    (path / "adducts.txt").write_text("[M+H]+")
    pl.DataFrame({
        "mol_id": store.mol_id, "precursor_mz": store.precursor_mz, "adduct_id": store.adduct_id,
        "lib_id": store.lib_id, "domain_id": store.domain_id, "high_res": [True] * len(store),
    }).write_parquet(path / "meta.parquet")


@pytest.fixture
def signed_slate(slate, tmp_path):
    *frames, packed, query, library = slate
    manifest = {"format": FORMAT, "tables": {}, "stores": {}}
    for (role, (name, _)), frame in zip(TABLES.items(), frames, strict=True):
        table = tmp_path / name
        frame.write_parquet(table)
        manifest["tables"][role] = {"path": name, "digest": receipt.file_digest(table)}
    paths = {"packed": tmp_path / "native", "query_store": tmp_path / "query", "reference_store": tmp_path / "refs",
             "graph": tmp_path / "graph"}
    packed.save(paths["packed"])
    _persist_spectrum_store(query, paths["query_store"])
    _persist_spectrum_store(library, paths["reference_store"])
    paths["graph"].mkdir()
    graph = paths["graph"] / "packed.json"
    receipt.write(graph, {"rows_id": "ordered-graph-fixture"})
    for role, path in paths.items():
        names = {"packed": SPECTRA_INPUTS, "graph": ("packed.json",)}.get(role, STORE_FILES)
        manifest["stores"][role] = {"path": path.name, "files": {
            name: receipt.file_digest(path / name) for name in names
        }}
    spec = tmp_path / "input.json"
    receipt.write(spec, manifest)
    return spec, manifest, paths


def test_signed_cli_publishes_reader_compatible_native_binding(signed_slate, tmp_path, monkeypatch):
    spec, manifest, paths = signed_slate
    graph = paths["graph"] / "packed.json"
    receipt.write(graph, {"rows_id": ""})
    manifest["stores"]["graph"]["files"]["packed.json"] = receipt.file_digest(graph)
    receipt.write(spec, manifest)
    out = tmp_path / "sidecar"
    monkeypatch.setattr(sys, "argv", ["pack.py", "--input", str(spec), "--out", str(out)])
    with pytest.raises(ValueError, match="requires a nonempty rows_id"):
        main()
    receipt.write(graph, {"rows_id": "ordered-graph-fixture"})
    manifest["stores"]["graph"]["files"]["packed.json"] = receipt.file_digest(graph)
    receipt.write(spec, manifest)
    main()
    assert LibrarySidecar.open(out, tmp_path, paths["packed"], paths["graph"]).same_key.sum() == 1
    receipt.write(graph, {"rows_id": "other-graph-order"})
    with pytest.raises(ValueError, match="does not bind native input.*packed.json"):
        LibrarySidecar.open(out, tmp_path, paths["packed"], paths["graph"])
    receipt.write(graph, {"rows_id": "ordered-graph-fixture"})
    candidates = tmp_path / "lists_s3.parquet"
    pl.read_parquet(candidates).reverse().write_parquet(candidates)
    with pytest.raises(ValueError, match="signed manifest"):
        main()
    with pytest.raises(ValueError, match="does not bind native input"):
        LibrarySidecar.open(out, tmp_path, paths["packed"], paths["graph"])


def test_cli_uses_signed_donor_and_peak_widths(signed_slate, tmp_path, monkeypatch):
    spec, manifest, paths = signed_slate
    manifest.update(donor_width=16, peak_width=3)
    receipt.write(spec, manifest)
    out = tmp_path / "sidecar"
    monkeypatch.setattr(sys, "argv", ["pack.py", "--input", str(spec), "--out", str(out)])
    main()
    sidecar = LibrarySidecar.open(out, tmp_path, paths["packed"], paths["graph"])
    assert sidecar.donor.shape[:2] == (3, 16) and sidecar.peak.shape[1] == 3
    assert sidecar.donor_present.sum() == 2
    output = json.loads((out / "manifest.json").read_text())
    assert output["inputs"]["origin"] == receipt.file_digest(spec)


def test_shards_share_read_only_store_and_keep_blocked_fit_binding(signed_slate, tmp_path, monkeypatch):
    spec, manifest, paths = signed_slate
    blocked = tmp_path / "blocked-fit-bags.parquet"
    pl.DataFrame({"bag_id": [44]}).write_parquet(blocked)
    blocked_digest = receipt.file_digest(blocked)
    manifest["blocked_fit_bags"] = {"path": blocked.name, "digest": blocked_digest}
    receipt.write(spec, manifest)
    alias = tmp_path / "alias-refs"
    alias.symlink_to(paths["reference_store"], target_is_directory=True)
    manifest["stores"]["reference_store"]["path"] = alias.name
    other_spec = tmp_path / "other-input.json"
    receipt.write(other_spec, manifest)
    hashed, opened = [], []
    real_digest, real_open = receipt.file_digest, pack.SpectrumStore

    def digest(path):
        hashed.append(path)
        return real_digest(path)

    def open_store(path):
        opened.append(path)
        return real_open(path)

    monkeypatch.setattr(receipt, "file_digest", digest)
    monkeypatch.setattr(pack, "SpectrumStore", open_store)
    outputs = [tmp_path / f"shard-{i}" for i in range(4)]
    monkeypatch.setattr(sys, "argv", ["pack.py", "--input", str(spec), "--out", str(outputs[0]),
                                      "--input", str(other_spec), "--out", str(outputs[1])])
    main()
    assert opened == [paths["query_store"], paths["reference_store"]]
    assert hashed.count(paths["reference_store"] / "mz.npy") == 1 and hashed.count(blocked) == 1
    for out in outputs[:2]:
        sidecar, stamps = out / "same_key.npy", out / "manifest.json"
        assert np.load(sidecar).sum() == 1
        assert json.loads(stamps.read_text())["inputs"][blocked.name] == blocked_digest

    def publish_and_change(path, *args):
        result = write_sidecar(path, *args)
        (alias / "adducts.txt").write_text("[M-H]-")
        return result

    monkeypatch.setattr(pack, "write_sidecar", publish_and_change)
    monkeypatch.setattr(sys, "argv", ["pack.py", "--input", str(spec), "--out", str(outputs[2]),
                                      "--input", str(other_spec), "--out", str(outputs[3])])
    with pytest.raises(ValueError, match="signed manifest.*adducts.txt"):
        main()
    assert outputs[2].is_dir() and not outputs[3].exists()
