import polars as pl
import pytest

from casmi import receipt
from scripts.iso_rag import fit_impact
from scripts.iso_rag.fit_impact import resolve_selection, resolve_w1


def _witness(panel, held, fit):
    return pl.DataFrame({
        "panel": [panel] * len(held), "held_row": held, "fit_row": fit,
        "cosine": [.995] * len(held), "evidence": ["contained"] * len(held),
    })


def test_w1_keeps_clean_denominator_and_source_only_exposure_separate():
    source = pl.DataFrame({
        "qid": [3, 4, 8], "mol_id": [1, 2, 3], "pool": ["pub", "pub", "np"], "cls": ["C1", "C2", "C3"],
        "key": [s * 14 for s in "ABC"], "spectra": [[10], [20], [30]],
    })
    native = source.drop("mol_id").rename({"key": "truth_key"}).with_columns(bag_id=pl.Series([0, 1, 2]))
    meta = pl.DataFrame({
        "spec_row": [10, 11, 20, 30, 12], "mol_id": [1, 1, 2, 3, 1], "spec_id": [30, 31, 40, 50, 32],
        "lib": ["massbank", "massbank", "gnps", "enveda-np-examples", "massbank_ext"],
        "adduct": ["[M+H]+"] * 5, "high_res": [True] * 5,
    })
    flags, resolved = resolve_w1(native, source, meta, _witness("w1", [10, 11, 20], [100, 100, 101]))
    assert flags["qid"].to_list() == [3, 4, 8]
    assert flags["source_acquisition_copy"].to_list() == [True, True, False]
    assert flags["scored_acquisition_copy"].to_list() == [True, True, False]
    assert flags["source_copy_scans"].to_list() == [2, 1, 0]
    assert flags["scored_copy_scans"].to_list() == [1, 1, 0]
    other, _ = resolve_w1(native, source, meta, _witness("w1", [11], [100]))
    assert other["exclude_from_strict_w1"].to_list() == [True, False, False]
    assert not other["scored_acquisition_copy"].any()
    assert set(resolved["held_role"]) == {"w1_scored", "w1_query_source"}
    with pytest.raises(ValueError, match="complete query-source"):
        resolve_w1(native, source, meta, _witness("w1", [12], [100]))
    with pytest.raises(ValueError, match="identity or acquisitions"):
        resolve_w1(native.with_columns(spectra=pl.Series([[9], [20], [30]])), source, meta,
                   _witness("w1", [10], [100]))


def test_selection_reserve_witness_requires_final_issued_lanes_to_exclude_it():
    metadata = pl.DataFrame({"spec_row": [10, 12], "mol_id": [4, 6], "spec_id": [200, 202], "lib": ["gnps", "mona"]})
    decisions = metadata.with_columns(fit_copy=pl.Series([True, False]), kept_for_lane=pl.Series([False, True]))
    roster = pl.DataFrame({"qid": [1], "lane": ["calibration"], "spectra": [[12]]})
    verified = resolve_selection(decisions, roster, metadata, _witness("selection", [10], [300]))
    assert verified["held_role"].to_list() == ["selection_reserve_quarantined"]
    assert verified["scored_acquisition"].to_list() == [False]
    with pytest.raises(ValueError, match="escaped scored-lane quarantine"):
        resolve_selection(decisions, roster.with_columns(spectra=pl.Series([[10, 12]])), metadata,
                          _witness("selection", [10], [300]))
    with pytest.raises(ValueError, match="native acquisition namespace"):
        resolve_selection(decisions.with_columns(spec_id=pl.Series([300, 202])), roster, metadata,
                          _witness("selection", [10], [300]))


def test_signed_post_replay_output_is_idempotent_and_detects_a_changed_payload(tmp_path, monkeypatch):
    data = tmp_path / "data"
    fit, selection, native, out = (tmp_path / name for name in ("fit", "selection", "native", "out"))

    def write(path, frame):
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)
        return receipt.file_digest(path)

    source = pl.DataFrame({"qid": [0], "mol_id": [1], "key": ["A" * 14], "pool": ["pub"], "cls": ["C1"],
                           "spectra": [[0]]})
    src = write(data / fit_impact.W1_SOURCE, source)
    metadata = pl.DataFrame({"mol_id": [1, 1, 9, 7, 8], "spec_id": [15, 19, 72, 37, 41],
                             "lib": ["mona", "mona", "gnps", "riken", "riken"],
                             "adduct": ["[M+H]+"] * 5, "high_res": [True] * 5})
    lib = write(data / fit_impact.LIBRARY_META, metadata)
    corpus = write(data / fit_impact.CORPUS_META, metadata)
    member = write(data / fit_impact.FIT_MEMBERS, pl.DataFrame({"mol_id": [9], "spectra": [[2]]}))
    bound_bags = source.drop("mol_id").rename({"key": "truth_key"}).with_columns(bag_id=pl.lit(0, pl.UInt32))
    bags = write(native / "bags.parquet", bound_bags)
    receipt.write(native / "eval.json", {"panel": "w1", "inputs": {"source_queries": src, "spectrum_metadata": corpus},
                                         "outputs": {"bags.parquet": bags}})

    names = ["scan-decisions.parquet", "roster.parquet"]
    decisions = pl.DataFrame({"spec_row": [3], "mol_id": [7], "spec_id": [37], "lib": ["riken"],
                              "fit_copy": [True], "kept_for_lane": [False]})
    roster = pl.DataFrame({"qid": [1], "lane": ["calibration"], "spectra": [[4]]})
    receipt.write(selection / "manifest.json", {
        "format": "iso-rag-selection-v1",
        "outputs": {name: write(selection / name, frame) for name, frame in zip(names, (decisions, roster), strict=True)},
    })
    witnesses = pl.concat([_witness("w1", [0, 1], [2, 2]), _witness("selection", [3], [2])])
    held = write(fit / "held-copy-witnesses.parquet", witnesses)
    blocked = write(fit / "blocked-fit-bags.parquet", pl.DataFrame({"bag_id": pl.Series([98], dtype=pl.UInt32)}))
    receipt.write(fit / "input.json", {
        "format": "iso-rag-input-v1", "lane": "fit", "outputs": {"held-copy-witnesses.parquet": held},
        "blocked_fit_bags": {"path": "blocked-fit-bags.parquet", "digest": blocked},
        "retrieval": {"blocked_fit_bags": 1}, "new_held_copy_exposures": [],
        "inputs": {"w1_queries": src, "fit_members": member},
        "stores": {"reference_store": {"files": {"meta.parquet": lib}},
                   "query_store": {"files": {"meta.parquet": corpus}}},
    })
    monkeypatch.setattr(fit_impact, "W1_BAGS", 1)
    report = fit_impact.run(data, fit, selection, native, out)
    assert report["counts"]["w1_source_copy_qids"] == [0]
    assert report["counts"]["w1_scored_copy_qids"] == [0]
    assert report["counts"]["selection_issued_witnesses"] == 0
    assert fit_impact.run(data, fit, selection, native, out) == report
    (out / "copy-witnesses.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="dependency changed"):
        fit_impact.run(data, fit, selection, native, out)
