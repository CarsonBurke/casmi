import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.bench import refit_window_recall
from scripts.bench.refit_catalogue_inverse import (
    FEATURES,
    admission_check,
    compare_scores,
    cross_run_comparison,
    draw_rows,
    plan_parts,
    require_canary,
    review_admission,
    top_rows,
    verify_admission,
    verify_rows,
)
from scripts.bench.refit_inverse_scores import block_bounds, compact_block
from scripts.bench.refit_window_recall import count_interval
from scripts.bench.refit_window_sample import draw


def test_split_preserves_physical_rows_and_complete_bags():
    queries = pl.DataFrame({
        "pop": ["enveda", "enveda", "np"],
        "qid": [45, 46, 47],
        "f_start": [60, 150, 200],
        "f_reps": [3, 2, 1],
        "spectra": [[1, 2, 3], [4, 5], [6, 7]],
    })
    parts = plan_parts(queries, maximum=8, first_limit=5)
    assert [p["pairs"] for p in parts] == [3, 3, 7, 2]
    assert [p["start"] for p in parts] == [0, 1, 2, 5]
    assert [p["spans"] for p in parts] == [
        [[45, 60, 61]], [[45, 61, 62]], [[45, 62, 63], [46, 150, 152]], [[47, 200, 201]],
    ]
    scores = pl.DataFrame({"qid": [45, 46, 46], "isomer_row": [62, 150, 151]})
    verify_rows(scores, parts[2])
    with pytest.raises(ValueError, match="changed physical order"):
        verify_rows(scores.reverse(), parts[2])
    assert block_bounds(np.array([3, 3, 3, 2, 2]), max_candidates=4, max_pairs=5) == [
        (0, 1), (1, 2), (2, 4), (4, 5),
    ]


def test_compact_native_block_preserves_wire_inputs(monkeypatch):
    import torch

    from casmi.chem import PROTON
    from casmi.inverse import score
    from casmi.molgraph import GraphStore, encode

    for name, limit in {"MOL_CHUNK": 2, "GRAPH_ROWS": 2, "MOL_ENTRIES": 64}.items():
        monkeypatch.setattr(score, name, limit)
    records = [encode(smiles) for smiles in ("C", "CC", "CCO", "CN")]
    graph_store = GraphStore(np.concatenate(records), np.r_[0, np.cumsum([len(p) for p in records])])
    fp_store = score.FingerprintStore(np.arange(8, dtype=np.uint16), np.arange(8, dtype=np.uint8),
                                      np.array([0, 1, 1, 5, 8]))
    cands = pl.DataFrame({"formula": ["C2H6O", "CH4", "C2H6O", "CH5N", "C2H6"]})
    mapped = np.array([2, 3, 2, 0, 1]), np.array([2, 0, 2, 3, 1]), fp_store, graph_store
    spectra = [np.array([27.0, 35.0]), np.array([28.0]), np.array([29.0, 34.0])]
    native = score.JointBlocks(cands, np.array([1, 0, 0, 2, 1]), np.array([3, 1, 1, 3, 2]), spectra,
                               np.stack([score.ion_deltas(1, PROTON)] * 3), np.array([35.0, 40.0, 45.0]),
                               2, 2, 1, mapped=mapped)
    native.blocks = [(0, 1), (1, 5)]
    torch.testing.assert_close(compact_block(native, 1), native[1], rtol=0, atol=0)


def test_top64_has_stable_physical_ties_and_merges_split_candidates():
    a = pl.DataFrame({"qid": [4] * 64, "isomer_row": list(range(10, 74)), "joint_mean": [1.] * 64})
    b = pl.DataFrame({"qid": [4, 4, 4], "isomer_row": [2, 1, 0], "joint_mean": [1., float("nan"), 2.]})
    found = top_rows(pl.concat([top_rows(a.reverse()), top_rows(b)]))
    assert found["isomer_row"].to_list() == [0, 2, *range(10, 72)]


def test_canary_pins_weights_and_rejects_a_changed_rival_order(tmp_path):
    path = tmp_path / "manifest.json"
    checkpoint, runtime, plan = {"sha256": "checkpoint"}, {"sha256": "runtime"}, {"sha256": "plan"}
    exact = {"means_match": True, "maxima_exact": True, "support_equal": True, "each_query_supported": True,
             "top64_equal": True}
    gate = {"checkpoint": checkpoint, "runtime": runtime, "plan": plan, "comparisons": {"traced": exact, "warm-repeat": exact}}
    receipt.write(path, gate)
    assert require_canary(path, checkpoint, runtime, plan) == receipt.file_digest(path)
    with pytest.raises(ValueError, match="matched production canary"):
        require_canary(path, {"sha256": "other"}, runtime, plan)
    gate["comparisons"]["warm-repeat"] = exact | {"top64_equal": False}
    receipt.write(path, gate)
    with pytest.raises(ValueError, match="matched production canary"):
        require_canary(path, checkpoint, runtime, plan)


def test_mean_tolerance_preserves_exact_maxima_and_top64():
    reference = pl.DataFrame({"qid": [4, 4], "isomer_row": [0, 1], **{name: [1.0, 10.0] for name in FEATURES}})
    stable = reference.with_columns(pl.col("joint_mean") + 7.6e-6)
    result = compare_scores(stable, reference)
    assert result["means_match"] and result["maxima_exact"] and result["top64_equal"]
    assert result["changed_cells"] == 2
    wrong = stable.with_columns(pl.col("xe_max") + 1e-8)
    assert not compare_scores(wrong, reference)["maxima_exact"]


def test_admission_marks_drift_and_requires_signed_reference(tmp_path):
    archived = tmp_path / "reference"
    archived.mkdir()
    part = {"spans": [[4, 0, 2]], "start": 0, "stop": 2}
    stamps = {"pack": {}, "checkpoint": {"sha256": "checkpoint"}, "runtime": {"sha256": "runtime"},
              "scorer": {"sha256": "scorer"}, "plan": {}, "corpus_meta": {}, "part": part}
    rows = pl.DataFrame({"qid": [4, 4], "isomer_row": [0, 1], **{name: [1., 2.] for name in FEATURES}})
    old = archived / "inverse.parquet"
    rows.write_parquet(old)
    reference = archived / "manifest.json"
    receipt.write(reference, stamps | {"timing": {"pinned_inputs": False}, "outputs": {old.name: receipt.file_digest(old)}})
    fresh = tmp_path / "inverse.parquet"
    gate = tmp_path / "admission.json"
    for data, accepted in ((rows, True), (rows.with_columns(pl.col("inv_max") + .02), False)):
        data.write_parquet(fresh)
        result = admission_check(fresh, archived, stamps)
        assert result["passed"] is accepted
        receipt.write(gate, stamps | {"qualification": result})
        binding = {"path": str(gate), "manifest": receipt.file_digest(gate), "passed": accepted}
        assert verify_admission(binding, receipt.file_digest(reference), stamps["checkpoint"],
                                stamps["runtime"], stamps["scorer"]) is accepted
        receipt.write(gate, stamps | {"qualification": result, "outputs": {fresh.name: receipt.file_digest(fresh)}})
        binding["manifest"] = receipt.file_digest(gate)
        review = review_admission(binding, archived, receipt.file_digest(reference), stamps["checkpoint"],
                                  stamps["runtime"], stamps["scorer"])
        assert review["passed"] and review["strict"] is accepted


def test_cross_run_gate_allows_near_swaps_and_rejects_top64_entry():
    rows = pl.DataFrame({"qid": [4] * 65, "isomer_row": np.arange(65),
                         **{name: [1.] * 65 for name in FEATURES}})
    def bump(row):
        return rows.with_columns((pl.col("joint_mean") + (pl.col("isomer_row") == row).cast(pl.Float32) * .001)
                                 .alias("joint_mean"))

    result = cross_run_comparison(bump(1), rows)
    assert result["passed"] and result["changed_top64_positions"] == 2
    result = cross_run_comparison(bump(64), rows)
    assert not result["passed"] and not result["top64_membership_equal"]


def test_off_formula_sample_counts_only_window_representatives():
    reps = np.array([5, 20, 20])
    offsets = np.array([0, 5, 25, 45])
    first = np.array([100, 200, 400, 500])
    count, rows = draw(0, 3, 1, 77, offsets, reps, first)
    assert count == 25 and len(rows) == len(np.unique(rows)) == 3
    assert np.isin(rows, np.r_[100:105, 400:420]).all()
    assert np.array_equal(rows, draw(0, 3, 1, 77, offsets, reps, first)[1])
    assert draw(0, 1, 1, 77, offsets, reps, first)[0] == 5
    assert draw(1, 2, 1, 77, offsets, reps, first)[0] == 0


def test_sample_pack_uses_each_sparse_rows_own_formula():
    class Store:
        smiles_heap = np.empty(0, dtype=np.uint8)
        smiles_off = np.zeros(1, dtype=np.int64)
        ik14 = np.array([b"A", b"B", b"C", b"D"])

        def group_of(self, rows):
            return np.array([0, 1, 2, 2])[rows]

        def formula(self, group):
            return ["CH4", "C2H6", "C3H8"][group]

        def smiles(self, rows):
            return [("C", "CC", "CCC", "CCC")[row] for row in rows]

    q = pl.DataFrame({"qid": [9], "tgroup": [1]})
    sample = np.array([0, 3], dtype=np.uint32)
    part = {"spans": [[9, 0, 2]]}
    candidates = draw_rows(part, q, Store(), sample)
    verify_rows(candidates, part, sample)
    assert candidates["formula"].to_list() == ["CH4", "C3H8"]


def test_recall_interval_is_exact_at_census_and_matches_small_population_inversion():
    from scipy.stats import hypergeom

    n, m, x = np.array([0, 4, 10, 20]), np.array([0, 4, 4, 4]), np.array([0, 3, 1, 0])
    lows, highs = count_interval(x.astype(np.uint32), n, m, .025)
    assert lows[:2].tolist() == highs[:2].tolist() == [0, 3]
    for i in (2, 3):
        candidates = np.arange(x[i], n[i] - m[i] + x[i] + 1)
        use = ((hypergeom.sf(x[i] - 1, n[i], candidates, m[i]) >= .025)
               & (hypergeom.cdf(x[i], n[i], candidates, m[i]) >= .025))
        assert (lows[i], highs[i]) == (candidates[use][0], candidates[use][-1])


def test_window_recall_preserves_exact_formula_counts_and_raw_mass_misses(tmp_path, monkeypatch):
    queries = pl.DataFrame({
        "qid": [1, 2], "pop": ["enveda", "np"], "local": [0, 0], "cls": ["C2", "C2"],
        "truth_row": [9, 3], "truth_in_window": [True, False], "population": [6, 0], "sample_size": [2, 0],
        "truth_origins": [1, None],
    })
    truth = pl.DataFrame({"qid": [1, 1, 2], "isomer_row": [0, 9, 3],
                          **{head: [2.0, 1.0, 1.0] for head in refit_window_recall.HEADS}})
    sample = pl.DataFrame({"qid": [1, 1], "isomer_row": [15, 16],
                           **{head: [3.0, 0.0] for head in refit_window_recall.HEADS}})
    monkeypatch.setattr(refit_window_recall, "inputs", lambda _: (queries, truth.lazy(), sample.lazy(), {}))
    result = refit_window_recall.report(None, tmp_path)
    rows = pl.read_parquet(tmp_path / "per-query.parquet").filter(pl.col("head") == "joint_mean")
    assert rows["rank_estimate"].to_list() == [5.0, None]
    assert rows["status"].to_list() == ["ranked", "outside_mass_window"]
    assert len(result["recall"]) == 18 and result["rows"] == "catalogue_only"
