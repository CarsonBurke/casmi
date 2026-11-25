import numpy as np
import polars as pl
import pytest

from scripts.editsearch.c3_neural_portfolio import FIELDS, draw_plan, formulas_for, nominate
from scripts.editsearch.c3_neural_score import _rank, canonical_bags, reuse_bag_scores, writer_funnel
from scripts.editsearch.c3_neural_writer import (
    WIDTH,
    _block_binding,
    _read_block,
    decode_blocks,
    shared_requests,
    writer_candidates,
)


def test_shared_sampling_preserves_full_budgets_for_each_issued_menu():
    queries = pl.DataFrame({"qid": [1, 2, 3], "guard_formula": ["CH2", None, "CH2"], "spectra": [[1], [2], []]})
    fitted = pl.DataFrame({"qid": [1, 1, 2, 3], "formula": ["CH4", "CH2", "CH4", "CH4"],
                           "rank": [1, 2, 1, 1], "posterior": [.6, .3, .5, .8]})
    requests = shared_requests(draw_plan(formulas_for(queries, fitted), queries))
    assert requests.select("qid", "formula", "precursor", "fitted", "quanta", "offset").rows() == [
        (1, "CH2", 5, 2, 5, 0),
        (2, "CH4", 0, 5, 5, 5),
        (1, "CH4", 0, 3, 3, 10),
    ]


def test_decode_checkpoints_keep_global_waves_and_detect_tampered_payload(tmp_path):
    from casmi import receipt

    repeats = [5] * 18 + [1] * 3
    requests = pl.DataFrame({"quanta": repeats, "offset": np.cumsum(repeats) - repeats})
    first, second = decode_blocks(requests, 2)
    assert first[0] == ((0, 1), (0, 5), 5)
    assert first[-1] == ((14, 15), (70, 75), 5)
    assert second == [((16, 17), (80, 85), 5), ((18, 19), (90, 91), 1), ((20,), (92,), 1)]
    binding = _block_binding({"q_batch": 2}, 1, second)
    assert binding["span"] == [80, 93]
    payload = tmp_path / "draws.npz"
    np.savez(payload, ids=np.zeros((13, WIDTH, 6), np.uint8),
             score_cond=np.ones((13, WIDTH), np.float32), done=np.ones((13, WIDTH), bool))
    receipt.write(tmp_path / "block.json", {"config": binding, "outputs": {payload.name: receipt.file_digest(payload)}})
    assert _read_block(tmp_path, binding, 6)[2].all()
    with pytest.raises(ValueError, match="different schedule"):
        _read_block(tmp_path, binding | {"block": 0}, 6)
    payload.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="differs from its receipt"):
        _read_block(tmp_path, binding, 6)


def test_msg_preserves_variant_prefix_and_formulas_outside_k5():
    menu = pl.DataFrame({"qid": [1, 1, 1], "formula": ["CH2", "CH4", "CH2"],
                         "formula_rank": [1, 1, 2], "menu": ["precursor", "fitted", "fitted"]})
    catalogue = pl.DataFrame({"mkey": ["A", "B", "C"], "smiles": ["db-a", "db-b", "db-c"],
                              "formula": ["CH2", "CH4", "CH4"], "isomer_row": [1, 2, 3]})
    direct = pl.DataFrame([(1, "A", "CH2", "alias-a", "msg", .6), (1, "D", "CH2", "variant-d", "variant", .5),
                           (1, "D", "CH2", "alias-d", "msg", .1), (1, "E", "O2", "msg-e", "msg", .7)],
                          schema=[*FIELDS, "abs_ppm"], orient="row")
    issued = nominate(menu, catalogue, direct)
    assert issued.filter(arm="fitted").select("mkey").to_series().to_list() == ["B", "A", "C", "D"]
    assert issued.filter(arm="fitted_msg").select("mkey", "smiles").rows() == [
        ("B", "db-b"), ("A", "db-a"), ("C", "db-c"), ("D", "variant-d"), ("E", "msg-e"),
    ]


def test_writer_appends_by_frequency_and_uses_exact_keys():
    attempts = pl.DataFrame({"qid": [1] * 5, "lane": ["fitted"] * 5,
                             "mkey": ["A", "B", "B", "C", None],
                             "smiles": ["a", "b1", "b2", "c", None],
                             "ik14": ["a", "b1", "b2", "c", None], "formula": ["CH2"] * 5})
    add = writer_candidates(attempts, pl.DataFrame({"qid": [1], "mkey": ["A"]}))
    assert add.select("mkey", "ik14", "draws", "arm").rows() == [
        ("B", "b1", 2, "fitted_writer"), ("C", "c", 1, "fitted_writer"),
    ]


def test_comparative_reuse_requires_identical_candidate_order_and_query():
    bags = pl.DataFrame({"bag_id": [1, 2, 3, 4, 5], "qid": [10, 10, 10, 11, 12]})
    rows = pl.DataFrame({"bag_id": [1, 1, 2, 2, 3, 3, 4, 4],
                         "ik14": ["A", "B", "A", "B", "B", "A", "A", "B"]})
    assert canonical_bags(bags, rows)["native_bag_id"].to_list() == [1, 1, 3, 4, 5]


def test_ranks_give_no_credit_for_unscored_truth():
    rows = pl.DataFrame({"qid": [1, 1, 2, 2], "mkey": ["a", "b", "a", "b"],
                         "score": [2., 2., np.nan, 1.], "is_true": [True, False, True, False]})
    assert _rank(rows, "score")["rr"].to_list() == [.75, 0.]


def test_cached_comparative_scores_rebind_exact_bags_only():
    old = pl.DataFrame({"bag_id": [1, 1], "qid": [10, 10], "ik14": ["A", "B"], "rank": [1, 2],
                        "formula": ["CH2", "C2H4"], "row": [1, 2], "ok": [True, True]})
    new = pl.concat([old.with_columns(bag_id=pl.lit(7, pl.Int64)),
                     old.with_columns(bag_id=pl.lit(8, pl.Int64), rank=3 - pl.col("rank")),
                     old.with_columns(bag_id=pl.lit(9, pl.Int64), formula=pl.lit("CH2"))])
    scores = old.select("bag_id", "qid", "ik14").with_columns(score=pl.Series([.2, .5]))
    reused = reuse_bag_scores(new, old, scores)
    assert reused.rows() == [(7, 10, "A", .2), (7, 10, "B", .5)]


def test_mixed_writer_geometry_preserves_unpermuted_graph_prefix(tmp_path, monkeypatch):
    from shutil import copytree

    from casmi import disk
    from casmi.e2s.kgroups import records
    from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store, rows_id
    from casmi.molstore import MolStore, mol_cache
    from scripts.editsearch import c3_neural_score
    from scripts.iso_unified.pack_w1 import same_record

    before = tmp_path / "before"
    before.mkdir()
    (before / "spectra").mkdir()
    np.save(before / "raw_peaks.npy", np.array([3]))
    (before / "geometry.json").write_text("{}")
    queries = pl.DataFrame({"qid": [1, 2], "spectra": [[0], []]})
    queries.write_parquet(before / "queries.parquet")
    pl.DataFrame({"qid": [1], "ik14": ["A"], "row": [0], "ok": [True]}).write_parquet(before / "table.parquet")
    old = records(pl.Series(["CC"]), 1)["idx"][0]
    mols = MolStore(mol_cache())
    pack_store([(mols, old)], before / "packed", threads=1)
    assert rows_id(before / "packed") is None

    dest = tmp_path / "work" / "new"
    dest.mkdir(parents=True)
    monkeypatch.setattr(disk, "clone", copytree)
    monkeypatch.setattr(c3_neural_score, "grant", lambda: 1)
    monkeypatch.setattr(PackedSpectra, "load", lambda path: path.resolve())
    drawings = pl.DataFrame({"qid": [1, 1, 2], "ik14": ["A", "B", "A"], "smiles": ["CC", "CCC", "CC"]})
    table, spectra = c3_neural_score._extend_table(drawings, queries, before, dest)
    assert table.rows() == [(1, "A", 0, True), (1, "B", 1, True), (2, "A", 0, False)]
    assert spectra == (before / "spectra").resolve()
    assert same_record(PackedStore(before / "packed"), 0, PackedStore(dest / "packed"), 0)
    assert rows_id(dest / "packed")


def test_writer_funnel_attributes_formula_and_rank_losses_separately():
    population = pl.DataFrame({"qid": [1, 2, 3, 4], "pool": ["z_np"] * 4, "truth_formula": ["CH2"] * 4,
                               "guard_formula": ["CH2", None, "CH4", "CH2"],
                               "outside_direct": [True, True, True, False]})
    schedule = [(qid, lane, formula) for qid, lane, formula in (
        (1, "precursor", "CH2"), (1, "fitted", "CH2"), (2, "fitted", "CH2"),
        (3, "precursor", "CH4"), (3, "fitted", "CH2"), (4, "precursor", "CH2"), (4, "fitted", "CH2")
    ) for _ in range(250)]
    attempts = pl.DataFrame(schedule, schema=["qid", "lane", "formula_request"], orient="row")
    raw = pl.DataFrame({"qid": [1, 1, 2, 4], "lane": ["precursor", "fitted", "fitted", "fitted"],
                        "outside_direct": [True, True, True, False]})
    precursor = pl.DataFrame({"qid": [1, 2, 3, 4], "present": [False, False, False, True],
                              "truth_scored": [False, False, False, True], "issued25": [False, False, False, True]})
    fitted = pl.DataFrame({"qid": [1, 2, 3, 4], "present": [True, True, False, True],
                           "truth_scored": [True, True, False, True], "issued25": [False, True, False, True]})
    rows, summary = writer_funnel(population, attempts, raw, {"precursor_writer": precursor, "fitted_writer": fitted})
    stages = ["queries", "decoded_queries", "formula_issued", "generated", "nominated", "scored", "top25"]
    lookup = {(r["lane"], r["subset"]): [r[stage] for stage in stages] for r in summary}
    assert lookup["fitted", "all"] == [3, 3, 3, 2, 2, 2, 1]
    assert lookup["fitted", "paired"] == [2, 2, 2, 1, 1, 1, 0]
    assert lookup["fitted", "missing"] == [1, 1, 1, 1, 1, 1, 1]
    assert lookup["precursor", "all"] == [3, 2, 1, 1, 0, 0, 0]
    assert rows.height == 8
