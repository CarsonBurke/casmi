
import polars as pl

from casmi.absent.evolve import _build_wire
from casmi.chem import metric_key
from scripts.editsearch.c3_neighbor import _distance_job, _summarize
from scripts.editsearch.c3_neighbor_inputs import _rerank


def _seed(smiles, source, rank, formula):
    return {"panel": "clean_z", "qid": 1, "source": source, "rank": rank, "mkey": metric_key(smiles),
            "smiles": smiles, "formula": formula, "score": 0.5}


def test_structural_read_preserves_full_bag_denominator_and_comparators():
    truth = {"panel": "clean_z", "qid": 1, "pool": "z_np", "smiles": "Cc1ccccc1",
             "mkey": metric_key("Cc1ccccc1"), "formula": "C7H8"}
    seeds = [_seed("c1ccccc1", "db_spec2fp", 1, "C6H6"), _seed("CCN", "spectral", 1, "C2H7N")]
    pairs, witnesses, _ = _distance_job((truth, seeds, [_build_wire(seed["smiles"]) for seed in seeds], 1))
    assert len(pairs) == 2
    assert pairs[0]["edit_distance"] == 1
    assert pairs[1]["mcs_atoms"] < pairs[0]["mcs_atoms"]
    queries = pl.DataFrame([{"panel": "clean_z", "qid": qid, "pool": "z_np"} for qid in (1, 2)])
    report = _summarize(queries, pl.DataFrame(pairs), pl.DataFrame(witnesses))
    db, = [r for r in report["top_k"] if r["source"] == "db_spec2fp" and r["k"] == 4]
    assert db["queries"] == 2 and db["queries_with_neighbors"] == db["certified_one"] == 1
    paired, = [r for r in report["versus_spectral"] if r["k"] == 4 and r["source"] == "db_spec2fp"]
    assert paired["both"] == 1 and paired["edit_only_lane"] == 1
    assert paired["mcs_gap_lo"] == paired["mcs_gap_hi"] > 0


def test_seed_dedup_preserves_first_active_order_per_metric_key():
    prefix = _seed("C[C@H](O)CC", "spectral", 1, "C4H10O")
    mirror = _seed("C[C@@H](O)CC", "spectral", 2, "C4H10O")
    distinct = _seed("CC(C)CO", "spectral", 3, "C4H10O")
    rows = _rerank(pl.DataFrame([distinct, mirror, prefix]))
    assert rows.select("rank", "smiles").rows() == [(1, prefix["smiles"]), (2, distinct["smiles"])]
