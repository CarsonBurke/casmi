import polars as pl

from scripts.iso_unified import w1_recovery as recovery


def test_forward_policies_preserve_keys_order_and_cap(monkeypatch):
    monkeypatch.setattr(recovery, "K", 3)
    monkeypatch.setattr(recovery, "RESERVE", 2)
    monkeypatch.setattr(recovery, "EXPANSIONS", (1, 2, 3))
    rows = pl.DataFrame({
        "qid": [0] * 8 + [1] * 2,
        "ik14": ["a", "a2", "b", "c", "z2", "z1", "d", "e", "f", "g"],
        "mkey": ["A", "A", "B", "C", "Z", "Z", "D", "E", "F", "G"],
        "formula": ["CH4"] * 10,
        "fwd_ll": [1.0, 200.0, 2.0, 3.0, 6.0, 6.0, 6.0, float("inf"), 9.0, 8.0],
    })
    base = rows[[0, 2, 3, 8]].with_columns(nomination_rank=pl.Series([1, 2, 3, 1], dtype=pl.UInt32))
    arms = recovery.candidate_arms(rows, base, base)
    assert arms["reserve16"].filter(pl.col("qid") == 0)["ik14"].to_list() == ["a", "d", "z1"]
    assert arms["reserve16"].filter(pl.col("qid") == 1)["ik14"].to_list() == ["f", "g"]
    assert arms["append1"].filter(pl.col("qid") == 0)["ik14"].to_list() == ["a", "b", "c", "d"]
    assert arms["append3"].filter(pl.col("qid") == 0)["ik14"].to_list() == ["a", "b", "c", "d", "z1"]


def test_historical_pool_and_formula_witnesses_stay_separate(tmp_path):
    q = pl.DataFrame({"qid": [0, 1, 2], "truth_formula": ["CH4", "O2", "CH4"]})
    pool = pl.DataFrame({"qid": [0, 0, 1], "formula": ["CH4", "CH2", "O"], "is_true": [True, False, False],
                         "generated": [True, False, False], "guided": [False, False, False],
                         "in_library": [False, False, True], "in_pubchem": [False, True, False],
                         "in_coconut": [False] * 3, "in_lotus": [False] * 3})
    path = tmp_path / "pool.parquet"
    pool.write_parquet(path)
    out = recovery.raw_pool_witness(path, q).sort("qid")
    assert out["pool_truth_formula"].to_list() == [True, False, False]
    assert out["pool_hit"].to_list() == [True, False, False]
    assert out["pool_db_hit"].to_list() == [False, False, False]
    assert out["pool_gen_hit"].to_list() == [True, False, False]
    assert not out["pool_library_hit"].any()


def test_attribution_distinguishes_issued_formula_from_catalogue_hit():
    out = recovery.attribute(pl.DataFrame({
        "union128_hit": [True, False, False, False, False, False, False, False],
        "native_hit": [True, True, False, False, False, False, False, False],
        "pool_hit": [None, False, True, True, False, False, False, False],
        "native_formula": [True, False, True, False, True, True, False, False],
        "catalogue_drawings": [None, 0, 0, 3, 2, 1, 0, 0],
        "catalogue_same_formula": [None, False, False, True, True, False, False, False],
        "catalogue_checked": [None, True, True, True, True, True, True, False],
    }))
    assert out["loss_stage"].to_list() == [
        "retained", "nomination", "historical_pool_truth_under_issued_formula",
        "historical_pool_truth_formula_not_issued", "catalogue_same_formula_historical_pool_no_hit",
        "catalogue_other_formula_only", "isomer_store_absent_historical_pool_no_hit", "catalogue_unresolved",
    ]


def test_catalogue_checks_exact_key_after_skeleton_prefilter(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    import casmi.chem

    monkeypatch.setattr(casmi.chem, "skeletons", lambda *_: np.array([4, 4, 4, 0], dtype=np.uint64))

    class ToyStore:
        skel = np.array([1, 4, 4, 4], dtype=np.uint64)

        def __len__(self):
            return len(self.skel)

        def group(self, formula):
            return SimpleNamespace(index={"CH4": 1, "CH3": 2}[formula])

        def metric_keys(self, rows, workers):
            assert list(rows) == [1, 2, 3]
            return np.array(["Q", "A", "B"], dtype="S14")

        def group_of(self, rows):
            return np.array([2, 1, 2])

    q = pl.DataFrame({"qid": [0, 1, 2, 3], "truth_formula": ["CH4"] * 4, "truth_key": ["A", "B", "C", "D"],
                      "smiles": ["a", "b", "c", "d"]})
    out = recovery.catalogue_witness(q, ToyStore(), 1).sort("qid")
    assert out["catalogue_checked"].to_list() == [True, True, True, False]
    assert out["catalogue_same_formula"].to_list() == [True, False, False, False]
    assert out["catalogue_drawings"].to_list() == [1, 1, 0, 0]
