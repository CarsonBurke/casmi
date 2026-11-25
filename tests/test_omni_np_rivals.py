"""Focused tests for the projected Omni rival audit."""

import numpy as np
import polars as pl
import pytest

from casmi.e2s.kgroups import NEAREST, NP_KIND, REACH_DB, REACH_GEN, UNIFORM
from casmi.omni.data import MINED
from scripts.omni_np.rivals import admit_producers, nominate, resolve_pool, truth_projection


def _key(letter):
    return letter * 14


def test_pool_uses_drawn_key_and_rejects_ancestry_and_aliases():
    pool = pl.DataFrame({
        "row": [0, 1, 3, 3, 2, 4, 5],
        "key": [_key("X"), _key("Y"), _key("C"), _key("D"), _key("E"), _key("F"), _key("G")],
        "src": ["list", "list", "uniform", "near", "list", "near", "near"],
        "owner": [1, 2, -1, -1, 8, -1, -1],
        "krow": [0, 1, -1, -1, 2, -1, -1],
        "prow": [-1, -1, 3, 0, -1, 1, 2],
        "smiles": ["A", "B", "C", "D", "E", "F", ""],
    })
    packed = pl.DataFrame({"row": [0, 1, 2], "metric_key": [_key("A"), _key("B"), _key("E")], "smiles": ["A", "B", "E"]})
    candidate, report = resolve_pool(pool, packed, pl.Series([_key("A")]), np.array([8]), 3, 6)
    assert candidate["metric_key"].to_list() == [_key("B"), _key("F")]
    assert report == {"bad_packed_aliases": 1, "unresolved_rows": 1, "held_owner_rows": 1, "held_key_rows": 1}
    with pytest.raises(ValueError, match="packed drawing"):
        resolve_pool(pool, packed.with_columns(pl.lit("").alias("smiles")), pl.Series([_key("A")]),
                     np.array([8]), 3, 6)
    with pytest.raises(ValueError, match="catalogue provenance"):
        wrong_owner = pool.with_columns(owner=pl.when(pl.col("src") == "near").then(1).otherwise(pl.col("owner")))
        resolve_pool(wrong_owner, packed, pl.Series([_key("A")]), np.array([8]), 3, 6)


def test_legacy_reach_and_edit_routes_are_excluded_even_with_a_database_drawing():
    pool = pl.DataFrame({
        "row": list(range(9)),
        "src": ["list", "list", "list", "near", "edit", "list", "list", "list", "near"],
        "kind": [NEAREST, NP_KIND, UNIFORM, MINED, REACH_GEN, REACH_DB, REACH_GEN, NP_KIND, MINED],
        "drawn": [False, False, False, False, True, False, True, True, None],
    })
    kept, counts = admit_producers(pool)
    assert kept["row"].to_list() == [0, 1, 2, 3]
    assert counts == {
        "rejected_legacy_edit_rows": 1,
        "rejected_legacy_reach_db_rows": 1,
        "rejected_legacy_reach_generated_rows": 1,
        "rejected_other_unverified_producer_rows": 2,
    }


def test_rival_quotas_dedup_then_apply_near_ancestry():
    rows = pl.DataFrame({
        "group": [1] * 7,
        "row": [1, 2, 3, 4, 5, 6, 7],
        "owner": [-1, 10, 10, 10, -1, -1, -1],
        "kind": [MINED, NEAREST, NEAREST, NEAREST, MINED, MINED, MINED],
        "src": ["near", "list", "list", "list", "uniform", "measured", "uniform"],
        "metric_key": list(map(_key, ["A", "B", "B", "D", "E", "F", "G"])),
        "np_member": [False, True, True, False, False, False, False],
        "measured": [False, False, False, False, False, True, False],
        "cached": [False, False, True, False, False, False, False],
    })
    picked = nominate(rows, limit=5)
    assert picked["row"].to_list() == [3, 6, 1, 4, 5]
    assert picked["near"].to_list() == [10, -1, -1, -1, -1]
    assert picked["logw"].to_list() == [0.] * 5


def test_truth_projection_keeps_s2_sentinel_and_drops_nonfit_truths():
    candidates = pl.DataFrame({
        "group": [0, 0, 1, 2, 2],
        "owner": [1, 2, 3, 4, 5],
        "row": [11, 12, 13, 14, 15],
        "kind": [0, 1, 0, 0, 0],
        "key": list(map(_key, "ABCDE")),
        "drawn": [False] * 5,
    })
    packed = pl.DataFrame({"row": [11, 12, 13, 14, 15], "metric_key": list(map(_key, "FBGDE"))})
    active = pl.DataFrame({"group": [0, 2], "mol_id": [1, 5], "list_row": [11, 15],
                           "metric_key": list(map(_key, "FE"))})
    projected = truth_projection(candidates, packed, active, np.array([1]), pl.Series([_key("G")]))
    assert projected["key"].to_list() == list(map(_key, "FGE"))
    assert projected["kind"].to_list() == [0, 0, 0]
    with pytest.raises(ValueError, match="audited exact"):
        truth_projection(candidates, packed, active.with_columns(metric_key=pl.lit(_key("H"))),
                         np.array([1]), pl.Series([_key("G")]))


def test_build_writes_guarded_group_and_list_inputs(tmp_path, monkeypatch):
    from casmi import receipt
    from scripts.omni_np import rivals

    data = tmp_path / "data"
    fit = tmp_path / "fit"
    out = tmp_path / "out"
    fit.mkdir()
    out.mkdir()

    def parquet(path, values):
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(values).write_parquet(path)

    def array(path, values):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, values, allow_pickle=False)

    keys = list(map(_key, "ABCDEH"))
    groups, pool = data / rivals.GROUPS, data / rivals.SUPPORT
    corpus = data / rivals.AUDIT / "corrected_corpus_metric_keys.parquet"
    parquet(corpus, {"mol_id": list(range(6)), "metric_key": keys})
    parquet(data / "corpus/structures.parquet", {"mol_id": list(range(6)), "mass": [44.] * 6})
    array(data / "e2s/isomers/anchors/own.npy", np.array([0, -1, -1, -1, -1, -1]))
    array(data / "e2s/isomers/flags.npy", np.array([rivals.COCONUT, 0]))
    members = {
        "mol_id": list(range(6)), "group": [0, 0, 1, 1, 2, 0], "formula": ["C3H8"] * 6,
        "e180": [False] * 6, "row": list(range(6)), "list_row": list(range(6)),
        "spectra": [[0], [1], [2], [3], [], []],
    }
    parquet(fit / "members.parquet", members)
    parquet(fit / "blocked-keys.parquet", {"metric_key": [_key("E"), _key("H")]})
    array(fit / "blocked-owners.npy", np.array([4, 5]))
    receipt.write(fit / "manifest.json", {"outputs": {p.name: receipt.file_digest(p) for p in fit.iterdir()}})
    parquet(groups / "members.parquet", members)
    parquet(groups / "smiles.parquet", {"row": list(range(6)), "smiles": list("ABCDEH")})
    parquet(groups / "cands.parquet", {
        "group": members["group"], "owner": members["mol_id"], "row": members["row"],
        "kind": [0] * 6, "key": keys, "drawn": [False] * 6,
    })
    parquet(data / rivals.SEL / "s2.parquet", {"group": [2]})
    array(pool / "order.npy", np.arange(8))
    receipt.write(pool / "store.json", {"base_records": 6, "records": 8, "rows_id": "fixture"})
    parquet(pool / "pool.parquet", {
        "group": [0, 0, 0, 0, 0, 1], "row": [6, 7, 5, 1, 2, 6],
        "kind": [MINED, REACH_GEN, NEAREST, REACH_DB, NEAREST, MINED], "key": list(map(_key, "FGHBCF")),
        "src": ["near", "edit", "list", "list", "list", "near"], "owner": [-1, 1, 5, 0, 0, -1],
        "krow": [-1, -1, 5, 1, 2, -1], "prow": [1, -1, -1, -1, -1, 1], "smiles": list("FGHBCF"),
        "featurised": [True] * 6, "drawn": [False, True, False, False, False, False],
    })
    parquet(data / rivals.OLD_S2, {"group": [0], "row": [6]})
    palette = data / rivals.NP_PALETTE
    parquet(palette / "np-catalogue.parquet", {"metric_key": [_key("F")]})
    receipt.write(palette / "manifest.json", {"outputs": {
        "np-catalogue.parquet": receipt.file_digest(palette / "np-catalogue.parquet"),
    }})
    scaffold_path, _ = rivals.PANELS[rivals.SERIES].scaffolds[0]
    parquet(data / "bench" / scaffold_path.relative_to(rivals.BENCH), {"scaffold": ["held"]})
    monkeypatch.setattr(rivals, "rows_id", lambda _: "fixture")
    monkeypatch.setattr(rivals, "bound", lambda path, _: path)
    monkeypatch.setattr(rivals, "packed_keys", lambda _: pl.DataFrame({"row": range(6), "packed_key": keys}))
    monkeypatch.setattr(rivals, "half_core_holds", lambda *_: (pl.Series([], dtype=pl.String), 0, []))
    monkeypatch.setattr(rivals, "cached_values", lambda _, sm, compute, schema, *a, **k: pl.DataFrame({
        "smiles": sm, "parsed_scaffold": [""] * len(sm), "parsed_hill": ["C3H8"] * len(sm),
    }, schema={"smiles": pl.String, **schema}))
    monkeypatch.setattr(rivals, "metric_keys", lambda smiles, _: np.array([_key(s) for s in smiles], dtype="S14"))
    report, _ = rivals.build(data, fit, out, workers=1, limit=3)
    assert report["packed_rows"] == "fixture"
    assert report["held_owner_rows"] == 1
    assert report["rejected_legacy_edit_rows"] == 1
    assert report["rejected_legacy_reach_db_rows"] == 1
    assert report["rejected_held_group_pooled_near_rows"] == 1
    assert not any(report["overlap"].values())
    assert report["selected_groups"] == 2
    assert report["exact_appended_drawings_verified"] == 1
    lists = pl.read_parquet(out / "lists.parquet")
    assert lists["np_member"].sum() == 2
    assert lists["measured"].sum() == 4
    assert lists.filter(pl.col("near_proxy")).select("group", "row", "near").rows() == [(0, 2, 0), (1, 6, -1)]
    assert pl.read_parquet(out / "cands.parquet")["row"].to_list() == list(range(5))


    # Reuse a previous drawing only where the revised role and its exact target formula still agree.
    prior = (lists.select("group", "row", metric_key=pl.col("key"))
             .with_columns(formula=pl.when(pl.col("row") == 3).then(pl.lit("C4H10")).otherwise(pl.lit("C3H8"))))
    parquet(fit / "donor-members.parquet", members)
    parquet(fit / "blocked-keys.parquet", {"metric_key": [_key("E"), _key("H"), _key("F")]})
    receipt.write(fit / "manifest.json", {"outputs": {
        p.name: receipt.file_digest(p) for p in fit.iterdir() if p.suffix != ".json"}})
    parquet(data / rivals.SCAN_META, {"mol_id": [0, 1, 2, 3], "lib": ["public"] * 4})
    revised = tmp_path / "expanded"
    revised.mkdir()
    expanded, _ = rivals.build(data, fit, revised, workers=1, limit=4, prior=prior)
    assert not any(expanded["overlap"].values())
    assert expanded["prior_certified_rows"] == 3
    assert expanded["previous_group_rows_restored"] == 3
    assert expanded["candidate_drawings_cut_audited"] == 0
    assert expanded["candidate_drawings_scaffold_audited"] == 1
    assert expanded["candidate_width_max"] == 4
    assert expanded["full_context_groups"] == 2
    expanded_keys = pl.read_parquet(revised / "lists.parquet")["key"]
    assert (expanded_keys == _key("F")).sum() == 0

    parquet(data / rivals.SCAN_META, {"mol_id": [0, 1, 2, 3], "lib": ["enveda-180"] + ["public"] * 3})
    with pytest.raises(ValueError, match="mixes public"):
        rivals.build(data, fit, revised, workers=1, limit=4, prior=prior)
