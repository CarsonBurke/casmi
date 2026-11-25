import json
import sys

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.iso_unfreeze import held
from scripts.iso_unfreeze.held import (
    ARMS,
    FIT_STEPS,
    _cap_full,
    _clean_keys,
    _final_fit_contract,
    _fit_contract,
    _h1_same_formula,
    _label_clean_aliases,
    _projection,
    _publish,
    _w1_copy_flags,
    query_rr,
    shard,
)


def test_acquisition_effect_pairs_ranks_by_query():
    right = pl.DataFrame({"qid": [1, 2, 3], "frozen_ll_weighted": [.25, .5, 1.],
                          "unfrozen_ll_weighted": [.75, .5, 1.]})
    perm = pl.DataFrame({"qid": [3, 2, 1], "frozen_ll_weighted": [.25, .25, .25],
                         "unfrozen_ll_weighted": [.5, .25, .25]})
    groups = {"all": pl.lit(True), "first": pl.col("qid") == 1}
    result = held._acquisition_effect(right, perm, groups)
    key = "unfrozen_ll_weighted-frozen_ll_weighted"
    assert result["all"]["paired_95"][key][0] == pytest.approx(1 / 12)
    assert result["first"]["paired_95"][key] == [.5, .5, .5]
    with pytest.raises(ValueError, match="changed query membership"):
        held._acquisition_effect(right, perm.head(2), groups)


def test_layout_cli_binds_prepared_input_and_output(tmp_path, monkeypatch):
    seen = []
    prepared, out = tmp_path / "sealed", tmp_path / "layout.json"
    monkeypatch.setattr(sys, "argv", ["held", "layout", "--prepared", str(prepared), "--out", str(out)])
    monkeypatch.setattr(held, "layout", lambda source, target, units: seen.append((source, target, units)))
    held.main()
    assert seen == [(prepared, out, 1)]


def test_projection_matches_native_drawing_and_geometry(tmp_path):
    native = pl.DataFrame({"qid": [1, 1], "ik14": ["one", "two"], "row": [4, 5],
                           "formula": ["CO", "CO"], "ok": [True, True]})
    native.write_parquet(tmp_path / "table.parquet")
    slate = pl.DataFrame({"qid": [1], "ik14": ["two"], "row": [5],
                          "formula": ["CO"], "mkey": ["AAAAAAAAAAAAAA"]})
    projected = _projection(tmp_path, slate)
    assert projected.select(slate.columns).equals(slate)
    with pytest.raises(ValueError, match="metadata changed"):
        _projection(tmp_path, slate.with_columns(row=pl.lit(8)))
    with pytest.raises(ValueError, match="missing"):
        _projection(tmp_path, slate.with_columns(ik14=pl.lit("absent")))


def test_w1_containment_flags_match_exact_query_identities(tmp_path):
    queries = pl.DataFrame({"qid": [2, 3], "pool": ["pub", "pub"], "cls": ["C2", "C3"],
                            "metric_key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"]})
    flags_path = tmp_path / "w1-query-flags.parquet"
    flags = queries.rename({"metric_key": "truth_key"}).with_columns(
        exclude_from_strict_w1=pl.Series([True, False]),
    )
    flags.write_parquet(flags_path)
    receipt.write(tmp_path / "manifest.json", {
        "outputs": {flags_path.name: receipt.file_digest(flags_path)},
        "counts": {"w1_source_copy_qids": [2]},
    })
    signed, path = _w1_copy_flags(queries.reverse(), tmp_path)
    assert path == flags_path and signed.filter("exclude_from_strict_w1")["qid"].to_list() == [2]
    with pytest.raises(ValueError, match="different signed query roster"):
        _w1_copy_flags(queries.with_columns(metric_key=pl.lit("CCCCCCCCCCCCCC")), tmp_path)


def test_h1_primary_rank_excludes_other_formulas():
    rows = pl.DataFrame({"qid": [1, 1, 2], "formula": ["CO", "CO2", "CO"],
                         "ik14": ["a", "b", "c"], "mkey": ["a", "b", "c"],
                         "is_true": [True, False, True], "frozen": [.1, .2, .3], "unfrozen": [.3, .2, .1]})
    queries = pl.DataFrame({"qid": [1, 2], "formula": ["CO", "CO"]})
    same = query_rr(queries, _h1_same_formula(rows, queries), ARMS)
    full = query_rr(queries, rows, ARMS)
    assert same["frozen"].to_list() == [1.0, 1.0]
    assert full["frozen"].to_list() == [.5, 1.0]


def test_clean_z_resolves_shared_exact_frontier_and_keeps_missing_queries():
    target, rival = "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"
    queries = pl.DataFrame({"qid": [1, 2], "metric_key": [target, "CCCCCCCCCCCCCC"]})
    rows = pl.DataFrame({"qid": [1] * 4, "ik14": ["truth", "alias", "rival", "below"],
                         "mkey": [target, None, None, None], "isomer_row": [-1, 10, 20, 30],
                         "is_true": [True, False, False, False],
                         "frozen": [.3, .5, .5, .1], "unfrozen": [.4, .1, .6, .2]})

    class Store:
        def metric_keys(self, selected, workers):
            assert selected.tolist() == [10, 20]
            return np.asarray([target, rival], dtype="S14")

    keyed = _clean_keys(rows, queries, Store())
    assert keyed["is_true"].to_list() == [True, True, False, False]
    rr = query_rr(queries, keyed, ARMS).sort("qid")
    assert rr["frozen"].to_list() == [0.75, 0.0]
    assert rr["unfrozen"].to_list() == [0.5, 0.0]
    assert rr["truth_present"].to_list() == [True, False]


def test_clean_z_cap_does_not_force_the_inserted_truth_and_labels_natural_aliases():
    target = "AAAAAAAAAAAAAA"
    rows = pl.DataFrame({"qid": [1] * 4, "ik14": ["truth", "alias", "rival", "invalid"],
                         "mkey": [target, None, None, None], "isomer_row": [-1, 0, 1, 2],
                         "ok": [True, True, True, False], "is_true": [True, False, False, False]})
    proposal = rows.select("qid", "ik14", score=pl.Series([.25, .5, .75, 1.]))
    kept, selected = _cap_full(rows, proposal, limit=2)
    assert selected["ik14"].to_list() == ["rival", "alias"]

    class Store:
        skel = np.asarray([11, 10, 11], dtype=np.uint64)

        def metric_keys(self, selected, workers):
            assert selected.tolist() == [0]
            return np.asarray([target], dtype="S14")

    truth = pl.DataFrame({"qid": [1], "metric_key": [target], "skeleton": pl.Series([11], dtype=pl.UInt64)})
    labels = _label_clean_aliases(kept, truth, Store())
    assert labels.filter("is_true")["ik14"].to_list() == ["alias"]


def test_fit_contract_only_ignores_the_registered_backbone_treatment():
    keep = {"epochs": 3, "seed": 0}

    def checkpoint(mode, scale, steps):
        return {"step": steps, "model_config": {"d_model": 256},
                "train_config": {"unfreeze_backbone_mode": mode},
                "fit_binding": {"plan": {"strict_inputs": {"roster": "fingerprint"}},
                                "config": keep | {"unfreeze_backbone_mode": mode, "backbone_lr_scale": scale}}}

    control = _fit_contract(checkpoint("none", .15, 90))
    treatment = _fit_contract(checkpoint("top-gnn", .20, 90))
    unequal_budget = _fit_contract(checkpoint("top-gnn", .20, 91))
    assert control[0] == "none" and treatment[0] == "top-gnn"
    assert control[1] == treatment[1] != unequal_budget[1]
    with pytest.raises(ValueError, match="strict Stage 3"):
        _fit_contract({"fit_binding": {"plan": {}}})

    final = checkpoint("top-gnn", .15, FIT_STEPS) | {"val": {"val_ce": .3}}
    assert _final_fit_contract(final)[1]["step"] == FIT_STEPS
    for invalid in (final | {"step": FIT_STEPS - 1}, final | {"val": None}):
        with pytest.raises(ValueError, match="requires the final"):
            _final_fit_contract(invalid)


def test_sharding_preserves_whole_query_membership_and_balances_acquisitions(tmp_path):
    native, old, new = (tmp_path / name for name in ("native", "sealed", "sharded"))
    (native / "packed").mkdir(parents=True)
    (native / "packed/packed.json").write_text("{}")
    (native / "build.json").write_text("{}")
    old.mkdir()
    queries = pl.DataFrame({"qid": list(range(7)), "spectra": [list(range(n)) for n in (8, 7, 5, 3, 2, 1, 4)]})
    queries.write_parquet(native / "queries.parquet")
    queries.write_parquet(old / "queries.parquet")
    rows = pl.DataFrame({"qid": [qid for qid in range(6) for _ in range(2)],
                         "ik14": [f"row-{i}" for i in range(12)], "mkey": ["AAAAAAAAAAAAAA"] * 12,
                         "formula": ["CO"] * 12, "is_true": [False, True] * 6,
                         "ok": [True] * 12, "row": list(range(12))})
    proposal = rows.select("qid", "ik14", score=pl.col("row").cast(pl.Float64))
    part = _publish(old, "w1", native, rows, proposal, "union-topk")
    original = {"config": {"panel": "w1", "parts": {"w1": part}, "queries": receipt.file_digest(old / "queries.parquet")},
                "inputs": {"backbone": {"sha256": "fixture"}, "w1_copy_flags": {"sha256": "fixture"}}}
    receipt.write(old / "manifest.json", original)

    shard(old, new, target=4)
    manifest = json.loads((new / "manifest.json").read_text())
    parts = manifest["config"]["parts"]
    assert sorted(p["instances"] for p in parts.values()) == [16, 18, 18]
    assert manifest["inputs"]["backbone"] == original["inputs"]["backbone"]
    assert pl.read_parquet(new / "queries.parquet").equals(queries)
    seen = set()
    projected = []
    for name, binding in parts.items():
        assert binding["rows"] == 4 and binding["shard_of"] == "w1"
        path = new / name
        qids = set(pl.read_parquet(path / "queries.parquet")["qid"])
        assert qids.isdisjoint(seen)
        seen.update(qids)
        assert (path / "packed").resolve() == native / "packed"
        assert all(receipt.file_digest(path / f) == digest for f, digest in binding["files"].items())
        projected.append(pl.read_parquet(path / "proposal.parquet"))
    assert seen == set(range(6))
    assert pl.concat(projected).sort("qid", "ik14").equals(proposal.sort("qid", "ik14"))
    assert pl.read_parquet(old / "w1/table.parquet").height == 12
