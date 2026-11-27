import numpy as np
import polars as pl
import pytest

from scripts.compset_align.read import _rhos
from scripts.tta_cal.read import ARMS, NATIVE, bind_replay, panel_metrics, promotion_gates


def test_replay_requires_unchanged_physical_rows_and_native_values():
    archive = pl.DataFrame({
        "panel": ["h1-k128", "h1-k128"], "bag_id": [12, 12], "qid": [1, 1],
        "row": [3, 5], "ik14": ["a", "b"], "scan_count": [2, 2], NATIVE: [-400., -399.],
    })
    replay = archive.with_columns(*(pl.col(NATIVE).alias(arm) for arm in ARMS)).reverse()
    joined, stats = bind_replay(archive, replay, "h1-k128")
    assert joined["archived"].to_list() == [-400., -399.]
    assert stats["candidate_scan_instances"] == 4
    assert stats["native_bitwise_equal_rows"] == 2

    with pytest.raises(ValueError, match="physical scan roster"):
        bind_replay(archive, replay.with_columns(scan_count=pl.lit(3)), "h1-k128")
    with pytest.raises(ValueError, match="native replay score parity"):
        bind_replay(archive, replay.with_columns(pl.col(NATIVE) + 1.), "h1-k128")
    with pytest.raises(ValueError, match="nonfinite"):
        bind_replay(archive, replay.with_columns(ce_ll=pl.lit(float("nan"))), "h1-k128")


def test_panel_reduces_drawings_and_keeps_absent_truth():
    queries = pl.DataFrame({"qid": [2, 1], "pool": ["h1", "h1"], "family": ["b", "a"]})
    rows = pl.DataFrame({
        "qid": [1, 1, 1, 2], "ik14": ["aa", "ab", "b", "c"],
        "key": ["a", "a", "b", "c"], "is_true": [True, True, False, False],
        "archived": [0., 1., 1., 1.], NATIVE: [0., 1., 1., 1.],
        "constant_ll": [0., 1., 1., 1.], "ce_ll": [0., 2., 1., 1.], "tta_ll": [0., 0., 1., 1.],
    })
    metrics, per = panel_metrics(rows, queries, "h1-k128")
    assert per["qid"].to_list() == [1, 2]
    assert per["archived"].to_list() == [.75, 0.]
    assert per["ce_ll"].to_list() == [1., 0.]
    assert metrics["all"]["queries"] == 2
    assert metrics["all"]["scored_truth_queries"]["tta_ll"] == 1
    assert metrics["all"]["mrr_at_25_expected_ties"]["archived"] == .375
    assert metrics["all"]["delta_vs_constant"]["ce_ll"]["delta"] == .125


def test_rho_uses_common_normalized_keys_and_rejects_constant_queries():
    queries = pl.DataFrame({"qid": [1, 2]})
    right = pl.DataFrame({
        "qid": [1, 1, 1, 1, 2, 2], "ik14": list("abcdef"),
        "key": ["q", "q", "r", "u", "s", "t"], "ce_ll": [0., 2., 1., 5., 1., 1.],
    })
    swap = pl.DataFrame({
        "qid": [1, 1, 1, 2, 2], "ik14": list("ghijk"),
        "key": ["q", "r", "v", "s", "t"], "ce_ll": [2., 3., 9., 2., 1.],
    })
    report, by_query = _rhos(right, swap, ("ce_ll",), queries)
    assert report["ce_ll"]["common_finite_keys"] == 4
    assert report["ce_ll"]["usable_queries"] == 1
    assert report["ce_ll"]["median_rho"] == pytest.approx(-1.)
    assert np.isnan(by_query["ce_ll"][1])


def test_gates_can_fail_on_different_safety_slices():
    def deltas(**arms):
        return {"delta_vs_archive": {arm: {"delta": value} for arm, value in arms.items()}}

    panels = {
        "h1-k128": {"all": deltas(constant_ll=.001, ce_ll=.002, tta_ll=.003)},
        "w1-disjoint": {
            "all": deltas(constant_ll=0., ce_ll=0., tta_ll=0.),
            "e180": deltas(constant_ll=-.002, ce_ll=-.0021, tta_ll=.001),
        },
        "np500-table_perm": {"all": {"mrr_at_25_expected_ties": {
            "constant_ll": .100, "ce_ll": .099, "tta_ll": .099,
        }}},
    }
    correlations = {arm: {"median_rho": value} for arm, value in zip(ARMS, (.25, .20, None), strict=True)}
    gates = promotion_gates(panels, correlations)
    assert all(gates["constant_ll"].values())
    assert not gates["ce_ll"]["w1_e180_delta_ge_minus_0p002"]
    assert not gates["tta_ll"]["np500_median_rho_le_0p25"]


def test_h1_only_receipt_leaves_full_gate_unread(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import scripts.tta_cal.read as reader

    scores, out = tmp_path / "scores", tmp_path / "read"
    scores.mkdir()
    (scores / "scores.json").write_text('{"panels":{"h1-k128":{}}}')
    rows = pl.DataFrame({
        "qid": [1], "ik14": ["a"], "key": ["a"], "is_true": [True], "archived": [1.],
        NATIVE: [1.], **{arm: [1.] for arm in ARMS},
    })
    panel = SimpleNamespace(
        name="h1-k128", queries=pl.DataFrame({"qid": [1], "pool": ["h1"], "family": ["f"]}),
    )
    monkeypatch.setattr(reader, "forward_fit", lambda data: ({}, []))
    monkeypatch.setattr(reader, "lanes", lambda data, names: iter([panel]) if names == {"h1-k128"} else iter([]))
    monkeypatch.setattr(reader, "_open_lane", lambda *args: (rows, {}, [], None))
    config = reader.read(tmp_path, scores, out, h1_only=True)["config"]
    assert config["gates"] is None
    assert config["gate_status"] == "H1 only, full gate not evaluated"
    assert pl.read_parquet(out / "query_rr.parquet")["ce_ll"].to_list() == [1.]
    assert not (out / "np500_query_rho.parquet").exists()
