import polars as pl
import pytest

from casmi import receipt
from scripts.editsearch.c3_feedback_verify import (
    C3,
    CYCLE,
    PROTOCOL,
    SCHEDULE,
    check_fresh,
    exact_scores,
    held_inputs,
    reusable,
    rewards,
    validate_drawings,
)


def test_admit_only_copy_closed_final_pointwise_ema():
    fit, closure, archive = {"sha256": "fit"}, {"sha256": "closure"}, {"sha256": "archive"}
    fresh = {"schedule_steps": SCHEDULE, "cycle_steps": CYCLE, "fit_binding": fit,
             "new_acquisition_components": closure, "archive": archive}
    result = fresh | {"status": "done", "step": SCHEDULE, "slice": [6418, SCHEDULE]}
    state = {"weights": "ema", "step": SCHEDULE, "fit_binding": fit, "fresh": fresh,
             "config": {"arm": "full", "init": "", "readout_list": False}, "omni": {"readout_list": False}}
    check_fresh(state, fresh, result, fit, closure, archive)
    for bad in (result | {"status": "paused"}, result | {"retracted": True}, result | {"archive": {}}):
        with pytest.raises(ValueError, match="unretracted final EMA"):
            check_fresh(state, fresh, bad, fit, closure, archive)
    for bad in (state | {"step": 6418}, state | {"omni": {"readout_list": True}},
                state | {"config": state["config"] | {"init": "historical.pt"}}):
        with pytest.raises(ValueError, match="unretracted final EMA"):
            check_fresh(bad, fresh, result, fit, closure, archive)


def test_exact_drawing_reuse_accepts_new_id_only_for_same_physical_drawing(tmp_path):
    old = pl.DataFrame({"panel": ["clean_z"] * 2, "qid": [3, 3], "mkey": ["A" * 14] * 2,
                        "formula": ["C4H8"] * 2, "ik14": ["a", "b"], "smiles": ["CC=CC", "C=C(C)C"]})
    q = pl.DataFrame({"panel": ["clean_z"], "qid": [3], "formula": ["C4H8"]})
    validate_drawings(old, q)
    inputs = {k: tmp_path / f"{k}.json" for k in ("queries", "c3")}
    for p in inputs.values():
        p.write_text("{}")
    old.write_parquet(tmp_path / "candidates.parquet")
    old.with_columns(spectral=1.0, explained=0.4).write_parquet(tmp_path / "scores.parquet")
    stamp = {"inputs": {k: receipt.file_digest(p) for k, p in inputs.items()},
             "config": {"scope": "held", "independent": True, "protocol": PROTOCOL},
             "outputs": {f.name: receipt.file_digest(f) for f in tmp_path.glob("*.parquet")}}
    receipt.write(tmp_path / "scores.json", stamp)
    rows = old.with_columns(pl.Series("ik14", ["new-a", "b"]), pl.Series("smiles", ["CC=CC", "C=CCC"]))
    selected, _ = reusable(tmp_path, rows, inputs)
    assert selected["smiles"].to_list() == ["CC=CC"]
    with pytest.raises(ValueError, match="exact verifier drawing union"):
        exact_scores(rows, selected)
    with pytest.raises(ValueError, match="query formula"):
        validate_drawings(rows.with_columns(formula=pl.lit("C5H8")), q)
    inputs["queries"].write_text("[]")
    with pytest.raises(ValueError, match="another reader or query roster"):
        reusable(tmp_path, rows, inputs)


def test_fit_preference_reward_uses_finite_joint_query_ranks_and_preserves_keys():
    scores = pl.DataFrame({"panel": ["fit"] * 5, "qid": [1, 1, 1, 1, 2], "row": [8, 9, 10, 11, 8],
                           "mkey": ["A", "B", "C", "D", "E"], "spectral": [0.0, 3.0, 3.0, 999., 1.0],
                           "explained": [0.8, 0.2, 0.5, None, 0.1]})
    out = rewards(scores)
    assert out.select("qid", "row", "metric_key").rows() == [(1, 8, "A"), (1, 9, "B"), (1, 10, "C"), (2, 8, "E")]
    expected = [.75 / 3 + .25, .75 * 2.5 / 3 + .25 / 3, .75 * 2.5 / 3 + .25 * 2 / 3, 1.0]
    assert out["reward"].to_list() == pytest.approx(expected)


def test_held_c3_qid_is_proved_against_physical_corpus_owner(tmp_path):
    data, ledger = tmp_path / "data", tmp_path / "ledger"
    c3, physical = data / C3, data / "corpus/spectra_store/meta.parquet"
    c3.mkdir(parents=True)
    physical.parent.mkdir(parents=True)
    ledger.mkdir()
    queries, panels, manifest = (c3 / name for name in ("queries.parquet", "panels.json", "manifest.json"))
    pl.DataFrame({"qid": [88], "panel": ["clean_z"], "pool": ["z_np"], "formula": ["C4H8"],
                  "spectra": [[0, 1]]}).write_parquet(queries)
    candidates = ledger / "candidates.parquet"
    pl.DataFrame({"qid": [88], "panel": ["clean_z"], "formula": ["C4H8"], "mkey": ["A" * 14],
                  "smiles": ["CC=CC"], "ik14": ["opaque"]}).write_parquet(candidates)

    def seal(owners):
        pl.DataFrame({"mol_id": owners}).write_parquet(physical)
        q_digest = receipt.file_digest(queries)
        receipt.write(panels, {"inputs": {str(physical): receipt.file_digest(physical)}, "outputs": {queries.name: q_digest}})
        receipt.write(manifest, {"inputs": {str(panels): receipt.file_digest(panels)}, "outputs": {queries.name: q_digest}})
        receipt.write(ledger / "draws.json", {"inputs": {"queries": q_digest, "c3": receipt.file_digest(manifest)},
                      "outputs": {candidates.name: receipt.file_digest(candidates)}, "config": {"pools": ["z_np"]}})

    seal([88, 88])
    rows, bags, _ = held_inputs(data, ledger)
    assert bags.select("qid", "mol_id").row(0) == (88, 88)
    assert rows["ik14"].to_list() == ["opaque"]
    seal([88, 99])
    with pytest.raises(ValueError, match="crosses a measured owner"):
        held_inputs(data, ledger)
