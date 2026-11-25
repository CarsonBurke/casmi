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


def test_neighbor_seal_and_native_qid_crosswalk_keep_panel_identity(tmp_path):
    from scripts.editsearch import c3_feedback_verify as verify

    data, ledger = tmp_path / "data", tmp_path / "ledger"
    c3, physical = data / C3, data / "corpus/spectra_store/meta.parquet"
    c3.mkdir(parents=True)
    physical.parent.mkdir(parents=True)
    ledger.mkdir()
    digest = receipt.file_digest
    pl.DataFrame({"mol_id": [0, 99]}).write_parquet(physical)
    clean_q = pl.DataFrame({"panel": ["clean_z"], "qid": [0], "pool": ["z_np"], "formula": ["C2H6"],
                            "spectra": [[0]]})
    clean_path, panels, c3_manifest = (c3 / name for name in ("queries.parquet", "panels.json", "manifest.json"))
    clean_q.write_parquet(clean_path)
    receipt.write(panels, {"inputs": {str(physical): digest(physical)}, "outputs": {"queries.parquet": digest(clean_path)}})
    receipt.write(c3_manifest, {"inputs": {str(panels): digest(panels)}, "outputs": {"queries.parquet": digest(clean_path)}})

    source = data / verify.W1_SOURCE
    source.parent.mkdir(parents=True)
    pl.DataFrame({"mol_id": [99], "spectra": [[1]]}).write_parquet(source)
    issue = data / verify.ISSUED / "queries.parquet"
    issue.parent.mkdir(parents=True)
    pl.DataFrame({"qid": [0], "w1_formula": ["C2H6"], "cls": ["C3"]}).write_parquet(issue)
    native = data / verify.W1_NATIVE / "eval.json"
    native.parent.mkdir(parents=True)
    bags = native.with_name("bags.parquet")
    pl.DataFrame({"qid": [0], "bag_id": [10], "spectra": [[1]]}).write_parquet(bags)
    receipt.write(native, {"inputs": {"spectrum_metadata": digest(physical), "source_queries": digest(source)},
                           "outputs": {"bags.parquet": digest(bags)}})
    impact = data / verify.NATIVE_W1_COPY / "manifest.json"
    impact.parent.mkdir(parents=True)
    flags = impact.with_name("w1-query-flags.parquet")
    pl.DataFrame({"qid": [0], "bag_id": [10], "exclude_from_strict_w1": [False]}).write_parquet(flags)
    receipt.write(impact, {"inputs": {"native_w1": digest(native), "w1_bags": digest(bags)},
                           "outputs": {flags.name: digest(flags)}})

    newest = data / verify.V3_COPY / "manifest.json"
    newest.parent.mkdir(parents=True)
    closure = newest.with_name("copy-closure.json")

    def audit_copy(qids):
        receipt.write(closure, {"inputs": {f"data/{verify.W1_SOURCE}": digest(source)},
                                "counts": {"w1_source_qids": qids}})
        receipt.write(newest, {"new_acquisition_components": digest(closure)})

    audit_copy([5])
    planned = data / verify.NEIGHBOR_SLATES / "slates.json"
    planned.parent.mkdir(parents=True)
    slate_q = planned.with_name("queries.parquet")
    w1_q = clean_q.with_columns(panel=pl.lit("w1"), pool=pl.lit("w1_c3"), spectra=pl.Series([[1]], dtype=pl.List(pl.Int64)))
    pl.concat([clean_q, w1_q]).write_parquet(slate_q)
    receipt.write(planned, {"inputs": {"c3": digest(c3_manifest)}, "outputs": {"queries.parquet": digest(slate_q)},
                            "config": {"format": "c3-neighbor-slates-v1", "w1": {
                                "denominator": {"np": 1}, "guard": {"w1_queries": digest(source)},
                                "issue_queries": digest(issue), "native": {
                                    "native_eval": digest(native), "native_bags": digest(bags),
                                    "copy_quarantine": digest(impact), "copy_flags": digest(flags),
                                }}}})
    candidates = ledger / "candidates.parquet"
    pl.DataFrame({"panel": ["clean_z", "w1"], "qid": [0, 0], "formula": ["C2H6"] * 2,
                  "mkey": ["A" * 14] * 2, "smiles": ["CC"] * 2, "ik14": ["same drawing"] * 2}).write_parquet(candidates)
    receipt.write(ledger / "draws.json", {"format": verify.NEIGHBOR_FORMAT, "inputs": {"slates": digest(planned)},
                                          "outputs": {"candidates.parquet": digest(candidates)}})
    drawings, queries, inputs = verify.neighbor_inputs(data, ledger)
    validate_drawings(drawings, queries)
    assert queries.select("panel", "qid", "mol_id", "spectra").rows() == [("clean_z", 0, 0, [0]), ("w1", 0, 99, [1])]
    crosswalk = queries.select(verify.BAG).sort(verify.BAG).with_row_index("native_qid")
    assert verify._native_qids(drawings, crosswalk)["qid"].to_list() == [0, 1]
    assert inputs["slates"] == planned and inputs["w1_v3_copy_closure"] == closure
    with pytest.raises(ValueError, match="one-to-one"):
        verify._native_qids(drawings, crosswalk.with_columns(native_qid=pl.lit(0)))
    audit_copy([0])
    with pytest.raises(ValueError, match="later V3 copy audit"):
        verify.neighbor_inputs(data, ledger)


def test_neighbor_copy_audit_requires_same_omni_terminal_fit(tmp_path):
    from scripts.editsearch import c3_feedback_verify as verify

    path = tmp_path / "copy.json"
    fit = {"sha256": "fit"}
    terminal = {"sha256": "terminal"}
    receipt.write(path, {"parent_fit": fit, "inputs": {
        f"data/{verify.CLEAN}/manifest.json": fit, f"runs/{verify.OMNI_RUN}/result.json": terminal}})
    meta = {"paths": {"w1_v3_copy_closure": str(path)}}
    verify._neighbor_model_binding(meta, {"omni_fit": fit, "omni_result": terminal})
    with pytest.raises(ValueError, match="different Omni-V2 fit or terminal"):
        verify._neighbor_model_binding(meta, {"omni_fit": fit, "omni_result": {"sha256": "stale"}})


def test_neighbor_reuse_requires_exact_panel_drawing_crosswalk_and_model(tmp_path):
    from scripts.editsearch import c3_feedback_verify as verify

    cache = tmp_path / "cache"
    cache.mkdir()
    digest = receipt.file_digest
    inputs = {key: tmp_path / f"{key}.json" for key in verify.NEIGHBOR_REUSE_INPUTS}
    for key, p in inputs.items():
        p.write_text(key)
    old = pl.DataFrame({"panel": ["clean_z", "w1"], "qid": [1, 1], "mkey": ["A" * 14] * 2,
                        "smiles": ["CC=CC"] * 2, "formula": ["C4H8"] * 2, "ik14": ["a", "a"]})
    old.write_parquet(cache / "candidates.parquet")
    old.with_columns(spectral=pl.Series([1., 9.]), explained=pl.lit(0.)).write_parquet(cache / "scores.parquet")
    crosswalk = tmp_path / "query-map.parquet"
    old.select(verify.BAG).with_row_index("native_qid").write_parquet(crosswalk)
    (cache / "query-map.parquet").write_bytes(crosswalk.read_bytes())
    model = {"omni": {"sha256": "checkpoint"}}
    reader = {"code.py": "reader"}
    raw = {"peaks.npy": [1, 2, 3]}
    proof = {"inputs": {key: digest(p) for key, p in inputs.items()} | model,
             "config": {"scope": "neighbor", "independent": True, "protocol": verify.NEIGHBOR_PROTOCOL,
                        "query_map": digest(crosswalk), "pair_budget": 3, "raw_spectra": raw, "reader": reader},
             "outputs": {p.name: digest(p) for p in cache.iterdir()}}
    receipt.write(cache / "scores.json", proof)
    rows = old.with_columns(pl.Series("ik14", ["new", "a"]), pl.Series("smiles", ["CC=CC", "C=C(C)C"]))
    matched, bound = verify.reusable(cache, rows, inputs, scope="neighbor", crosswalk=crosswalk)
    assert matched.select("panel", "spectral").rows() == [("clean_z", 1.)]
    assert bound["reused_query_map"] == cache / "query-map.parquet"
    staged = {"paths": {"reused": str(bound["reused"])}, "inputs": {"reused": digest(bound["reused"])},
              "config": {"scope": "neighbor"}, "outputs": {"query-map.parquet": digest(crosswalk)}}
    verify.verify_reuse(staged, model, raw, 3, reader)
    with pytest.raises(ValueError, match="different checkpoints"):
        verify.verify_reuse(staged, {"omni": {"sha256": "wrong"}}, raw, 3, reader)
    crosswalk.write_bytes(b"changed mapping")
    with pytest.raises(ValueError, match="another native query crosswalk"):
        verify.reusable(cache, rows, inputs, scope="neighbor", crosswalk=crosswalk)
    inputs["w1_bags"].write_text("changed bags")
    with pytest.raises(ValueError, match="another reader or query roster"):
        verify.reusable(cache, rows, inputs, scope="neighbor", crosswalk=crosswalk)
