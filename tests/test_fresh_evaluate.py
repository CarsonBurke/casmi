import hashlib
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.studies import fresh_evaluate as fresh


def receipt(path, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"complete": True, "bindings": {}, "outputs": {}, **metadata}))


def args(root, policy="m0_299", readout_policy="no_readout", mode="prepare"):
    return Namespace(root=root, policy=policy, readout_policy=readout_policy,
                     mode=mode, arm="treatment", protocol="full")


@pytest.fixture
def admitted():
    core = pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "ik14": ["new0", "new1"],
                         "smiles": ["C", "CC"], "formula": ["CH4", "C2H6"],
                         "mono": [16., 30.], "query_mass": [16., 30.]})
    ids = core.select(fresh.base.KEYS).with_columns(metric_key=pl.Series(["A" * 14, "B" * 14]))
    registered = ids.with_columns(is_true=pl.Series([True, False]))
    provenance = ids.with_columns(policy=pl.lit("m0_299"), scope=pl.lit("c3_all"),
                                  seed_rank=pl.Series([1, 20], dtype=pl.UInt32))
    return core, ids, registered, provenance


def test_actual_policy_provenance_survives_without_same_anchor_relabel(admitted):
    core, ids, registered, provenance = admitted
    result = fresh.fresh_provenance(registered, core, provenance.reverse(), ids, "m0_299")
    assert result["policy"].to_list() == ["m0_299", "m0_299"]
    assert result["seed_rank"].to_list() == [1, 20]
    for changed in (provenance.with_columns(policy=pl.lit("same_anchor299")),
                    provenance.with_columns(policy=pl.lit("m01_299")),
                    provenance.with_columns(scope=pl.lit("reach")),
                    provenance.with_columns(seed_rank=pl.lit(21, dtype=pl.UInt32))):
        with pytest.raises(ValueError, match="wrong actual policy"):
            fresh.fresh_provenance(registered, core, changed, ids, "m0_299")
    with pytest.raises(ValueError, match="dtypes"):
        fresh.fresh_provenance(registered, core, provenance.with_columns(pl.col("seed_rank").cast(pl.Float64)), ids, "m0_299")


def test_fresh_provenance_rejects_partial_identity_population_and_changed_metric(admitted):
    core, ids, registered, provenance = admitted
    with pytest.raises(ValueError, match="exactly cover"):
        fresh.fresh_provenance(registered.head(1), core, provenance, ids, "m0_299")
    with pytest.raises(ValueError, match="canonical identity"):
        fresh.fresh_provenance(registered, core, provenance.with_columns(metric_key=pl.lit("C" * 14)), ids, "m0_299")
    with pytest.raises(ValueError, match="null or duplicate"):
        fresh.fresh_provenance(registered, core, provenance.with_columns(metric_key=pl.lit(None, pl.String)), ids, "m0_299")


@pytest.fixture
def producer(tmp_path, monkeypatch):
    a = args(tmp_path)
    p = fresh.paths(a)
    generator, scorer, archive = tmp_path / "generator.py", tmp_path / "scorer.py", tmp_path / "archive.py"
    generator.write_text("reviewed generator")
    scorer.write_text("reviewed exact-CORE scorer")
    archive.write_text("unchanged archived helper")
    monkeypatch.setattr(fresh, "GENERATOR", generator)
    monkeypatch.setattr(fresh, "GENERATOR_HASH", fresh.base.file_hash(generator))
    monkeypatch.setattr(fresh, "SCORER", scorer)
    monkeypatch.setattr(fresh, "SCORER_HASH", fresh.base.file_hash(scorer))
    monkeypatch.setattr(fresh, "SCORER_ARCHIVE", archive)
    monkeypatch.setattr(fresh, "SCORER_ARCHIVE_HASH", fresh.base.file_hash(archive))
    p["admitted"].parent.mkdir(parents=True)
    for file in (p["admitted"], p["provenance"]):
        file.write_bytes(file.name.encode())
    manifest = {"protocol": {"version": "fresh-one-site-metric-before-budget-v1"},
                "queries": 1146, "task_bindings": {f"c3_all_{qid}": str(qid) for qid in range(1146)},
                "bindings": fresh.base.bindings((generator,))}
    p["manifest"].write_text(json.dumps(manifest))
    receipt(p["generation"], source_sha256=fresh.GENERATOR_HASH, queries=1146,
            bindings=fresh.base.bindings((p["manifest"],)), outputs=fresh.base.bindings((p["admitted"], p["provenance"])))
    p["score"].mkdir(parents=True)
    output = []
    for name in ("prepared_rows.parquet", "new_metric_ids.parquet", "old_metric_ids.parquet",
                 "new_rows_evidence.parquet", "provenance.parquet"):
        file = p["score"] / name
        file.write_bytes(name.encode())
        output.append(file)
    receipt(p["score"] / "evidence.json", policy="m0_299", rows=2, seed_k=20, mechanisms=["M0"],
            backfill=False, identity_rows_removed=0,
            producer_snapshot={"family_source_paths": {f: [str(scorer.resolve())]
                               for f in ("inverse", "forward", "analog", "environment")},
                               "source_bindings": fresh.base.bindings((scorer, archive)), "runtime": {}},
            cache_admission={f: {"cached": 0, "missing": 2, "old_exact_CORE_rows": 2,
                                 "reuse_allowed": False, "decision": "rescore_entire_family", "reasons": ["source changed"]}
                             for f in ("inverse", "forward", "analog", "environment")},
            bindings=fresh.base.bindings((scorer, archive, p["generation"], p["admitted"], p["provenance"])),
            outputs=fresh.base.bindings(output))
    monkeypatch.setattr(fresh.base, "query_table", lambda: pl.DataFrame({"qid": range(1146), "cls": ["C3"] * 1146}))
    return a, p


def test_finish_manifest_covers_zero_output_queries_and_exact_policy_source(producer):
    a, p = producer
    record, bound = fresh.producer_contract(a)
    assert record["rows"] == 2  # The other eligible queries may have no model rows.
    assert str(p["manifest"].resolve()) in bound
    record["mechanisms"] = ["M0", "M1"]
    (p["score"] / "evidence.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="mechanism/K"):
        fresh.producer_contract(a)


def test_finish_manifest_cannot_silently_remove_or_backfill_admission(producer):
    a, p = producer
    record = json.loads((p["score"] / "evidence.json").read_text())
    record["identity_rows_removed"] = 1
    (p["score"] / "evidence.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="identity population"):
        fresh.producer_contract(a)


def test_generation_population_cannot_drop_zero_output_queries(producer):
    a, p = producer
    manifest = json.loads(p["manifest"].read_text())
    manifest["task_bindings"].pop("c3_all_1145")
    p["manifest"].write_text(json.dumps(manifest))
    generation = json.loads(p["generation"].read_text())
    generation["bindings"] = fresh.base.bindings((p["manifest"],))
    p["generation"].write_text(json.dumps(generation))
    evidence = json.loads((p["score"] / "evidence.json").read_text())
    evidence["bindings"].update(fresh.base.bindings((p["generation"],)))
    (p["score"] / "evidence.json").write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="every eligible C3 query"):
        fresh.producer_contract(a)


def test_v2_requires_actual_producer_and_cold_family_after_drift(producer):
    a, p = producer
    path = p["score"] / "evidence.json"
    record = json.loads(path.read_text())
    snapshot, cache = fresh.producer_diagnostics(record)
    assert snapshot["source_bindings"][str(fresh.SCORER.resolve())] == fresh.SCORER_HASH
    assert cache["inverse"]["cached"] == 0 and cache["inverse"]["old_exact_CORE_rows"] == 2
    record["cache_admission"]["inverse"]["cached"] = 1
    record["cache_admission"]["inverse"]["missing"] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="entirely cold"):
        fresh.producer_contract(a)
    record["bindings"].pop(str(fresh.SCORER.resolve()))
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="reviewed exact-CORE policy publisher"):
        fresh.producer_contract(a)


@pytest.fixture
def control():
    return pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "ik14": ["old0", "old1"],
                         "fwd_readout": pl.Series([0., None], dtype=pl.Float32),
                         "inv_mean": pl.Series([.2, .3], dtype=pl.Float32)})


def test_control_reuse_requires_numeric_bits_and_immutable_prefix(control):
    fresh.exact_control_evidence(control, control.clone(), control, control.clone())
    sign_flip = control.with_columns(pl.when(pl.col("qid") == 0).then(pl.lit(-0., pl.Float32))
                                    .otherwise(pl.col("fwd_readout")).alias("fwd_readout"))
    assert control.equals(sign_flip)
    with pytest.raises(ValueError, match="floating-point bits"):
        fresh.exact_control_evidence(control, sign_flip, control, control)
    with pytest.raises(ValueError, match="expanded prefix"):
        fresh.exact_control_evidence(control, control, control, control.with_columns(inv_mean=pl.lit(.4, pl.Float32)))
    with pytest.raises(ValueError, match="exactly equivalent"):
        fresh.exact_control_evidence(control, control.reverse(), control, control)


def test_control_recipe_allows_only_output_path_changes():
    a = fresh.base.fit_command("control", "route_free", Path("one"), restored=False)
    b = fresh.base.fit_command("control", "route_free", Path("two"), restored=False)
    assert fresh.canonical_recipe(a) == fresh.canonical_recipe(b)
    b[b.index("--smooth") + 1] = "0.01"
    assert fresh.canonical_recipe(a) != fresh.canonical_recipe(b)
    assert fresh.canonical_recipe(a) != fresh.canonical_recipe(fresh.base.fit_command("control", "full", Path("one")))
    with pytest.raises(ValueError, match="frozen PoE entry"):
        fresh.canonical_recipe(["python", "-m", "different", "--smooth", ".03"])
    with pytest.raises(ValueError, match="unreviewed options"):
        fresh.canonical_recipe([*a, "--extra", "not_control.parquet"])


def test_fresh_output_aliases_cannot_overwrite_primary_or_another_policy(tmp_path, monkeypatch):
    root, main = tmp_path / "fresh", tmp_path / "main"
    main.mkdir()
    monkeypatch.setattr(fresh.base, "OUT", main)
    a = args(root)
    output = fresh.paths(a)["out"]
    output.parent.mkdir(parents=True)
    output.symlink_to(main, target_is_directory=True)
    with pytest.raises(ValueError, match="immutable primary"):
        fresh.isolated_output(a)
    output.unlink()
    other = root / "evaluation/m01_299/no_readout"
    other.mkdir(parents=True)
    output.symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError, match="physically distinct"):
        fresh.isolated_output(a)


def test_all_C3_readout_keeps_zero_weight_e180_and_global_LB_contribution():
    q = pl.DataFrame({"qid": [0, 1, 2, 3], "pool": ["pub", "pub", "pub", "e180"],
                      "cls": ["C1", "C2", "C3", "C3"], "wh": [.2, .41, .39, 0.], "nbin": ["x"] * 4})
    result = fresh.c3_readout(q, np.array([0., 0., .5, 1.]), np.zeros(4))
    assert result["n"] == 2 and result["positive_weight_queries"] == 1
    assert result["conditional_C3_MRR"]["headline"] == .5
    assert result["headline_contribution"]["delta"] == pytest.approx(.195)
    assert result["lb_mix_contribution_delta"] == pytest.approx(.095)
    assert result["conditional_C3_MRR"]["delta_ci90"] == [.5, .5]


@pytest.fixture
def reuse(tmp_path, control, monkeypatch):
    main = tmp_path / "main"
    main.mkdir()
    monkeypatch.setattr(fresh.base, "OUT", main)
    short = tmp_path / "short.parquet"
    control.write_parquet(short)
    monkeypatch.setattr(fresh.base, "SHORT", short)
    a = args(tmp_path / "fresh", mode="reuse-control")
    p = fresh.paths(a)
    p["out"].mkdir(parents=True)
    control.write_parquet(p["base"])
    (p["out"] / "query_support.parquet").write_text("bound query support")
    preparation = {"policy": a.policy, "conditional_producer_assay": True,
                   "restored_readout": False, "readout_inputs": [],
                   "bindings": fresh.base.bindings((short,)), "outputs": fresh.base.bindings((p["base"],)),
                   "model_shortlists": {"control": str(short.resolve()),
                                         "treatment": str((p["out"] / "expanded_short.parquet").resolve())}}
    preparation_path = p["out"] / "preparation.json"
    preparation_path.write_text(json.dumps(preparation))
    math = tmp_path / "math.py"
    math.write_text("exact shared mathematical implementation")
    monkeypatch.setattr(fresh, "math_sources", lambda: [math])
    q = pl.DataFrame({"qid": [0, 1], "wh": [.5, .5]})
    monkeypatch.setattr(fresh.base, "query_table", lambda: q)
    tag = fresh.base.fit_tag("control", "full", False)
    oof, model = main / f"{tag}_oof_0.03.npy", main / f"{tag}.json"
    np.save(oof, [.5, 0.])
    model.write_text(json.dumps({"source_fit": True}))
    source = {"arm": "control", "protocol": "full", "restored_readout": False, "nboot": 2000,
              "shortlist": str(short.resolve()), "command": fresh.base.fit_command("control", "full", main, short),
              "bindings": fresh.base.bindings((short, math)), "outputs": fresh.base.bindings((oof, model)),
              "elapsed_s": 300., "headline": .25, "delta": -.1}
    source_path = main / f"{tag}_paired.json"
    source_path.write_text(json.dumps(source))
    return a, p, source_path, oof, model, math


def test_control_OOF_reuse_is_bound_copy_without_a_fresh_fit(reuse):
    a, p, source_path, source_oof, source_model, _ = reuse
    unchanged = fresh.base.bindings((source_path, source_oof, source_model))
    fresh.reuse_control(a)
    target = p["out"] / source_path.name
    record = json.loads(target.read_text())
    assert record["execution"] == "exact control OOF reuse; no fresh fit"
    assert record["source_fit_elapsed_s"] == 300. and "elapsed_s" not in record
    assert record["source_control_receipt"] == str(source_path.resolve())
    assert record["evidence_prefix_recipe_source_protocol_verified"] is True
    target_oof = p["out"] / source_oof.name
    assert target_oof.read_bytes() == source_oof.read_bytes()
    assert target_oof.stat().st_ino != source_oof.stat().st_ino
    fresh.base.verify_bindings(unchanged)
    fresh.reuse_control(a)  # Idempotent, not a second fit or receipt replacement.


@pytest.mark.parametrize("fault", ["protocol", "recipe", "source", "prefix"])
def test_control_reuse_rejects_any_nonidentical_contract(reuse, fault):
    a, p, source_path, _, _, math = reuse
    if fault in ("protocol", "recipe"):
        record = json.loads(source_path.read_text())
        if fault == "protocol":
            record["protocol"] = "route_free"
        else:
            record["command"][record["command"].index("--smooth") + 1] = "0.01"
        source_path.write_text(json.dumps(record))
    elif fault == "source":
        math.write_text("changed implementation")
    else:
        table = pl.read_parquet(p["base"]).with_columns(inv_mean=pl.lit(.9, pl.Float32))
        table.write_parquet(p["base"])
        prep_path = p["out"] / "preparation.json"
        prep = json.loads(prep_path.read_text())
        prep["outputs"] = fresh.base.bindings((p["base"],))
        prep_path.write_text(json.dumps(prep))
    with pytest.raises(ValueError):
        fresh.reuse_control(a)
    assert not (p["out"] / source_path.name).exists()


def test_policy_preparation_keeps_full_denominator_and_actual_provenance(tmp_path, monkeypatch):
    a = args(tmp_path / "fresh")
    p = fresh.paths(a)
    p["admitted"].parent.mkdir(parents=True)
    p["score"].mkdir(parents=True)
    short = pl.DataFrame({
        "qid": pl.Series([0, 0, 1], dtype=pl.UInt32), "ik14": ["old0", "rival0", "truth1"],
        "smiles": ["C", "CC", "CCC"], "formula": ["A", "A", "B"],
        "mono": [100., 100., 200.], "query_mass": [100., 100., 200.], "generated": [False] * 3,
        "edit_kind": [None] * 3, "is_true": [False, False, True], "fwd_ll": [-1., -2., -3.],
        "fwd_explained": [.1, .2, .3], "fwd_readout": pl.Series([1., 2., 3.], dtype=pl.Float32),
        "inv_mean": pl.Series([.1, .2, .8], dtype=pl.Float32),
        "rank_score": [3., 2., 1.], "rank_score_non_np": [3., 2., 1.],
    }, schema_overrides={"edit_kind": pl.String})
    new = pl.DataFrame({
        "qid": pl.Series([0, 0], dtype=pl.UInt32), "ik14": ["new0", "new1"],
        "smiles": ["CO", "CN"], "formula": ["A", "A"], "mono": [100., 100.], "query_mass": [100., 100.],
        "generated": [True, True], "edit_kind": [None, None], "fwd_ll": [-.8, -.9], "fwd_explained": [.4, .3],
        "inv_mean": pl.Series([.3, .2], dtype=pl.Float32),
    }, schema_overrides={"edit_kind": pl.String})
    admitted = new.select(fresh.CORE)
    admitted.write_parquet(p["admitted"])
    new.write_parquet(p["score"] / "new_rows_evidence.parquet")
    admitted.write_parquet(p["score"] / "prepared_rows.parquet")
    ids = admitted.select(fresh.base.KEYS).with_columns(metric_key=pl.Series(["T" * 14, "F" * 14]))
    ids.write_parquet(p["score"] / "new_metric_ids.parquet")
    pl.DataFrame(schema={"qid": pl.UInt32, "ik14": pl.String, "metric_key": pl.String}).write_parquet(
        p["score"] / "old_metric_ids.parquet")
    provenance = ids.with_columns(scope=pl.lit("c3_all"), policy=pl.lit("m0_299"),
                                  seed_rank=pl.Series([1, 20], dtype=pl.UInt32))
    provenance.write_parquet(p["provenance"])
    provenance.write_parquet(p["score"] / "provenance.parquet")
    short_file = tmp_path / "short.parquet"
    short.write_parquet(short_file)
    monkeypatch.setattr(fresh.base, "SHORT", short_file)
    monkeypatch.setattr(fresh.base, "OUT", tmp_path / "main")
    monkeypatch.setattr(fresh, "ROOT", tmp_path)
    query_file = tmp_path / "data/splits/queries.parquet"
    query_file.parent.mkdir(parents=True)
    query_file.write_text("frozen truth registry input")
    q = pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "pool": ["pub", "pub"],
                      "cls": ["C3", "C2"], "wh": [.6, .4], "nbin": ["x", "x"]})
    query_meta, folds = tmp_path / "query_meta.parquet", tmp_path / "folds.parquet"
    q.write_parquet(query_meta)
    q.select("qid").with_columns(fold=pl.Series([0, 1])).write_parquet(folds)
    monkeypatch.setattr(fresh.base, "QUERIES", query_meta)
    monkeypatch.setattr(fresh.base, "FOLDS", folds)
    monkeypatch.setattr(fresh.base, "query_table", lambda: q.clone())
    monkeypatch.setattr(fresh, "read_queries", lambda path: q.clone())
    truth = q.select("qid", "pool", "cls").with_columns(
        truth_ik14=pl.Series(["new0", "truth1"]), truth_key=pl.Series(["T" * 14, "Q" * 14]))
    monkeypatch.setattr(fresh.base, "truth_registry", lambda table: truth.clone())
    core_hash = hashlib.sha256(new.select(fresh.CORE).sort(["qid", "ik14", "smiles"]).write_ndjson().encode()).hexdigest()
    monkeypatch.setattr(fresh, "producer_contract", lambda args: ({"rows": 2, "core_sha256": core_hash},
                        fresh.base.bindings((p["admitted"], p["provenance"]))))
    before = fresh.base.bindings((short_file, p["admitted"], p["provenance"]))
    fresh.prepare(a)
    preparation, _ = fresh.verified_preparation(a)
    expanded = pl.read_parquet(p["out"] / "expanded_short.parquet")
    labelled = pl.read_parquet(p["out"] / "new_candidate_labels.parquet")
    support = pl.read_parquet(p["out"] / "query_support.parquet")
    assert expanded.head(short.height).equals(short)
    assert expanded.tail(2)["is_true"].to_list() == [True, False]
    assert labelled["policy"].to_list() == ["m0_299", "m0_299"]
    assert labelled["seed_rank"].to_list() == [1, 20]
    assert support["qid"].to_list() == [0, 1]
    assert preparation["all_queries"]["newly_reached"] == 1
    assert "policy" not in expanded.columns and "metric_key" not in expanded.columns
    fresh.base.verify_bindings(before)
    a.readout_policy = "restored"
    restored_paths = fresh.paths(a)
    restored_paths["readout"].mkdir(parents=True)
    control = short.select("qid", "ik14", "fwd_readout").with_columns(
        pl.when(pl.col("qid") == 0).then(pl.col("fwd_readout") + .01)
        .otherwise(pl.col("fwd_readout")).cast(pl.Float32))
    treatment = expanded.select("qid", "ik14").with_columns(
        pl.Series("fwd_readout", [1.02, 2.02, 3., 4., 5.], dtype=pl.Float32))
    control_file, treatment_file = [restored_paths["readout"] / name
                                    for name in ("control_readout.parquet", "treatment_readout.parquet")]
    control.write_parquet(control_file)
    treatment.write_parquet(treatment_file)
    dump = restored_paths["readout"] / "dump.json"
    receipt(dump, bindings=fresh.base.bindings((p["admitted"],)))
    head = {"control_rows": 3, "treatment_rows": 5,
            "bindings": fresh.base.bindings((dump, fresh.READOUT)),
            "outputs": fresh.base.bindings((control_file, treatment_file))}
    (restored_paths["readout"] / "heads.json").write_text(json.dumps(head))
    monkeypatch.setattr(fresh.base, "validate_readout_receipt", lambda *args: head)
    fresh.prepare(a)
    restored, _ = fresh.verified_preparation(a)
    model_control = pl.read_parquet(restored["model_shortlists"]["control"])
    assert model_control.drop("fwd_readout").equals(short.drop("fwd_readout"))
    assert model_control.filter(pl.col("qid") == 1).equals(short.filter(pl.col("qid") == 1))
    saved = fresh.base.bindings((restored_paths["out"] / "expanded_readout_short.parquet",))
    wrong_policy = tmp_path / "wrong_policy.parquet"
    admitted.with_columns(smiles=pl.lit("wrong representation")).write_parquet(wrong_policy)
    receipt(dump, bindings=fresh.base.bindings((wrong_policy,)))
    head["bindings"].update(fresh.base.bindings((dump,)))
    (restored_paths["readout"] / "heads.json").write_text(json.dumps(head))
    with pytest.raises(ValueError, match="this policy's exact admitted CORE"):
        fresh.prepare(a)
    fresh.base.verify_bindings(saved)


def test_independent_endpoint_comparison_includes_C3_matched_and_frozen_CIs(tmp_path, monkeypatch):
    a = args(tmp_path / "fresh", mode="compare")
    q = pl.DataFrame({"qid": pl.Series([0, 1, 2], dtype=pl.UInt32), "pool": ["pub", "pub", "e180"],
                      "cls": ["C3", "C2", "C3"], "wh": [.4, .6, 0.], "nbin": ["x"] * 3})
    monkeypatch.setattr(fresh.base, "query_table", lambda: q.clone())
    references = tmp_path / "references"
    references.mkdir()
    monkeypatch.setattr(fresh.base, "BASE", references)
    for name in ("poe_v2_oof_0.03.npy", "abl_gen_oof_0.03.npy"):
        np.save(references / name, np.zeros(3))
    short = tmp_path / "short.parquet"
    short.write_text("frozen source shortlist")
    monkeypatch.setattr(fresh.base, "SHORT", short)
    monkeypatch.setattr(fresh.base, "OUT", tmp_path / "main")
    for policy, treatment in (("m0_299", np.array([.5, .5, 1.])), ("m01_299", np.array([.25, .5, 0.]))):
        specific = Namespace(**vars(a) | {"policy": policy})
        p = fresh.paths(specific)
        p["out"].mkdir(parents=True)
        model_paths = {"control": str(short.resolve()), "treatment": str((p["out"] / "expanded_short.parquet").resolve())}
        receipt(p["out"] / "preparation.json", policy=policy, conditional_producer_assay=True,
                restored_readout=False, readout_inputs=[], model_shortlists=model_paths)
        protocols = {}
        for protocol in ("full", "route_free"):
            for arm, rr in (("control", np.zeros(3)), ("treatment", treatment)):
                tag = fresh.base.fit_tag(arm, protocol, False)
                oof = p["out"] / f"{tag}_oof_0.03.npy"
                np.save(oof, rr)
                receipt(p["out"] / f"{tag}_paired.json", policy=policy, arm=arm, protocol=protocol,
                        restored_readout=False, shortlist=model_paths[arm], outputs=fresh.base.bindings((oof,)))
            protocols[protocol] = {"generator_increment": fresh.base.paired(q, treatment, np.zeros(3)),
                                   "treatment_vs_frozen": fresh.base.paired(q, treatment, np.zeros(3)), "cohorts": {}}
        receipt(p["out"] / "stage2_report.json", policy=policy, protocols=protocols)
    fresh.compare(a)
    result = json.loads((a.root / "evaluation/comparison_no_readout.json").read_text())
    for protocol in result["protocols"].values():
        assert protocol["m01_minus_m0"]["delta"] == pytest.approx(-.1)
        assert protocol["m01_minus_m0_all_C3"]["conditional_C3_MRR"]["delta"] == -.25
        assert protocol["policies"]["m0_299"]["all_C3_matched_increment"]["conditional_C3_MRR"]["delta"] == .5
        assert protocol["policies"]["m01_299"]["all_C3_matched_increment"]["conditional_C3_MRR"]["delta_ci90"] == [.25, .25]
        assert protocol["policies"]["m0_299"]["all_C3_vs_frozen"]["nboot"] == 2000
