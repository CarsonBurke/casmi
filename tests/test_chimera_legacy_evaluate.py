import json
from argparse import Namespace

import numpy as np
import polars as pl
import pytest

from casmi.studies import chimera_legacy_evaluate as legacy


def write_receipt(path, **metadata):
    path.write_text(json.dumps({"complete": True, "bindings": {}, "outputs": {}, **metadata}))


@pytest.fixture
def proof(tmp_path, monkeypatch):
    adapter, comparator, shortlist = [tmp_path / name for name in ("adapter.py", "f9.py", "short.parquet")]
    for path in (adapter, comparator, shortlist):
        path.write_text(path.name)
    monkeypatch.setattr(legacy, "ADAPTER", adapter)
    monkeypatch.setattr(legacy, "COMPARATOR", comparator)
    monkeypatch.setattr(legacy, "FROZEN", legacy.evaluator.bindings((adapter, comparator)))
    monkeypatch.setattr(legacy.evaluator, "SHORT", shortlist)
    original = tmp_path / "original"
    original.mkdir()
    ref = pl.DataFrame({"qid": np.repeat(np.arange(24, dtype=np.uint32), 4),
                        "ik14": [f"old{i}" for i in range(96)], "smiles": ["C"] * 96, "sd_q": [1.] * 96})
    ref.write_parquet(original / "reference.parquet")
    original_preparation = original / "prepare.json"
    write_receipt(original_preparation, limits=legacy.LIMITS,
                  outputs=legacy.evaluator.bindings((original / "reference.parquet",)))
    monkeypatch.setattr(legacy, "ORIGINAL_PREPARATION", original_preparation)
    probe_comparison = None
    paths = {}
    for label, n in (("probe", 0), ("full", 2)):
        out = tmp_path / label
        calibration = out / "calibration"
        calibration.mkdir(parents=True)
        reference = calibration / "reference.parquet"
        ref.write_parquet(reference)
        prep = calibration / "prepare.json"
        write_receipt(prep, limits=legacy.LIMITS, old_rows=96, new_rows=n,
                      outputs=legacy.evaluator.bindings((reference,)))
        overlay = out / "new_forward.parquet"
        pl.DataFrame({"qid": pl.Series([0, 1][:n], dtype=pl.UInt32), "ik14": ["new0", "new1"][:n],
                      "fwd_ll": pl.Series([2., 3.][:n], dtype=pl.Float64),
                      "fwd_explained": pl.Series([.2, .3][:n], dtype=pl.Float64)}).write_parquet(overlay)
        dump = out / "dump.json"
        inputs = [adapter, shortlist, prep, *([probe_comparison] if label == "full" else [])]
        write_receipt(dump, bindings=legacy.evaluator.bindings(inputs),
                      outputs=legacy.evaluator.bindings((overlay,)), rows=96+n, new_rows=n,
                      dtype="cuda_bfloat16", compiled=True, producer="archived_W1_forward_score")
        comparison = calibration / "comparison.json"
        write_receipt(comparison, status="pass", passed=True, limits=legacy.LIMITS,
                      pooled={"rows": 96, "finite_current": 96},
                      bindings=legacy.evaluator.bindings((dump, prep, reference, comparator)))
        paths[label] = {"overlay": overlay, "dump": dump, "comparison": comparison, "prepare": prep, "reference": reference}
        if label == "probe":
            probe_comparison = comparison
    return paths


def validate(proof):
    full, probe = proof["full"], proof["probe"]
    return legacy.validate_forward_producer(full["overlay"], full["dump"], probe["comparison"], full["comparison"], 2)


def rewrite(path, **metadata):
    record = json.loads(path.read_text())
    record.update(metadata)
    path.write_text(json.dumps(record))


def test_both_complete_frozen_parity_passes_are_required(proof):
    report = validate(proof)
    assert report["probe_passed"] and report["full_passed"]
    assert report["new_rows"] == 2
    for label in ("probe", "full"):
        path = proof[label]["comparison"]
        old = path.read_text()
        rewrite(path, status="fail-LL-envelope", passed=False)
        with pytest.raises(ValueError, match="must pass"):
            validate(proof)
        path.write_text(old)


def test_overlay_must_be_bound_to_qualified_full_dump(proof, tmp_path):
    alternate = tmp_path / "other.parquet"
    alternate.write_bytes(proof["full"]["overlay"].read_bytes())
    full, probe = proof["full"], proof["probe"]
    with pytest.raises(ValueError, match="not an output"):
        legacy.validate_forward_producer(alternate, full["dump"], probe["comparison"], full["comparison"], 2)
    with pytest.raises(ValueError, match="different producers"):
        legacy.validate_forward_producer(full["overlay"], full["dump"].with_name("unbound.json"),
                                         probe["comparison"], full["comparison"], 2)
    with pytest.raises(ValueError, match="complete archived"):
        legacy.validate_forward_producer(full["overlay"], full["dump"], probe["comparison"], full["comparison"], 1)


def test_comparison_must_retain_exact_reference_and_source_bindings(proof):
    comparator = legacy.COMPARATOR
    old = comparator.read_text()
    comparator.write_text("modified comparator")
    with pytest.raises(ValueError, match="changed since"):
        validate(proof)
    comparator.write_text(old)
    full = proof["full"]
    metadata = json.loads(full["comparison"].read_text())
    metadata["bindings"].pop(str(full["dump"].resolve()))
    full["comparison"].write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="exact dump"):
        validate(proof)


def test_freshly_rebound_comparison_cannot_change_frozen_reference_values(proof):
    full = proof["full"]
    pl.read_parquet(full["reference"]).with_columns(sd_q=pl.lit(2.)).write_parquet(full["reference"])
    preparation = json.loads(full["prepare"].read_text())
    preparation["outputs"].update(legacy.evaluator.bindings((full["reference"],)))
    full["prepare"].write_text(json.dumps(preparation))
    dump = json.loads(full["dump"].read_text())
    dump["bindings"].update(legacy.evaluator.bindings((full["prepare"],)))
    full["dump"].write_text(json.dumps(dump))
    comparison = json.loads(full["comparison"].read_text())
    comparison["bindings"].update(legacy.evaluator.bindings((full["dump"], full["prepare"], full["reference"])))
    full["comparison"].write_text(json.dumps(comparison))
    with pytest.raises(ValueError, match="original calibration population and values"):
        validate(proof)


@pytest.fixture
def rows():
    short = pl.DataFrame({"qid": pl.Series([0], dtype=pl.UInt32), "ik14": ["old"],
                          "fwd_ll": [1.], "fwd_explained": [.1]})
    new = pl.DataFrame({"qid": pl.Series([0, 1], dtype=pl.UInt32), "ik14": ["new0", "new1"],
                        "fwd_ll": [-10., -20.], "fwd_explained": [.01, .02],
                        "smiles": ["C", "CC"], "inv_mean": [.2, .3], "generated": [True, True]})
    scores = new.select("qid", "ik14").with_columns(fwd_ll=pl.Series([2., 3.]), fwd_explained=pl.Series([.2, .3]))
    return short, new, scores


def test_overlay_preserves_every_other_value_and_original_rows(rows):
    short, new, scores = rows
    before = short.clone()
    updated = legacy.overlay_forward(new, scores.reverse(), short)
    assert updated.schema == new.schema
    assert updated.drop(legacy.FORWARD).equals(new.drop(legacy.FORWARD))
    assert updated["fwd_ll"].to_list() == [2., 3.]
    assert short.equals(before)


def test_overlay_rejects_truncation_old_keys_extra_fields_dtypes_and_nulls(rows):
    short, new, scores = rows
    for corrupt, message in (
        (scores.head(1), "exactly cover"),
        (pl.concat([scores, scores.head(1)]), "duplicate keys"),
        (scores.with_columns(is_true=pl.lit(True)), "only keys"),
        (scores.with_columns(pl.col("fwd_ll").cast(pl.Float32)), "dtypes"),
        (scores.with_columns(pl.col("qid").cast(pl.Int64)), "key dtypes"),
        (scores.with_columns(fwd_ll=pl.lit(None, dtype=pl.Float64)), "finite and non-null"),
        (scores.with_columns(fwd_explained=pl.lit(float("nan"))), "finite and non-null"),
    ):
        with pytest.raises(ValueError, match=message):
            legacy.overlay_forward(new, corrupt, short)
    overlap = new.with_columns(pl.when(pl.col("ik14") == "new0").then(pl.lit("old"))
                               .otherwise(pl.col("ik14")).alias("ik14"))
    with pytest.raises(ValueError, match="original shortlist"):
        legacy.overlay_forward(overlap, overlap.select("qid", "ik14", *legacy.FORWARD), short)


def test_conflicting_bindings_fail_instead_of_overwriting():
    with pytest.raises(ValueError, match="conflicting"):
        legacy.merge_bindings({"/source": "a"}, {"/source": "b"})


@pytest.mark.parametrize("mode", ["fit", "readout"])
def test_final_execution_is_blocked_pending_reviewed_inverse_qualification(mode, tmp_path, monkeypatch):
    monkeypatch.setattr(legacy, "verified_overlay", lambda args: {"full_passed": True})
    called = []
    monkeypatch.setattr(legacy.evaluator, "fit", lambda args: called.append("fit"))
    monkeypatch.setattr(legacy.evaluator, "readout", lambda args: called.append("readout"))
    with pytest.raises(ValueError, match="inverse compatibility qualification is required"):
        legacy.qualified_run(Namespace(mode=mode, inverse_comparison=tmp_path / "missing.json"))
    assert not called


def test_additive_preparation_has_acyclic_namespace_and_preserves_primary_artifacts(rows, tmp_path, monkeypatch):
    short, new, scores = rows
    primary = tmp_path / "primary"
    primary.mkdir()
    source, old = primary / "new_rows_evidence.parquet", primary / "short.parquet"
    new.write_parquet(source)
    short.write_parquet(old)
    initial = legacy.evaluator.bindings((source, old))
    overlay = tmp_path / "new_forward.parquet"
    scores.write_parquet(overlay)
    monkeypatch.setattr(legacy.evaluator, "SHORT", old)
    monkeypatch.setattr(legacy.evaluator, "OUT", primary)
    monkeypatch.setattr(legacy, "validate_forward_producer", lambda *a: {
        "complete": True, "probe_passed": True, "full_passed": True, "limits": legacy.LIMITS,
        "new_rows": 2, "bindings": legacy.evaluator.bindings((overlay,))})
    inherited = []

    def fake_prepare(args):
        inherited.append(args)
        restored = args.control_readout is not None
        path = args.out / legacy.evaluator.artifacts(restored)["preparation"]
        write_receipt(path, bindings=legacy.evaluator.bindings((args.new_evidence,)))

    monkeypatch.setattr(legacy.evaluator, "prepare", fake_prepare)
    args = Namespace(out=tmp_path / "isolated", source_evidence=source, new_forward_overlay=overlay,
                     forward_overlay_manifest=tmp_path / "dump.json", probe_comparison=tmp_path / "probe.json",
                     full_comparison=tmp_path / "full.json", control_readout=None, treatment_readout=None,
                     readout_manifest=None, arm="control", protocol="full", inverse_comparison=tmp_path / "pending.json")
    legacy.prepare(args)
    legacy.verified_overlay(args)
    assert inherited[0].new_evidence == args.out / "new_rows_evidence.parquet"
    assert inherited[0].out / "expanded_short.parquet" == args.out / "expanded_short.parquet"
    derived = pl.read_parquet(inherited[0].new_evidence)
    assert derived["fwd_ll"].to_list() == [2., 3.]
    receipt = json.loads((args.out / "preparation.json").read_text())
    assert "forward_overlay" in receipt
    assert receipt["inverse_qualification"]["status"] == "pending"
    assert str((args.out / "forward_overlay.json").resolve()) in receipt["bindings"]
    command = legacy.guarded_fit_command(args, "treatment", "route_free")
    assert command[command.index("-m") + 1] == "casmi.studies.chimera_legacy_evaluate"
    assert command[command.index("--inverse-comparison") + 1] == str(args.inverse_comparison)
    assert "--drop" not in command
    args.control_readout, args.treatment_readout = tmp_path / "control.parquet", tmp_path / "treatment.parquet"
    legacy.prepare(args)
    assert (args.out / "preparation_readout.json").exists()
    assert inherited[1].new_evidence == inherited[0].new_evidence
    legacy.evaluator.verify_bindings(initial)
    args.out = primary
    with pytest.raises(ValueError, match="isolated output"):
        legacy.prepare(args)


@pytest.fixture
def inverse_proof(tmp_path, monkeypatch):
    source, primary, original = [tmp_path / name for name in ("inverse.py", "primary.json", "original.parquet")]
    source.write_text("frozen inverse comparison helper")
    primary.write_text("immutable primary inverse receipt")
    reference = pl.DataFrame({"qid": np.repeat(np.arange(24, dtype=np.uint32), 4),
                              "ik14": [str(i) for i in range(96)], "smiles": ["C"] * 96, "formula": ["CH4"] * 96})
    reference.write_parquet(original)
    monkeypatch.setattr(legacy, "INVERSE_SOURCE", source)
    monkeypatch.setattr(legacy, "INVERSE_HASH", legacy.evaluator.file_hash(source))
    monkeypatch.setattr(legacy.inverse, "PRIMARY", primary)
    monkeypatch.setattr(legacy.inverse, "REFERENCE", original)
    folder = tmp_path / "qualification"
    current = folder / "current"
    current.mkdir(parents=True)
    ref = folder / "reference.parquet"
    reference.write_parquet(ref)
    preparation = folder / "prepare.json"
    write_receipt(preparation, limits=legacy.inverse.LIMITS, columns=legacy.inverse.COLS, rows=96, queries=24,
                  bindings=legacy.evaluator.bindings((source, primary, original)),
                  outputs=legacy.evaluator.bindings((ref,)))
    runtime = {"complete": True, "compiled": True, "compiled_graphs": 2, "precision": "cuda_bfloat16",
               "unseen_lib": "unknown", "own_library": False}
    scores, runtime_path, command = [current / name for name in ("scores.parquet", "runtime.json", "command.json")]
    reference.select("qid", "ik14").with_columns(pl.lit(.5).alias(c) for c in legacy.inverse.COLS).write_parquet(scores)
    runtime_path.write_text(json.dumps(runtime))
    command.write_text("bound current producer command")
    score = current / "score.json"
    raw = legacy.evaluator.bindings((scores, runtime_path, command))
    write_receipt(score, producer="current", limits=legacy.inverse.LIMITS, columns=legacy.inverse.COLS,
                  compiled=True, precision="cuda_bfloat16", runtime=runtime,
                  bindings=legacy.evaluator.bindings((source, primary, original, preparation)), outputs=raw)
    comparison = current / "comparison.json"
    metric = {"rows": 96, "finite_current": 96, "pearson": 1.,
              "normalized_error": {"median": 0., "p95": 0., "max": 0.},
              "order": {"meaningful_strict_reversals": 0}}
    write_receipt(comparison, producer="current", status="pass", passed=True,
                  limits=legacy.inverse.LIMITS, columns=legacy.inverse.COLS,
                  metrics={c: metric for c in legacy.inverse.COLS},
                  primary_inverse_receipt=str(primary.resolve()), reference=str(original.resolve()),
                  bindings=legacy.merge_bindings(raw, legacy.evaluator.bindings(
                      (source, primary, original, ref, preparation, score))))
    return comparison


def test_all_six_current_inverse_columns_are_qualified_and_source_bound(inverse_proof):
    result = legacy.validate_inverse(inverse_proof)
    assert result["status"] == "pass" and result["producer"] == "current"
    assert result["columns"] == legacy.inverse.COLS
    assert result["rows"] == 96
    rewrite(inverse_proof, producer="archived")
    with pytest.raises(ValueError, match="all six current"):
        legacy.validate_inverse(inverse_proof)


@pytest.mark.parametrize("column", legacy.inverse.COLS)
def test_one_failed_inverse_column_blocks_final_execution(inverse_proof, column):
    record = json.loads(inverse_proof.read_text())
    record["metrics"][column]["normalized_error"]["p95"] = .02
    inverse_proof.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="at least one complete 96-row"):
        legacy.validate_inverse(inverse_proof)


def test_inverse_receipt_cannot_change_primary_or_normalize_away_raw_offsets(inverse_proof, tmp_path):
    record = json.loads(inverse_proof.read_text())
    rewrite(inverse_proof, primary_inverse_receipt=str(tmp_path / "other.json"))
    with pytest.raises(ValueError, match="different primary producer"):
        legacy.validate_inverse(inverse_proof)
    record["limits"]["normalized_median_max"] = .1
    inverse_proof.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="frozen compatibility gates"):
        legacy.validate_inverse(inverse_proof)


@pytest.mark.parametrize("mode", ["fit", "readout"])
def test_execution_requires_inverse_pass_bound_into_the_prepared_experiment(mode, tmp_path, monkeypatch):
    qualified = {"complete": True, "status": "pass", "producer": "current", "rows": 96, "bindings": {}}
    monkeypatch.setattr(legacy, "verified_overlay", lambda args: {"full_passed": True})
    monkeypatch.setattr(legacy, "validate_inverse", lambda path: qualified)
    args = Namespace(mode=mode, out=tmp_path, inverse_comparison=tmp_path / "current.json",
                     control_readout=tmp_path / "control.parquet", treatment_readout=tmp_path / "treatment.parquet",
                     readout_manifest=None, arm="treatment", protocol="route_free")
    names = legacy.evaluator.artifacts(True)
    preparation = {"bindings": {}, "outputs": {}, "inverse_qualification": {"status": "pending"},
                   "forward_overlay": {"old_shortlist_unchanged": True}}
    path = tmp_path / names["preparation"]
    path.write_text(json.dumps(preparation))
    called = []

    def fake_run(inherited):
        called.append(inherited)
        output = (f"{legacy.evaluator.fit_tag(args.arm, args.protocol, True)}_paired.json"
                  if mode == "fit" else names["report"])
        (tmp_path / output).write_text(json.dumps({"headline": .5}))

    monkeypatch.setattr(legacy.evaluator, mode, fake_run)
    with pytest.raises(ValueError, match="rerun preparation with the passing inverse"):
        legacy.qualified_run(args)
    assert not called
    preparation["inverse_qualification"] = {k: v for k, v in qualified.items() if k != "bindings"}
    path.write_text(json.dumps(preparation))
    legacy.qualified_run(args)
    assert len(called) == 1 and called[0].control_readout == args.control_readout
    result = json.loads(next(tmp_path.glob("*_paired.json" if mode == "fit" else names["report"])).read_text())
    assert result["headline"] == .5
    assert result["inverse_qualification"]["producer"] == "current"
    assert result["forward_overlay"]["old_shortlist_unchanged"] is True
