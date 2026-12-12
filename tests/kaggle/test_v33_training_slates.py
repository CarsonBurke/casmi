"""Only generated training fixtures. No real validation, retrieval or checkpoint inputs."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from test_v33_masked_runner import _mixed_masked_inputs, invoke
from test_v33_masked_runner import sources as sources

from casmi.v33 import serve_pipeline as serve
from scripts.kaggle.score_v33_slates import verify_export
from scripts.v33 import training_slates as train
from scripts.v33.eval_joint_v33_panel import list_bag_shards, load_bags_and_meta
from scripts.v33.reach_audit import ReachAudit


def _panel(bags, truths):
    rows = []
    for i, (bag, truth) in enumerate(zip(bags, truths, strict=True)):
        scans = bag.scans
        rows.append(
            dict(
                id=bag.molecule_id,
                owner_id=100 + i,
                fold_id=1,
                family_id=f"group{i}",
                regime="C2" if i == 0 else "C3",
                truth_key=truth,
                truth_ik14=truth,
                key=truth,
                truth_smiles="O",
                train_ik14s=[truth],
                truth_aliases=[truth, "Z" * 14] if i == 2 else [truth],
                scan_ids=[100 * i + j for j in range(len(scans))],
                scan_precursor_mz=[s.precursor_mz for s in scans],
                scan_raw_mzs=[s.raw_mzs.tolist() for s in scans],
                scan_raw_ints=[s.raw_ints.tolist() for s in scans],
                scan_ce=[list(s.ce_ev) for s in scans],
                scan_adduct=[s.adduct for s in scans],
                scan_instrument=[s.instrument for s in scans],
            )
        )
    return pl.DataFrame(rows)


def _split(tmp_path, monkeypatch, rival):
    path = tmp_path / "owners.parquet"
    # No folds or files other than the numeric role and owner identities are available.
    pl.DataFrame(
        {
            "mol_id": [5, 6],
            "fold_id": [0, 0],
            "key": ["B" * 14, "C" * 14],
            "train_ik14s": [[rival], ["X" * 14]],
        }
    ).write_parquet(path)
    monkeypatch.setattr(train, "OWNERS", path)
    return {"inputs_sha256": {str(path): train._sha(path)}, "roles": {"5": "confirm:a", "6": "dev"}}


@pytest.fixture
def served(tmp_path, monkeypatch):
    args = _mixed_masked_inputs()
    root = tmp_path / "export"
    seed = tmp_path / "seed.pt"
    seed.write_bytes(b"fixture")
    capture = serve.ServeSlateCapture(
        export_dir=root,
        provenance={"checkpoint_sha256": train._sha(seed), "catalogue_exclusions_sha256": "a" * 64},
    )
    report = serve.run_v33_serving(
        **args, output_csv=tmp_path / "forbidden.csv", chunk_size=1, slate_capture=capture
    )
    train._write(tmp_path / "report.json", report)
    receipt = verify_export(root, seed)
    bags, meta = load_bags_and_meta(list_bag_shards([root]))
    truths = [meta[0]["issued_keys"][-1], "Y" * 14, "X" * 14]
    first = args["bags"][0]
    scanless = replace(first, molecule_id="invalid", scans=(replace(first.scans[0], precursor_mz=0.0),))
    panel = _panel([*args["bags"], scanless], [*truths, "Q" * 14])
    split = _split(tmp_path, monkeypatch, meta[1]["issued_keys"][0])
    return panel, split, receipt, bags, meta


def test_train_full_raw_export_with_hit_miss_empty_and_unscannable(tmp_path, served):
    panel, split, receipt, raw_bags, raw_meta = served
    out = tmp_path / "result"
    out.mkdir()
    counts = train._pack(tmp_path, split, panel, receipt, out)
    assert counts["n_train"] == 2 and counts["n_owners"] == 4
    assert counts["n_hit"] == counts["n_miss"] == counts["n_scanless"] == counts["n_empty_support"] == 1
    assert counts["n_multi_scan"] == counts["n_multi_pmz"] == 1
    assert counts["n_candidates"] == 7 and counts["max_slate_size"] == 4
    assert counts["n_confirmation_alias_overlaps"] == 1 and not counts["allow_promotion"]
    reach = pl.read_parquet(out / "reach.parquet")
    assert reach["scan_ids"].to_list() == [[0], [1], [2, 3], []]
    assert reach["n_candidates"].to_list() == [3, 0, 4, 0]
    assert reach["n_hits"].to_list() == [1, 0, 0, 0]
    paths = list_bag_shards([out / "train"])
    bags, meta = load_bags_and_meta(paths)
    assert [b.owner_id for b in bags] == ["100", "102"]
    assert [b.fold_id for b in bags] == [1, 1]
    assert [b.target for b in bags] == [2, -1]
    assert [m["is_true"].tolist() for m in meta] == [[False, False, True], [False] * 4]
    for old, new, m, prev in zip(raw_bags, bags, meta, raw_meta, strict=True):
        assert m["query_id"] == new.owner_id and m["cand_ik14"] == list(new.cand_ik14)
        for key in ("formulas", "issued_keys", "metric_keys", "smiles"):
            assert prev[key] == m[key]
        assert old.bag_formula == new.bag_formula and old.weight == new.weight
        for key in ("scan_ids", "cand_mc_rows", "formula_ids", "cand_phys_extra", "ctx_feat", "is_gen"):
            np.testing.assert_array_equal(getattr(old, key), getattr(new, key))
    audit = ReachAudit(out / "reach_manifest.json", paths, k_total=4)
    for p in paths:
        audit.observe(p, *load_bags_and_meta([p]))
    assert audit.finish()["n_misses"] == 1


def test_canonical_label_is_independent_of_source_and_raw_keys(served):
    panel, _, _, bags, meta = served
    b, m, row = bags[0], meta[0], panel.row(0, named=True)
    truth = row["truth_key"]
    # A source-key match with no canonical match is a miss.
    issued = ["R" * 14, "S" * 14, "T" * 14]
    assert truth in m["metric_keys"]
    got, info = train._label(b, dict(m, issued_keys=issued), row, set())
    assert got.target == -1 and not any(info["is_true"])
    # Two canonical matches keep all slots, with deterministic first representative.
    issued = [truth, "R" * 14, truth]
    got, info = train._label(b, dict(m, issued_keys=issued), row, set())
    assert got.target == 0 and info["is_true"].tolist() == [True, False, False]
    assert info["issued_keys"] == issued and got.cand_mc_rows is b.cand_mc_rows
    with pytest.raises(ValueError, match="unlabelled"):
        train._label(replace(b, target=0), m, row, set())
    with pytest.raises(ValueError, match="unlabelled"):
        train._label(b, m, dict(row, fold_id=0), set())


@pytest.mark.parametrize("column", ["issued_keys", "metric_keys", "cand_ik14"])
def test_any_masked_alias_via_db_blocks_entire_export(column, served):
    panel, _, _, bags, meta = served
    b, m = bags[0], meta[0]
    alias = "Z" * 14
    if column == "cand_ik14":
        b = replace(b, cand_ik14=(alias, *b.cand_ik14[1:]))
    else:
        m = {**m, column: [alias, *m[column][1:]]}
    blocked = {
        k.decode() for k in train.alias_keys(train._mask_panel(panel.filter(pl.col("regime") == "C3")))
    }
    with pytest.raises(ValueError, match="masked C3"):
        train._label(b, m, panel.row(0, named=True), blocked)
    # Generation of that same key after global removal remains legitimate.
    train._label(b, dict(m, is_c3=np.ones(3, dtype=bool)), panel.row(0, named=True), blocked)


def test_raw_is_label_free_and_preserves_all_measured_precursors(served):
    panel, *_ = served
    observed, raw = train._observed(panel)
    assert observed["id"].to_list() == ["q1", "miss", "q2"]
    assert set(raw.columns) == {"molecule_id", "spectrum_id", *train.OBSERVATIONS.values()}
    assert raw["spectrum_id"].n_unique() == 4
    both = raw.filter(pl.col("molecule_id") == "q2")
    assert both["precursor_mz"].to_list() == [139.039, 123.044]
    assert both["collision_energy_ev"].to_list() == [[35.0], [20.0]]
    assert raw.equals(train._observed(panel.with_columns(pl.lit("irrelevant").alias("truth_key")))[1])


def test_mismatched_source_owner_fold_and_scan_reuse_are_rejected():
    queries = pl.DataFrame(
        {
            "owner_id": [1, 2],
            "family_id": ["a", "b"],
            "regime": ["C1", "C2"],
            "fold_id": [1, 1],
            "truth_key": ["X" * 14, "Y" * 14],
            "truth_formula": ["H2", "O2"],
            "scan_ids": [[8], [12, 15]],
        }
    )
    owners = queries.rename(
        {
            "owner_id": "mol_id",
            "truth_key": "key",
            "truth_formula": "formula",
            "scan_ids": "bag_scan_ids",
        }
    )
    result = train._join_queries(owners, queries)
    assert result["id"].n_unique() == 2
    with pytest.raises(ValueError, match="roster"):
        train._join_queries(owners, queries.head(1))
    with pytest.raises(ValueError, match="roster"):
        train._join_queries(
            owners.with_columns(pl.lit(0).alias("fold_id")), queries.with_columns(pl.lit(0).alias("fold_id"))
        )
    with pytest.raises(ValueError, match="roster"):
        train._join_queries(
            owners.with_columns(pl.Series("bag_scan_ids", [[8], [8]])),
            queries.with_columns(pl.Series("scan_ids", [[8], [8]])),
        )


def test_changed_export_or_roster_leaves_no_training_shards(tmp_path, served, monkeypatch):
    panel, split, receipt, _, _ = served
    monkeypatch.setattr(train, "_split", lambda: split)
    monkeypatch.setattr(train, "_source", lambda _: (panel, None))
    monkeypatch.setattr(train, "_plan", lambda *_: {})
    report = json.loads((tmp_path / "report.json").read_text())
    monkeypatch.setattr(train, "_receipt", lambda *_: (receipt, report))
    receipt["roster"].reverse()
    with pytest.raises(ValueError, match="owner"):
        train.pack(tmp_path)
    receipt["roster"].reverse()
    ledger = tmp_path / "export/issued_keys.parquet"
    pl.read_parquet(ledger).reverse().write_parquet(ledger)
    with pytest.raises(ValueError, match="misaligned"):
        train.pack(tmp_path)
    assert not (tmp_path / "packed").exists()


@pytest.fixture
def signed_output(tmp_path, monkeypatch):
    from scripts.kaggle import run_v33_gate2_replay as gate
    from scripts.kaggle.run_v33_serve import build_parser

    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path / "templates")
    spec = tmp_path / "f1.pt"
    parsed = build_parser().parse_args(train._cli(tmp_path, spec))
    assert parsed.spec2fp_ckpt == spec
    assert parsed.joint_ckpt == tmp_path / "inputs/seed.pt"
    assert parsed.export_slates == tmp_path / "export" and not parsed.slate_digests
    policy = {
        k: getattr(parsed, k)
        for k in (
            "strict_no_failsafe",
            "pin_ppm_cal",
            "max_queries",
            "max_candidates",
            "isorefine_max_candidates",
        )
    }
    policy["spec2fp_ckpt"] = str(spec)
    prov = {"checkpoint_sha256": "1", "catalogue_exclusions_sha256": "2"}
    receipt = dict(
        version=1,
        assembly_only=True,
        provenance=dict(prov, policy=policy),
        roster=["a", "b"],
        digests={"a": "a" * 64, "b": "b" * 64},
    )
    plan = {"n_queries": 2, "provenance": prov}
    monkeypatch.setattr(train, "_binding", lambda: {"root": "test"})
    report = dict(
        assembly_only=True,
        output_csv=None,
        n_queries=2,
        checkpoint_meta=dict(used_ema=True, step=0, max_scans_per_bag=4),
        errors=[],
        n_fallbacks=0,
        n_fp32_fallbacks=0,
        n_deadline_skips=0,
    )
    return plan, spec, receipt, report


def test_policy_requires_verified_fold_checkpoint_and_undegraded_export(tmp_path, monkeypatch, signed_output):
    from scripts.kaggle import score_v33_slates as scorer

    plan, spec, receipt, report = signed_output
    policy = receipt["provenance"]["policy"]
    monkeypatch.setattr(scorer, "verify_export", lambda *_a, **_kw: receipt)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    assert train._receipt(tmp_path, plan, spec) == (receipt, report)
    requested = dict(plan, scan_selection="coverage-v1")
    with pytest.raises(ValueError, match="different policy"):
        train._receipt(tmp_path, requested, spec)
    policy["scan_selection"] = "coverage-v1"
    with pytest.raises(ValueError, match="degraded"):
        train._receipt(tmp_path, requested, spec)
    path.write_text(json.dumps(dict(report, scan_selection="coverage-v1")))
    assert train._receipt(tmp_path, requested, spec) == (receipt, dict(report, scan_selection="coverage-v1"))
    with pytest.raises(ValueError, match="different policy"):
        train._receipt(tmp_path, plan, spec)
    del policy["scan_selection"]
    path.write_text(json.dumps(report))
    policy["spec2fp_ckpt"] = "all-data"
    with pytest.raises(ValueError, match="policy"):
        train._receipt(tmp_path, plan, spec)
    policy["spec2fp_ckpt"] = str(spec)
    path.write_text(json.dumps(dict(report, n_deadline_skips=1)))
    with pytest.raises(ValueError, match="degraded"):
        train._receipt(tmp_path, plan, spec)


def test_one_reference_mask_unions_all_acquisition_and_identity_rows(tmp_path, served):
    panel, *_ = served
    panel, raw = train._observed(panel)
    panel = panel.with_columns(
        pl.when(pl.col("id") == "q1").then(pl.lit("C1")).otherwise(pl.col("regime")).alias("regime")
    )
    path = tmp_path / "raw.parquet"
    raw.write_parquet(path)
    own_calls = []

    class Library:
        spec_mol = np.array([2, 0, 1, 1, 0, 1])
        mol_metric_key = np.array([panel["truth_key"][0].encode(), b"N" * 14, b"Y" * 14], dtype="S14")

        def eval_exclusions(self, scans, truth, own_rows):
            assert not truth and scans
            own_calls.append(list(own_rows))
            return [len(own_calls), 5]

    hidden, stats = train._reference_rows(panel, path, Library(), np.array([2]))
    assert own_calls == panel["scan_ids"].to_list()
    assert hidden.tolist() == [0, 1, 2, 3, 5]
    assert stats == {"n_reference_by_identity": 1, "n_reference_extra_acquisitions": 4, "n_c1_remaining": 1}


def test_protocol_rechecks_bound_raw_scans_and_ckpt_digest(tmp_path, served):
    source, split, *_ = served
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    panel, raw = train._observed(source)
    raw.write_parquet(inputs / "test.parquet")
    for name in ("seed.pt", "catalogue.json", "references.json"):
        (inputs / name).write_bytes(b"training")
    spec = tmp_path / "spec2fp.pt"
    split["inputs_sha256"].update({str(spec): "foo", str(train.FORWARD): "bar"})
    plan = dict(
        split_sha256=train.ARM_A_SHA256,
        allow_promotion=False,
        n_queries=len(panel),
        forward_sha256="bar",
        spec2fp_sha256="foo",
        provenance=train._provenance(inputs),
    )
    train._write(tmp_path / "plan.json", plan)
    assert train._plan(tmp_path, split, source, spec) == plan
    with pytest.raises(ValueError, match="fold-1 plan"):
        train._plan(tmp_path, split, source.reverse(), spec)
    (inputs / "seed.pt").write_bytes(b"different")
    with pytest.raises(ValueError, match="fold-1 plan"):
        train._plan(tmp_path, split, source, spec)


def test_training_cache_restricted_to_step_zero_masked_exports(sources, tmp_path):  # noqa: F811
    options, calls = sources
    options["--training-export-cache"] = tmp_path
    with pytest.raises(ValueError, match="masked assembly"):
        invoke(options)
    options.pop("--slate-digests")
    options["--export-slates"] = tmp_path / "slates"
    with pytest.raises(ValueError, match="disjoint directories"):
        invoke(options)
    (tmp_path / "cache").mkdir()
    options["--training-export-cache"] = tmp_path / "cache"
    with pytest.raises(ValueError, match="step-zero"):
        invoke(options)
    options.pop("--catalogue-exclusions")
    with pytest.raises(ValueError, match="masked assembly"):
        invoke(options)
    assert not calls


def test_shared_cache_preserves_semantics_and_pins_full_training_input(tmp_path, served):
    from test_molstore import _full_store

    from casmi.cache import CACHE
    from casmi.molstore import Heavy3CutMolStore, mol_cache, record_digest
    from scripts.v33.train_joint_v33 import load_joint_bags

    panel, split, fresh, bags, _ = served
    # Production's existing full layout versus a fresh compute-on-read cache.
    _full_store(mol_cache().root, ["CCC"])
    cache = mol_cache()
    binding = train._binding()
    root = tmp_path / "shared"
    seed = tmp_path / "seed.pt"
    export = root / "export"
    capture = serve.ServeSlateCapture(
        export_dir=export,
        provenance=fresh["provenance"],
        training_cache=CACHE.parent.resolve(),
    )
    serve.run_v33_serving(
        **_mixed_masked_inputs(), output_csv=root / "forbidden.csv", chunk_size=2, slate_capture=capture
    )
    # Another process can append records after assembly without invalidating existing rows.
    cache.rows(pl.Series("smiles", ["CCCCCC"]), workers=1)
    assert binding == train._binding() and not (export / "molstore").exists()
    with pytest.raises(ValueError, match="cache binding"):
        verify_export(export, seed)
    receipt = verify_export(export, seed, training_cache=binding)
    assert receipt["digests"] == fresh["digests"]
    shared, _ = load_bags_and_meta(list_bag_shards([export]))
    assert all(np.array_equal(a.cand_mc_rows + 1, b.cand_mc_rows) for a, b in zip(bags, shared, strict=True))
    split["inputs_sha256"][str(train.FORWARD)] = train._sha(seed)
    dest = root / "packed"
    dest.mkdir()
    counts = train._pack(root, split, panel, receipt, dest)
    assert counts["n_miss"] == 1 and counts["n_candidates"] == 7
    paths = list_bag_shards([dest / "train"])
    ms = Heavy3CutMolStore(cache, persistent=True)
    isolated = Heavy3CutMolStore(mol_cache(tmp_path / "export/molstore"))
    assert isolated.computed and not ms.computed
    for fresh_bag, same_bag in zip(bags, shared, strict=True):
        for i, j in zip(fresh_bag.cand_mc_rows, same_bag.cand_mc_rows, strict=True):
            assert record_digest(isolated.record(i)) == record_digest(ms.record(j))

    def audit(store=ms, spectra=export / "spectra", ckpt=seed, max_scans=4):
        return ReachAudit(
            dest / "reach_manifest.json",
            paths,
            4,
            mol_store=store,
            spectra_root=spectra,
            forward_ckpt=ckpt,
            max_scans=max_scans,
        )

    with pytest.raises(ValueError, match="matching --reach-manifest"):
        load_joint_bags(paths[0], audit_training_input=True)
    with pytest.raises(ValueError, match="nonempty full slates"):
        load_joint_bags(paths[-1], reach_audit=audit(max_scans=1), audit_training_input=True)
    valid = audit()
    for path in paths:
        load_joint_bags(path, reach_audit=valid, audit_training_input=True)
    assert valid.finish()["n_misses"] == 1
    with pytest.raises(ValueError, match="persistent"):
        audit(Heavy3CutMolStore(cache))
    with pytest.raises(ValueError, match="spectra"):
        audit(spectra=tmp_path)
    with pytest.raises(ValueError, match="checkpoint"):
        audit(ckpt=dest / "reach.parquet")
    forged = json.loads((dest / "reach_manifest.json").read_text())
    forged["training_cache"]["heavy_3cut_v1"] = "wrong"
    (dest / "reach_manifest.json").write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="feature recipe"):
        audit()
    cache.index_parts()[0].touch()
    with pytest.raises(ValueError, match="generation changed"):
        valid.check_file(paths[0])


def test_failed_export_does_not_publish_partial_shards_and_reuses_cache(tmp_path, monkeypatch, signed_output):
    from casmi.molstore import mol_cache
    from scripts.kaggle import run_v33_gate2_replay as gate
    from scripts.kaggle.run_v33_serve import build_parser

    cache = mol_cache()
    cache.rows(pl.Series("smiles", ["CCC"]), workers=1)
    monkeypatch.setattr(train, "_split", lambda: {})
    plan, spec, receipt, report = signed_output
    monkeypatch.setattr(train, "_source", lambda _: (None, spec))
    monkeypatch.setattr(train, "_plan", lambda *_: plan)
    monkeypatch.chdir(tmp_path)
    generations = []

    def issue(_python, _src, _runner, cli, work):
        tree = Path(train.__file__).resolve().parents[2]
        assert _src == tree / "src" and _runner == tree / "scripts/kaggle/run_v33_serve.py"
        opts = build_parser().parse_args(cli)
        work.mkdir()
        (work / "runner.log").write_text("log")
        opts.export_slates.mkdir()
        (opts.export_slates / "partial").write_text("chunk")
        remote = mol_cache(opts.training_export_cache)
        generations.append(remote.generation())
        remote.rows(pl.Series("smiles", ["CCCCC"]), workers=1)
        if len(generations) == 1:
            raise RuntimeError("test interruption")
        train._write(opts.export_slates / "receipt.json", receipt)
        train._write(opts.report_json, report)

    monkeypatch.setattr(gate, "_run_replay_runner", issue)
    with pytest.raises(RuntimeError, match="test interruption"):
        train.export(tmp_path)
    assert len(cache) == 2 and not (tmp_path / "export").exists()
    assert train.export(tmp_path) == report
    assert generations == [cache.generation()] * 2 and len(cache) == 2
    with pytest.raises(ValueError, match="already exists"):
        train.export(tmp_path)


@pytest.mark.parametrize("arm", ["vanilla", "control", "augmented"])
@pytest.mark.parametrize("fault", ["policy", "fallback", "roster", "assembly"])
def test_shared_launcher_rejects_before_publication(tmp_path, monkeypatch, signed_output, arm, fault):
    from scripts.kaggle import run_v33_gate2_replay as gate
    from scripts.kaggle.run_v33_serve import build_parser
    from scripts.v33 import augment_acquisitions as acq

    plan, spec, receipt, report = signed_output
    if fault == "policy":
        receipt["provenance"]["policy"]["spec2fp_ckpt"] = "all-data"
    elif fault == "fallback":
        report["n_fp32_fallbacks"] = 1
    elif fault == "roster":
        receipt["roster"].reverse()
    elif fault == "assembly":
        receipt["assembly_only"] = False

    def issue(_python, _src, _runner, cli, _work):
        opts = build_parser().parse_args(cli)
        opts.export_slates.mkdir()
        train._write(opts.export_slates / "receipt.json", receipt)
        train._write(opts.report_json, report)

    monkeypatch.setattr(gate, "_run_replay_runner", issue)
    monkeypatch.setattr(train, "_split", lambda: {})
    monkeypatch.setattr(train, "_source", lambda _: (None, spec))
    monkeypatch.setattr(train, "_plan", lambda *_: plan)
    monkeypatch.setattr(acq, "_bound", lambda _: (tmp_path, {}, None, spec, plan))
    with pytest.raises(ValueError, match="different policy" if fault == "policy" else "degraded"):
        if arm == "vanilla":
            train.export(tmp_path)
        else:
            acq.export(arm)
    assert not (tmp_path / "export").exists()
    assert not (tmp_path / "report.json").exists()
