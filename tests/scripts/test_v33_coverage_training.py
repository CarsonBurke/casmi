"""Coverage selection from signed synthetic observations through training and source audit."""

from __future__ import annotations

import json
from dataclasses import replace

import polars as pl
import pytest
from test_molstore import _full_store
from test_v33_masked_runner import _mixed_masked_inputs
from test_v33_training_slates import _panel

from casmi.cache import CACHE
from casmi.e2s.kpack import PackedSpectra
from casmi.molstore import Heavy3CutMolStore, mol_cache
from casmi.v32.input import load_test_bags
from casmi.v33 import serve_pipeline as serve
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle.run_v33_serve import build_parser
from scripts.v33 import augment_acquisitions as acq
from scripts.v33 import augment_acquisitions_plan as guard
from scripts.v33 import coverage_training as coverage
from scripts.v33 import profile_training_export as profile
from scripts.v33 import train_joint_v33 as trainer
from scripts.v33 import training_slates as train
from scripts.v33.reach_audit import ReachAudit


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    args = _mixed_masked_inputs()
    first, miss, second = args["bags"]
    example = first.scans[0]
    same = [replace(example, ce_ev=(float(energy),)) for energy in [10, 20, 30, 40]]
    extra = replace(example, ce_ev=(55.0,), precursor_mz=161.02, adduct="[M+Na]+")
    first = replace(first, scans=(*same, extra))
    blocked = replace(second, molecule_id="held-back")
    truth = args["curated"].missing_rows[-1]["metric_key"]
    panel = _panel([first, miss, second, blocked], [truth, "Y" * 14, "X" * 14, "W" * 14])
    expected_choices = zip(panel["id"], [[0, 4, 1, 2], [0], [0, 1], [0, 1]], strict=True)
    monkeypatch.setattr(coverage, "ORDINALS", coverage.ordinal_digest(expected_choices))
    base, root = tmp_path / "issued", tmp_path / "coverage"
    inputs = base / "inputs"
    inputs.mkdir(parents=True)
    monkeypatch.setattr(train, "ROOT", base)
    train._raw(panel).write_parquet(inputs / "test.parquet")
    for name in ("seed.pt", "catalogue.json", "references.json"):
        (inputs / name).write_bytes(b"fixed")
    args["bags"] = load_test_bags(inputs / "test.parquet")
    spec = tmp_path / "spec.pt"
    forward = tmp_path / "forward.pt"
    spec.write_bytes(b"spec")
    forward.write_bytes(b"forward")
    monkeypatch.setattr(train, "FORWARD", forward)
    owners = tmp_path / "owners.parquet"
    panel.select(pl.col("owner_id").alias("mol_id"), "key", "fold_id").write_parquet(owners)
    monkeypatch.setattr(train, "OWNERS", owners)
    monkeypatch.setattr(acq, "EPOCH", tmp_path)
    epoch = tmp_path / "scan_meta.parquet"
    panel.select(pl.col("owner_id").alias("mol_id"), pl.col("scan_ids").alias("scan_id")).explode(
        "scan_id", empty_as_null=False
    ).with_columns(pl.format("library-{}", pl.col("scan_id")).alias("lib")).write_parquet(epoch)
    split = dict(inputs_sha256={str(path): train._sha(path) for path in (spec, forward, owners, epoch)})
    monkeypatch.setattr(train, "_split", lambda: split)
    monkeypatch.setattr(train, "_source", lambda _: (panel, spec))
    # This test only has training examples. Consume all of their keys.
    monkeypatch.setattr(train, "_confirm_overlap", lambda split, keys: sum(key is None for key in keys))
    plan = dict(
        split_sha256=train.ARM_A_SHA256,
        allow_promotion=False,
        n_queries=len(panel),
        forward_sha256=train._sha(forward),
        spec2fp_sha256=train._sha(spec),
        provenance=train._provenance(inputs),
    )
    train._write(base / "plan.json", plan)
    digest = train._sha(base / "plan.json")
    monkeypatch.setattr(profile, "PLAN", digest)
    monkeypatch.setattr(profile, "TOTAL", len(panel))
    monkeypatch.setattr(acq, "PLAN", digest)
    monkeypatch.setattr(acq, "ROOT", tmp_path)
    train._write(
        tmp_path / "quarantine.json",
        dict(plan_sha256=digest, excluded=["103"], n_eligible=3, allow_promotion=False, n_owners=4),
    )
    monkeypatch.setattr(guard, "GUARD", train._sha(tmp_path / "quarantine.json"))
    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path / "templates")
    return root, panel, args, spec


def _issue(root, args, spec):
    plan = train.prepare(root, scan_selection=coverage.POLICY)
    assert plan == coverage.signed_plan() and list(root.iterdir()) == [root / "plan.json"]
    opts = build_parser().parse_args(train._cli(root, spec, scan_selection=plan["scan_selection"]))
    assert opts.test_parquet == train.ROOT / "inputs/test.parquet"
    assert opts.export_slates == root / "export"
    _full_store(mol_cache().root, ["CCC"])
    policy = {
        k: getattr(opts, k)
        for k in (
            "scan_selection",
            "max_queries",
            "strict_no_failsafe",
            "pin_ppm_cal",
            "max_candidates",
            "isorefine_max_candidates",
        )
    }
    policy["spec2fp_ckpt"] = str(opts.spec2fp_ckpt)
    capture = serve.ServeSlateCapture(
        export_dir=opts.export_slates,
        training_cache=CACHE.parent.resolve(),
        provenance=dict(plan["provenance"], policy=policy),
    )
    report = serve.run_v33_serving(
        **args,
        output_csv=opts.output_csv,
        chunk_size=2,
        scan_selection=opts.scan_selection,
        slate_capture=capture,
    )
    report["checkpoint_meta"] = dict(used_ema=True, step=0, max_scans_per_bag=4)
    train._write(root / "report.json", report)
    return plan


def test_bound_acquisitions_through_pack_quarantine_and_trainer(baseline):
    root, panel, args, spec = baseline
    _issue(root, args, spec)
    summary = train.pack(root)
    assert summary["guard_sha256"] == guard.GUARD and summary["arm"] == coverage.POLICY
    assert summary["n_quarantined_nonempty"] == 1 and summary["n_train"] == 2 and summary["n_train_hit"] == 1
    dest = root / "packed"
    reach = pl.read_parquet(dest / "reach.parquet")
    first = reach.row(0, named=True)
    assert first["source_ordinals"] == [0, 4, 1, 2]
    assert first["scan_libraries"] == ["library-0", "library-4", "library-1", "library-2"]
    assert first["packed_pmz"] == [first["source_pmz"][i] for i in first["source_ordinals"]]
    assert reach["in_fit"].to_list() == [True, False, True, False]
    assert reach["quarantined"].to_list() == [False, False, False, True]
    manifest = dest / "reach_manifest.json"
    paths = trainer.list_bag_shards([dest / "train"])
    audit = ReachAudit(
        manifest,
        paths,
        4,
        mol_store=Heavy3CutMolStore(mol_cache(), persistent=True),
        spectra_root=root / "export/spectra",
        forward_ckpt=train.FORWARD,
    )
    audit.verify_training_fit()
    bags = [
        b for p in paths for b in trainer.load_joint_bags(p, reach_audit=audit, audit_training_input=True)
    ]
    assert [b.owner_id for b in bags] == ["100", "102"]
    assert audit.finish()["n_misses"] == 1
    table = json.loads(manifest.read_bytes())
    assert table["base_plan_sha256"] == profile.PLAN
    assert table["ordinals_sha256"] == coverage.ORDINALS
    swapped = reach.with_columns(
        pl.when(pl.col("id") == "q1")
        .then(pl.lit([0, 4, 2, 1]))
        .otherwise("source_ordinals")
        .alias("source_ordinals")
    )
    with pytest.raises(ValueError, match="acquisition choices"):
        coverage.check_ledger(table, swapped)
    with pytest.raises(ValueError, match="lineage"):
        acq.verify_fit(manifest, dict(table, base_plan_sha256="other"))
    # Identical parent mass on scans 0 and 1 cannot authenticate a CE swap.
    data = PackedSpectra.load(root / "export/spectra")
    shifted = data.ce.copy()
    shifted[[0, 2]] = shifted[[2, 0]]
    with pytest.raises(ValueError, match="exported ce"):
        coverage.source_ordinals(panel, train.ROOT / "inputs/test.parquet", replace(data, ce=shifted))
    wrong = panel.with_columns(pl.col("scan_ids").list.slice(0, 4))
    with pytest.raises(ValueError, match="ambiguous"):
        coverage.source_ordinals(wrong, train.ROOT / "inputs/test.parquet", data)


def test_preparation_cannot_write_into_baseline_or_diverge_from_issued_plan(baseline):
    root, panel, _, spec = baseline
    with pytest.raises(ValueError, match="separate"):
        train.prepare(train.ROOT / "child", scan_selection=coverage.POLICY)
    expected = train.prepare(root, scan_selection=coverage.POLICY)
    assert train._plan(root, train._split(), panel, spec) == expected
    (root / "plan.json").write_text(json.dumps(dict(expected, base_plan_sha256="replacement")))
    with pytest.raises(ValueError, match="signed baseline"):
        train._plan(root, train._split(), panel, spec)
    (train.ROOT / "inputs/test.parquet").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="baseline measurements"):
        train.prepare(root.parent / "tampered", scan_selection=coverage.POLICY)


def test_altered_source_provenance_never_publishes(baseline):
    root, _, args, spec = baseline
    _issue(root, args, spec)
    (acq.EPOCH / "scan_meta.parquet").write_bytes(b"different")
    with pytest.raises(ValueError):
        train.pack(root)
    assert not (root / "packed").exists()


def test_quarantine_checked_before_issuing_export(baseline):
    root, panel, _, spec = baseline
    train.prepare(root, scan_selection=coverage.POLICY)
    (acq.ROOT / "quarantine.json").write_text("{}")
    with pytest.raises(ValueError):
        train._plan(root, train._split(), panel, spec)
