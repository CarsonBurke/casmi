"""Independent assembly, archive integrity, score-only replay and Rule-4 gate controls."""

import csv
import json
from dataclasses import asdict, replace

import numpy as np
import polars as pl
import pytest
import torch
from test_v33_serve import _make_tiny_joint_model

from casmi.chem import metric_key
from casmi.e2s.kpack import PackedSpectra
from casmi.molstore import mol_cache
from casmi.v32.input import CleanQueryBag, CleanScan
from casmi.v32.retrieval import CuratedCatalogue
from casmi.v33 import serve_pipeline as serve
from casmi.v33.bilateral_packer import TemplateSpectrum
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle import score_v33_slates as scorer
from scripts.kaggle.run_v33_serve import _read_exclusions
from scripts.v33.eval_joint_v33_panel import list_bag_shards, load_bags_and_meta


def _tiny_inputs():
    rows = [
        dict(smiles=s, metric_key=metric_key(s), formula="C7H6O3", exact_mass=138.031694, is_c3=0.0)
        for s in ("O=C(O)c1ccccc1O", "O=C(O)c1ccc(O)cc1", "O=C(O)c1cccc(O)c1")
    ]
    curated = CuratedCatalogue(
        prior_by_mk={},
        prior_by_ik14={},
        missing_masses=np.full(3, 138.031694),
        missing_rows=rows,
    )
    mz = np.array([65.039, 93.034, 121.028, 139.039])
    intens = np.array([0.2, 0.5, 1.0, 0.3])
    scan = CleanScan(
        raw_mzs=mz,
        raw_ints=intens,
        clean_mzs=mz[:-1],
        clean_ints=intens[:-1],
        precursor_mz=139.039,
        adduct="[M+H]+",
        ce_ev=(20.0,),
        instrument="timstof",
    )
    base = CleanQueryBag(
        molecule_id="q1",
        scans=(scan,),
        precursor_mz=139.039,
        neutral_mass=138.0317,
        adduct="[M+H]+",
        instrument="timstof",
        neutral_mass_clusters=(138.0317,),
    )
    bags = [base, replace(base, molecule_id="q2", scans=(replace(scan, ce_ev=(35.0,)), scan))]
    return dict(
        bags=bags,
        joint_model=_make_tiny_joint_model(),
        curated=curated,
        pin_ppm_cal=True,
        use_c3_analog_delta_m=False,
        enable_move_regioisomers=False,
        enable_beam2step=False,
        enable_guided=False,
        workers=1,
        device="cpu",
        strict_no_failsafe=True,
    )


@pytest.fixture
def exported(tmp_path, monkeypatch):
    kwargs = _tiny_inputs()
    model = kwargs["joint_model"]
    ckpt = tmp_path / "joint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "forward_cfg": asdict(model.forward_model.cfg),
            "pairformer_cfg": asdict(model.pairformer.cfg),
            "joint_cfg": asdict(model.joint_cfg),
        },
        ckpt,
    )
    provenance = {"checkpoint_sha256": serve.slate_file_sha256(ckpt)}
    root = tmp_path / "slates"
    capture = serve.ServeSlateCapture(export_dir=root, provenance=provenance)
    path = tmp_path / "no-output.csv"
    with monkeypatch.context() as patch:
        patch.setattr(serve, "score_joint_bags_v33", lambda *a, **k: pytest.fail("export scored candidates"))
        patch.setattr(
            serve, "rank_joint_predictions_top_k", lambda *a, **k: pytest.fail("export ranked candidates")
        )
        report = serve.run_v33_serving(**kwargs, output_csv=path, chunk_size=1, slate_capture=capture)
    assert report["assembly_only"] and not path.exists() and report["output_csv"] is None
    assert report["n_queries"] == 2 and report["n_cands_total"] == 6
    return kwargs, ckpt, root, provenance


def test_independent_blind_roundtrip_with_different_chunking(tmp_path, exported):
    kwargs, ckpt, root, provenance = exported
    raw = tmp_path / "submission.csv"
    signatures = tmp_path / "digests.json"
    report = serve.run_v33_serving(
        **kwargs,
        output_csv=raw,
        chunk_size=2,
        slate_capture=serve.ServeSlateCapture(digest_path=signatures, provenance=provenance),
    )
    assert not report["assembly_only"] and raw.exists()
    receipt = scorer.verify_export(root, ckpt)
    chosen = [("q1", "a"), ("q2", "b")]
    assert gate._semantic_parity(chosen, receipt, json.loads(signatures.read_text()))["passed"]
    bags, metas = load_bags_and_meta(list_bag_shards([root]))
    assert [b.scan_ids.tolist() for b in bags] == [[0], [1, 2]]
    assert all(b.target == -1 and not np.any(m["is_true"]) for b, m in zip(bags, metas, strict=True))
    assert all(b.cand_phys_extra.shape == (3, 12) and b.ctx_feat.shape == (3, 24) for b in bags)
    assert PackedSpectra.load(root / "spectra").ce[:, 0].tolist() == [20.0, 35.0, 20.0]
    scores_dir = tmp_path / "offline"
    scorer.main(
        [
            "--export-dir",
            str(root),
            "--joint-ckpt",
            str(ckpt),
            "--output-dir",
            str(scores_dir),
            "--device",
            "cpu",
            "--check-serving",
        ]
    )
    checks = json.loads((scores_dir / "summary.json").read_text())["checks"]
    with raw.open() as f:
        for row in csv.DictReader(f):
            check = checks[row["molecule_id"]]
            assert check["eval_top25"] == [metric_key(s) for s in row["smiles"].split(";")[:3]]
            assert check["same_slate_ov25"] == 3 / 25
    scores = pl.read_parquet(scores_dir / "scores_*.parquet")
    assert "is_true" not in scores.columns and scores.height == 6
    assert "issued_key" in scores.columns
    assert scorer.verify_export(root, ckpt) == receipt


def test_ordered_digest_covers_slots_templates_raw_and_packed_scans(exported):
    _, ckpt, root, _ = exported
    bags, metas = load_bags_and_meta(list_bag_shards([root]))
    bag, meta = bags[1], metas[1]
    rows = dict(mol_cache(root / "molstore").index().collect().iter_rows())
    spectra = PackedSpectra.load(root / "spectra")
    original = scorer.verify_export(root, ckpt)["digests"][bag.owner_id]

    def digest(b=bag, m=meta, s=spectra):
        return serve.semantic_slate_digest(b, m, s, rows)

    assert digest() == original
    with pytest.raises(ValueError, match="molecule row"):
        digest(replace(bag, cand_mc_rows=bag.cand_mc_rows[::-1]))
    # A consistent permutation of all slots changes no candidate set, but must change the digest.
    perm_bag = replace(
        bag,
        **{
            k: getattr(bag, k)[::-1]
            for k in (
                "cand_mc_rows",
                "formula_ids",
                "cand_ik14",
                "cand_phys_extra",
                "ctx_feat",
                "is_gen",
            )
        },
    )
    perm_meta = dict(
        meta,
        **{
            k: meta[k][::-1]
            for k in (
                "smiles",
                "metric_keys",
                "issued_keys",
                "formulas",
                "is_true",
                "is_c3",
                "c1_sim_max",
            )
        },
        c3_routes={k: v[::-1] for k, v in meta["c3_routes"].items()},
    )
    assert digest(perm_bag, perm_meta) != original
    assert digest(m=dict(meta, issued_keys=meta["issued_keys"][::-1])) != original
    assert digest(m=dict(meta, c3_routes=dict(meta["c3_routes"], ADM=np.ones(3, dtype=np.int8)))) != original
    assert digest(replace(bag, ctx_feat=bag.ctx_feat + 1)) != original
    assert digest(replace(bag, cand_phys_extra=bag.cand_phys_extra + 1)) != original
    assert digest(replace(bag, scan_raw_mz=[a + 1 for a in bag.scan_raw_mz])) != original
    assert digest(replace(bag, scan_ids=bag.scan_ids[::-1])) != original
    assert digest(s=replace(spectra, w=spectra.w + 1)) != original
    tpl = TemplateSpectrum(np.ones(1), np.ones(1), 100.0, 0.8, 39.0, np.ones((1, 3)))
    assert digest(replace(bag, templates=[tpl])) != digest(
        replace(bag, templates=[replace(tpl, sketch=tpl.sketch * 2)])
    )
    with pytest.raises(ValueError, match="unlabelled"):
        digest(replace(bag, target=1))


def test_refuses_tampered_shards_inputs_and_reused_output(tmp_path, exported):
    _, ckpt, root, _ = exported
    other = tmp_path / "other.pt"
    other.write_bytes(b"different")
    with pytest.raises(ValueError, match="Checkpoint"):
        scorer.verify_export(root, other)
    with pytest.raises(FileExistsError):
        serve.ServeSlateCapture(export_dir=root)
    receipt = scorer.verify_export(root, ckpt)
    for p in [
        root / "issued_keys.parquet",
        root / "spectra/w.npy",
        *list_bag_shards([root]),
        next((root / "molstore").rglob("*.bin")),
    ]:
        original = p.read_bytes()
        p.write_bytes(original + b"spoiled")
        with pytest.raises(ValueError, match="digest mismatch"):
            scorer.verify_export(root, ckpt)
        p.write_bytes(original)
    bags, metas = load_bags_and_meta(list_bag_shards([root]))
    metas[0]["issued_keys"].reverse()
    with pytest.raises(ValueError, match="semantic"):
        scorer._check_shard(
            bags, metas, mol_cache(root / "molstore"), PackedSpectra.load(root / "spectra"), receipt
        )
    (root / "bags_shard_99999.pt").touch()
    with pytest.raises(ValueError, match="unexpected file"):
        scorer.verify_export(root, ckpt)


def test_semantic_parity_cannot_pass_from_rankings_alone():
    chosen = [(f"{group}-{i}", group) for group in gate._REPLAY_GROUPS for i in range(10)]
    keys = [str(i) for i in range(25)]
    served = {uid: keys for uid, _ in chosen}
    checks = {
        uid: dict(
            eval_top25=keys,
            eval_all_mks=keys,
            same_slate_ov25=1.0,
            same_slate_top1=1.0,
            same_slate_max_abs_diff=0.0,
        )
        for uid in served
    }
    assert all(s["passed"] for s in gate._ranking_parity(chosen, checks, served))
    hashes = dict.fromkeys(served, "a" * 64)
    exported = dict(
        version=1, assembly_only=True, roster=list(served), digests=hashes, provenance={"test": "a"}
    )
    raw = dict(exported, assembly_only=False)
    assert gate._semantic_parity(chosen, exported, raw)["passed"]
    changed = dict(raw, digests=dict(hashes, **{chosen[0][0]: "b" * 64}))
    result = gate._semantic_parity(chosen, exported, changed)
    assert not result["passed"] and result["mismatches"] == [chosen[0][0]]
    with pytest.raises(ValueError, match="independent"):
        gate._semantic_parity(chosen, exported, exported)
    with pytest.raises(ValueError, match="policies"):
        gate._semantic_parity(chosen, exported, dict(raw, provenance={"test": "b"}))
    with pytest.raises(ValueError, match="roster"):
        gate._semantic_parity(chosen, exported, dict(raw, roster=list(served)[::-1]))


def test_masks_only_accept_exact_unlabelled_reference_rows(tmp_path):
    path = tmp_path / "mask.json"
    path.write_text('{"q": [1, 2]}')
    assert _read_exclusions(path, ["q"], 3)["q"].tolist() == [1, 2]
    for bad in ({"q": [1, 1]}, {"q": [3]}, {"q": [-1]}, {"q": [True]}, {"q": ["truth"]}, {"other": [1]}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            _read_exclusions(path, ["q"], 3)


@pytest.mark.parametrize("disable_alt_hyps", [False, True])
@pytest.mark.parametrize(
    "wrong_input,legacy_same,legacy_raw",
    [(False, True, True), (True, True, True), (False, False, True), (False, True, False)],
)
def test_rule4_orchestration_checks_inputs_and_keeps_historical_gate(
    tmp_path,
    monkeypatch,
    wrong_input,
    legacy_same,
    legacy_raw,
    disable_alt_hyps,
):
    """Perfect production ranks cannot compensate for changed inputs or either archive failure."""
    chosen = [(f"{group}-{i}", group) for group in gate._REPLAY_GROUPS for i in range(10)]
    uids = [u for u, _ in chosen]
    (tmp_path / "panel_meta.json").write_text('{"truth_key_by_uid": "forbidden"}')
    monkeypatch.setattr(gate, "_select_30_stratified_uids", lambda _: chosen)
    monkeypatch.setattr(gate, "_write_raw_test_parquet", lambda *args: None)
    monkeypatch.setattr(gate, "_reference_exclusions", lambda *args: dict.fromkeys(uids, []))
    monkeypatch.setattr(gate, "metric_key", lambda x: x)
    stage = tmp_path / "zip"
    ds = tmp_path / "dataset"
    top = [str(i) for i in range(25)]
    assembly_trace = dict.fromkeys(gate._ASSEMBLY, "1" * 64)
    assembly_trace.update(
        reference_rows=gate.mask_digest([]),
        issued_slots=gate.fingerprint(top),
        issued_set=gate.fingerprint(sorted(top)),
        n_base=25,
        n_added=0,
    )
    model_trace = dict.fromkeys(gate._MODEL, "2" * 64)
    model_trace.update(fast_kernels=True, precision="none")
    order = []

    def fake_runner(python, src, runner, args, work):
        from pathlib import Path

        from scripts.kaggle.run_v33_serve import build_parser

        cli = build_parser().parse_args(args)
        assert cli.audit_stages and cli.strict_no_failsafe and cli.pin_ppm_cal
        assert cli.disable_alt_hyps is disable_alt_hyps
        assert json.loads(cli.reference_exclusions.read_text()) == dict.fromkeys(uids, [])
        assembly = cli.export_slates is not None
        order.append("assembly" if assembly else "raw")
        digests = dict.fromkeys(uids, "a" * 64)
        if assembly:
            assert src == gate._WT_ROOT / "src"
            cli.export_slates.mkdir()
            dest = cli.export_slates / "receipt.json"
        else:
            assert src == stage and runner == ds / "run_v33_serve.py"
            assert not any(Path(a).name in {"export", "offline", "historical"} for a in args)
            dest = cli.slate_digests
            if wrong_input:
                digests[uids[0]] = "b" * 64
            with cli.output_csv.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(["molecule_id", "smiles"])
                writer.writerows((uid, ";".join(top)) for uid in uids)
        dest.write_text(
            json.dumps(
                dict(
                    version=1,
                    roster=uids,
                    digests=digests,
                    trace=dict(
                        assembly=dict.fromkeys(uids, assembly_trace),
                        model={} if assembly else dict.fromkeys(uids, model_trace),
                    ),
                    assembly_only=assembly,
                    provenance={"test": "fixture", "policy": {"disable_alt_hyps": disable_alt_hyps}},
                )
            )
        )
        cli.report_json.write_text(
            json.dumps(
                dict(
                    assembly_only=assembly,
                    output_csv=None if assembly else str(cli.output_csv),
                    disable_alt_hyps=disable_alt_hyps,
                    n_alt_pass1=0 if disable_alt_hyps else 20,
                    errors=[],
                    n_queries=len(uids),
                    n_fallbacks=0,
                    n_fp32_fallbacks=0,
                    n_deadline_skips=0,
                )
            )
        )
        return 0.0

    def fake_scorer(command, log, env):
        from pathlib import Path

        dest = Path(command[command.index("--output-dir") + 1])
        dest.mkdir()
        historical = "--historical-bags" in command
        order.append("historical" if historical else "offline")
        assert ("--export-dir" in command) != historical
        if not historical:
            assert "--historical-uids" not in command
            assert "--historical-keys" not in command
        ref = [f"other{i}" for i in range(25)] if historical and not legacy_raw else top
        checks = dict.fromkeys(
            uids,
            dict(
                eval_top25=ref,
                eval_all_mks=ref,
                eval_slots=ref,
                serve_top25=ref,
                serve_trace=model_trace,
                panel_trace=dict(model_trace, fast_kernels=False),
                packed={k: assembly_trace[k] for k in gate._PACKED},
                same_slate_ov25=float(not historical or legacy_same),
                same_slate_top1=1.0,
                same_slate_max_abs_diff=0.0,
            ),
        )
        digest = None if historical else serve.slate_file_sha256(dest.parent / "export/receipt.json")
        (dest / "summary.json").write_text(json.dumps({"checks": checks, "receipt_sha256": digest}))

    monkeypatch.setattr(gate, "_run_replay_runner", fake_runner)
    monkeypatch.setattr(gate, "_run_replay_child", fake_scorer)
    result = gate._run_rule4_parity_30q(
        stage,
        ds,
        tmp_path,
        tmp_path,
        tmp_path / "legacy",
        tmp_path,
        tmp_path,
        python_bin="unused",
        disable_alt_hyps=disable_alt_hyps,
    )
    assert order == ["assembly", "offline", "raw", "historical"]
    assert result["passed"] is (not wrong_input and legacy_same and legacy_raw)
    assert result["current_policy_passed"] is (not wrong_input)
    assert result["historical_panel_passed"] is (legacy_same and legacy_raw)
    assert result["masked_c3_covered"] is False
    assert result["semantic_input_parity"]["passed"] is (not wrong_input)
    assert result["historical_same_slate_scorer_parity"]["passed"] is legacy_same
    assert result["historical_raw_parity"]["mean_top25_overlap"] == float(legacy_raw)
    assert result["raw_e2e_parity"]["mean_top25_overlap"] == 1


def test_partial_replay_cannot_report_success(tmp_path, monkeypatch):
    with gate.zipfile.ZipFile(tmp_path / "casmi_src.zip", "w"):
        pass
    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path)
    monkeypatch.setattr(
        gate, "_verify_contracts_isolated", lambda *args, **kw: {"passed": True, "ckpt_meta": {"step": 5}}
    )
    monkeypatch.setattr(
        gate.sys,
        "argv",
        [
            "gate2",
            "--dataset-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path),
            "--skip-rule4",
            "--skip-stress",
            "--skip-raw-e2e",
        ],
    )
    assert gate.main() == 1
    report = json.loads((tmp_path / "gate2_summary.json").read_text())
    assert report["requested_passed"] and not report["all_passed"] and not report["allow_promotion"]
