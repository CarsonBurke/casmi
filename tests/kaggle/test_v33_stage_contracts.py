"""Exercise the physical release and Kaggle adapter, using only synthetic inputs."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
import torch
from test_v33_confirm_pair import _checkpoint
from test_v33_serve import _make_tiny_joint_model

from casmi.v33 import serve_pipeline as serving
from casmi.v33.validation_gates import check_all_validation_gates, checkpoint_gate_failures
from kaggle.v33_joint import casmi_v33_joint as kernel
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle import run_v33_serve as runner
from scripts.kaggle import stage_v33_joint as stage


@pytest.mark.slow(reason="Build and import the actual staged source tree in a fresh isolated interpreter")
def test_isolated_package_loads_model_and_scores_fresh_drawings(tmp_path):
    tree = Path(__file__).resolve().parents[2]
    src = tmp_path / "isolated"
    archive = tmp_path / "casmi_src.zip"
    runner = tmp_path / "run_v33_serve.py"
    head = stage._git_head(tree)
    stage.build_v33_casmi_src_zip(tree, archive, head, from_git_head=False)
    stage._export_v33_runner(tree, runner, head, from_git_head=False)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(src)

    model = _make_tiny_joint_model()
    ckpt = tmp_path / "tiny.pt"
    torch.save(
        {
            "ema_model_state_dict": model.state_dict(),
            "forward_cfg": asdict(model.forward_model.cfg),
            "pairformer_cfg": asdict(model.pairformer.cfg),
            "joint_cfg": asdict(model.joint_cfg),
            "step": 1,
        },
        ckpt,
    )
    probe = """
import sys, runpy
from pathlib import Path
sys.path = [str(Path('isolated').resolve())] + [p for p in sys.path if '/src' not in p and '.worktrees' not in p]
import casmi
assert Path(casmi.__file__).resolve().is_relative_to(Path('isolated').resolve())
ns = runpy.run_path('run_v33_serve.py')
from casmi.c3gen.isorefine_serve import IsoRefineServeRunner
from casmi.retrieval.reflib_v2 import Reflib
from casmi.v33.serve_pipeline import ServeMolCache, load_joint_v33_checkpoint
from casmi.v32.input import CleanQueryBag, CleanScan
from casmi.chem import metric_key
import numpy as np
model, ads, meta = load_joint_v33_checkpoint('tiny.pt', device='cpu')
smiles = 'O=C(O)c1ccccc1O'
key = metric_key(smiles)
curated = ns['CuratedCatalogue'](
    prior_by_mk={}, prior_by_ik14={}, missing_masses=np.array([138.031694]),
    missing_rows=[dict(smiles=smiles, metric_key=key, formula='C7H6O3', exact_mass=138.031694, is_c3=0.)],
)
mz = np.array([65.039, 93.034, 121.028])
w = np.array([0.2, 0.5, 1.])
scan = CleanScan(
    raw_mzs=mz, raw_ints=w, clean_mzs=mz, clean_ints=w, precursor_mz=139.039,
    adduct='[M+H]+', ce_ev=(20.,), instrument='timstof',
)
bag = CleanQueryBag(molecule_id='q1', scans=(scan,), precursor_mz=139.039, neutral_mass=138.0317,
                    adduct='[M+H]+', instrument='timstof', neutral_mass_clusters=(138.0317,))
rep = ns['run_v33_serving'](
    bags=[bag], joint_model=model, curated=curated, pin_ppm_cal=True,
    output_csv=Path('submission.csv'), use_c3_analog_delta_m=False, enable_move_regioisomers=False,
    enable_beam2step=False, enable_guided=False, workers=1, device='cpu', strict_no_failsafe=True,
)
assert rep['n_queries'] == 1 and rep['n_cands_total'] == 1 and rep['n_fallbacks'] == 0
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", probe],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=dict(
            os.environ,
            CASMI_SRC=str(src),
            CASMI_CACHE_ROOT=str(tmp_path / "cache"),
            PYTHONPATH="",
            CUDA_VISIBLE_DEVICES="",
            NUMBA_CACHE_DIR=str(tmp_path / "numba"),
        ),
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert gate.validate_submission_csv(tmp_path / "submission.csv", expected_n_bags=1)["passed"]


def _fake_top(mid: str) -> str:
    return ";".join(f"{mid}_{i}" for i in range(25))


@pytest.mark.parametrize("scan_selection", [None, "coverage-v1"])
@pytest.mark.parametrize(
    "disable_alt_hyps,physics", [(False, None), (True, None), (False, "observed-ion-v1")]
)
def test_kaggle_shards_keep_the_exact_serving_batches_and_raw_order(
    tmp_path, monkeypatch, scan_selection, disable_alt_hyps, physics
):
    mids = [f"m{i}" for i in range(69)]
    raw, output = tmp_path / "test.parquet", tmp_path / "submission.csv"
    pl.DataFrame({"molecule_id": mids + mids, "scan": range(138)}).write_parquet(raw)
    monkeypatch.setattr(kernel, "TREE", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    seen = {}
    index = tmp_path / "data/e2s/isomers"
    templates = tmp_path / "templates"
    parser = runner.build_parser()
    gate_args = vars(
        parser.parse_args(
            gate._v33_cli_args(
                tmp_path,
                templates,
                tmp_path,
                raw,
                output,
                tmp_path / "report.json",
                scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps, precursor_physics=physics,
            )
        )
    )

    def fake_worker(cmd, *, env, stdout, stderr):
        cli = parser.parse_args(cmd[2:])
        for k, value in gate_args.items():
            if k not in ("output_csv", "test_parquet", "report_json"):
                assert getattr(cli, k) == value, k
        shard = pl.read_parquet(cli.test_parquet)
        ids = shard["molecule_id"].unique(maintain_order=True).to_list()
        assert shard["molecule_id"].to_list() == ids + ids
        seen[env["CUDA_VISIBLE_DEVICES"]] = ids
        kernel._publish([(mid, _fake_top(mid)) for mid in ids], cli.output_csv)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(kernel, "subprocess", SimpleNamespace(run=fake_worker, STDOUT=subprocess.STDOUT))
    kernel._run_sharded_inference(
        runner_script=tmp_path / "runner.py",
        scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps, precursor_physics=physics,
        assets_dir=tmp_path,
        joint_ckpt_path=tmp_path / "joint_v33.pt",
        reflib_v2_path=tmp_path / "reflib_v2",
        templates_store_path=templates,
        a1_priors_path=tmp_path / "a1_priors_u8.npy",
        isomers_dir=index,
        morgan2_dir=index,
        test_pq=raw,
        out_csv=output,
        env={"CUDA_VISIBLE_DEVICES": "3,1"},
        strict_no_failsafe=True,
    )
    assert seen == {"3": mids[:32] + mids[64:], "1": mids[32:64]}
    assert kernel._read_predictions(output, mids) == {mid: _fake_top(mid) for mid in mids}
    assert kernel._shard_rosters(mids[:30], 2) == [mids[:30]]
    assert kernel._shard_rosters(mids, 0) == [mids]


def test_aggregation_only_pads_the_explicit_commit_stub(tmp_path):
    raw, out, sample = [tmp_path / f"{s}.csv" for s in ("raw", "submission", "sample")]
    sample.write_text("molecule_id,smiles\nq2,placeholder\nq1,placeholder\n")
    kernel._publish([("q1", _fake_top("q1"))], raw)
    with pytest.raises(ValueError, match="cannot pad"):
        kernel._write_aligned_submission(raw, sample, out)
    assert not out.exists()
    assert kernel._write_aligned_submission(raw, sample, out, commit_stub=True) == 2
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert [r["molecule_id"] for r in rows] == ["q2", "q1"]
    assert rows[1]["smiles"] == _fake_top("q1")
    for ids in (["q1", "q1"], ["q1", "q3"]):
        kernel._publish([(uid, _fake_top(uid)) for uid in ids], raw)
        with pytest.raises(ValueError):
            kernel._write_aligned_submission(raw, sample, out)
    kernel._publish([("q1", "C;O")], raw)
    with pytest.raises(ValueError, match="width"):
        kernel._read_predictions(raw)


def test_gate2_rejects_same_count_wrong_ids(tmp_path, monkeypatch):
    raw = tmp_path / "raw.parquet"
    pl.DataFrame({"molecule_id": ["a", "b", "a", "c"]}).write_parquet(raw)
    monkeypatch.setattr(gate, "metric_key", lambda s: s)

    def child(python, src, runner_path, cli, work):
        opts = runner.build_parser().parse_args(cli)
        assert opts.max_queries == 2
        kernel._publish([(uid, _fake_top(uid)) for uid in ("a", "c")], opts.output_csv)
        opts.report_json.write_text(
            json.dumps(
                dict(
                    n_fallbacks=0,
                    n_fp32_fallbacks=0,
                    n_deadline_skips=0,
                    n_queries=2,
                    errors=[],
                    assembly_only=False,
                    total_wall_s=0.05,
                )
            )
        )
        return 0.05

    monkeypatch.setattr(gate, "_run_replay_runner", child)
    result = gate._run_e2e_raw_parquet(
        tmp_path,
        tmp_path,
        tmp_path,
        tmp_path,
        raw,
        tmp_path,
        max_queries=2,
        python_bin="fixture",
    )
    assert not result["passed"] and not result["validation"]["roster_matches"]


def _release(tmp_path):
    core = tmp_path / "assets"
    src = core / "casmi_src"
    templates = tmp_path / "sketches"

    def files(root, names):
        result = {}
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture")
            result[name] = stage._sha256_file(path)
        return result

    assets = files(
        core,
        [
            "joint_v33.pt",
            "spec2fp_v4_final.pt",
            "curated_prior_v2.parquet",
            "curated_missing_structures_v2.parquet",
            "brics_synthon_index.pkl",
            "isorefine_v11/best.pt",
            "isorefine_v11/specuni_ema_stage2b.pt",
            "a1_priors_u8.npy",
            "commit_stub_heavy_stress.parquet",
            "wheels/runtime.whl",
        ],
    )
    release = dict(
        schema_version="v33_joint_release.v2",
        from_git_head=True,
        git_head="fixture",
        casmi_src_files=files(src, ["git_sha.txt", "casmi/__init__.py"]),
        run_v33_serve_sha256=files(core, ["run_v33_serve.py"])["run_v33_serve.py"],
        joint_ckpt_sha256=assets["joint_v33.pt"],
        joint_ckpt_meta={"step": 1, "used_ema": True},
        asset_files=assets,
        reflib_v2_files=files(core / "reflib_v2", ["precursor_mz.npy"]),
        templates_store_files=files(templates, ["frag_sketch_32.npy"]),
    )
    (core / kernel.MANIFEST_NAME).write_text(json.dumps(release))
    return core, templates, src


def test_materialized_release_binds_auxiliary_assets_and_expanded_source(tmp_path):
    release = _release(tmp_path)
    core, sketches, src = release
    assert kernel.verify_release(*release, competition=True)
    for path in (
        src / "casmi/__init__.py",
        core / "run_v33_serve.py",
        core / "spec2fp_v4_final.pt",
        core / "wheels/runtime.whl",
        core / "isorefine_v11/best.pt",
        core / "reflib_v2/precursor_mz.npy",
        sketches / "frag_sketch_32.npy",
    ):
        path.write_text("changed")
        with pytest.raises(ValueError, match="digest"):
            kernel.verify_release(*release, competition=True)
        path.write_text("fixture")
    stale = core / "reflib_v2/unused.npy"
    stale.touch()
    with pytest.raises(ValueError, match="inventory"):
        kernel.verify_release(*release)
    stale.unlink()
    file = core / kernel.MANIFEST_NAME
    manifest = json.loads(file.read_text())
    file.write_text(json.dumps(manifest | {"schema_version": manifest["schema_version"] + ".diagnostic"}))
    assert not kernel.verify_release(*release)
    with pytest.raises(ValueError, match="Diagnostic"):
        kernel.verify_release(*release, competition=True)
    for update in (
        {"from_git_head": False},
        {"templates_store_files": {"frag_sketch_32.npy": "size:7"}},
        {"joint_ckpt_meta": {"used_ema": True, "step": 0}},
        {"joint_ckpt_meta": {"used_ema": False, "step": 1}},
        {"joint_ckpt_meta": {"used_ema": True, "step": 1, "gates_passed": False}},
        {"joint_ckpt_meta": {"used_ema": True, "step": 1, "failed_gates": ["swap"]}},
    ):
        file.write_text(json.dumps(manifest | update))
        with pytest.raises(ValueError):
            kernel.verify_release(*release, competition=True)


def test_git_archive_uses_one_revision_for_import_graph_and_code(tmp_path):
    repo = tmp_path / "tree"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    package = repo / "src/casmi"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "base.py").write_text("value = 7\n")
    entry = repo / "scripts/kaggle/run_v33_serve.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("from casmi.base import value\n")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "Fixture",
    )
    head = git("rev-parse", "HEAD")
    entry.write_text("from casmi.dirty import value\n")
    (package / "dirty.py").write_text("value = 4\n")
    archive = tmp_path / "casmi_src.zip"
    stage.build_v33_casmi_src_zip(repo, archive, head)
    with zipfile.ZipFile(archive) as z:
        assert z.read("casmi/base.py") == b"value = 7\n"
        assert "casmi/dirty.py" not in z.namelist()
    with pytest.raises(subprocess.CalledProcessError):
        stage._export_v33_runner(repo, tmp_path / "runner.py", "no-such-revision")
    stage._reflink_copy(entry, entry)
    assert entry.is_file()


def test_checkpoint_preserves_adduct_order_and_rejects_parameter_collisions(tmp_path):
    model = _make_tiny_joint_model()
    ckpt = tmp_path / "joint.pt"
    adducts = serving.CANONICAL_ADDUCT_VOCAB
    payload = {
        "ema_model_state_dict": model.state_dict(),
        "forward_cfg": dict(asdict(model.forward_model.cfg), adducts=adducts),
        "pairformer_cfg": asdict(model.pairformer.cfg),
        "joint_cfg": asdict(model.joint_cfg),
        "step": 1,
    }
    torch.save(payload | {"adducts": adducts[::-1]}, ckpt)
    with pytest.raises(ValueError, match="adduct index order"):
        serving.load_joint_v33_checkpoint(ckpt, device="cpu")
    with pytest.raises(ValueError, match="duplicate"):
        serving._strip_compiled_prefix({"x": torch.tensor(1), "_orig_mod.x": torch.tensor(2)})


def test_missing_requested_models_and_shifted_row_counts_are_fatal(tmp_path):
    opts = runner.build_parser().parse_args(["--spec2fp-ckpt", str(tmp_path / "missing")])
    with pytest.raises(FileNotFoundError, match="spec2fp"):
        runner._check_requested_assets(opts)
    opts = runner.build_parser().parse_args(["--isomers-index-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="incomplete"):
        runner._check_isomer_rows(opts, None)
    import numpy as np

    retriever = SimpleNamespace(
        ik14=["A", "B"],
        group_off=[0, 2],
        smiles_off=[0, 1, 2],
        a1_u8=np.zeros((2, 6), dtype=np.uint8),
        fp_u64=np.zeros((1, 32), dtype=np.uint64),
    )
    with pytest.raises(ValueError, match="Morgan2"):
        runner._check_isomer_rows(opts, retriever)
    retriever.fp_u64 = np.zeros((2, 32), dtype=np.uint64)
    runner._check_isomer_rows(opts, retriever)
    retriever.a1_u8 = retriever.a1_u8[:1]
    with pytest.raises(ValueError, match="Prior"):
        runner._check_isomer_rows(opts, retriever)


def test_joint_gates_belong_to_the_exact_checkpoint():
    last, _ = _checkpoint()
    final = last["history"][-1]
    assert checkpoint_gate_failures(last) == []  # Earlier failure does not condemn a later pass.
    assert checkpoint_gate_failures(last | {"step": 21})
    assert checkpoint_gate_failures(last | {"epoch": 3})
    assert checkpoint_gate_failures(last | {"gates_passed": False})
    assert checkpoint_gate_failures(last | {"history": [final, {"epoch": 2, "steps": 20}]})
    args = {"k_grad_max_auroc": 0.52, "swap_max_auroc": 0.52, "rival_bias_max_nats": 0.15}
    assert checkpoint_gate_failures(last | {"history": [], "training_args": args})
    assert checkpoint_gate_failures({"epoch": 0, "step": 0, "init_from_forward_ckpt": "seed.pt"}) is None
    assert checkpoint_gate_failures({"epoch": 4, "step": 10, "history": [{"loss": 2.0}]}) is None
    assert checkpoint_gate_failures(final) == []  # best.pt has its own top-level report.
    assert checkpoint_gate_failures(final | {"failed_gates": ["swap"]})
    final["val"]["joint_sf_swap"]["ll_total"]["passed"] = False
    assert checkpoint_gate_failures(final)  # A stale pass cannot overrule the underlying report.


def _trainer_checkpoint():
    ckpt, _ = _checkpoint(step=3350)
    ckpt["training_args"].update(k_grad_max_auroc=0.52, swap_max_auroc=0.52, rival_bias_max_nats=0.15)
    report = ckpt["history"][-1]["val"]
    report["k_grad_probe_auc"].update(
        train_mode_tested=True, per_key_diff={"ll_fwd": 0.0}, pre_sub_max_abs_diff=0.0, pre_sub_max_abs_limit=0.01
    )
    swap = report["joint_sf_swap"]
    swap.update(n_matched_bags=7, n_pairs=7)
    for name in ("ll_total", "ll_phys"):
        swap[name]["n_pairs"] = 7
    report["train_truth_rival_bias"].update(n_seen_rivals=10, n_unseen_rivals=40)
    return ckpt


@pytest.mark.parametrize(
    "arg,section,limit,relaxed",
    [
        ("swap_max_auroc", "joint_sf_swap", "max_auroc_threshold", 0.8),
        ("rival_bias_max_nats", "train_truth_rival_bias", "max_bias_threshold_nats", 0.5),
        ("k_grad_max_auroc", "k_grad_probe_auc", "max_auroc_threshold", 0.6),
    ],
)
def test_staging_rejects_relaxed_or_unbound_limits_even_when_rounded_values_pass(arg, section, limit, relaxed):
    ckpt = _trainer_checkpoint()
    final = ckpt["history"][-1]
    args = ckpt["training_args"]
    metrics = final["val"][section]
    best = {"training_args": args, **final}
    args[arg] = relaxed
    assert checkpoint_gate_failures(ckpt) and checkpoint_gate_failures(best)
    metrics[limit] = relaxed
    assert check_all_validation_gates(final["val"]) == (True, [])
    assert checkpoint_gate_failures(ckpt) and checkpoint_gate_failures(best)
    del args[arg]
    assert checkpoint_gate_failures(ckpt)


@pytest.mark.parametrize("head", ["ll_phys", "ll_total"])
@pytest.mark.parametrize("metric", ["overall_auroc", "per_bag_auroc", "same_formula_auroc"])
def test_both_swap_heads_recheck_every_measurement(head, metric):
    ckpt = _trainer_checkpoint()
    scores = ckpt["history"][-1]["val"]["joint_sf_swap"][head]
    scores[metric] = 0.52
    assert checkpoint_gate_failures(ckpt) == []
    for bad in (0.5201, -0.01, float("nan"), float("inf"), None):
        scores[metric] = bad
        assert checkpoint_gate_failures(ckpt)


@pytest.mark.parametrize(
    "path,bad",
    [
        ("k_grad_probe_auc.probe_auroc", 0.53),
        ("k_grad_probe_auc.max_abs_diff", float("nan")),
        ("k_grad_probe_auc.pre_sub_max_rel_diff", 0.051),
        ("k_grad_probe_auc.pre_sub_max_abs_diff", float("inf")),
        ("k_grad_probe_auc.per_key_diff", {}),
        ("train_truth_rival_bias.mean_bag_bias_nats", 0.1501),
        ("train_truth_rival_bias.mean_bag_bias_nats", -0.1501),
        ("train_truth_rival_bias.mean_bag_bias_nats", float("nan")),
        ("train_truth_rival_bias.n_compared_bags", 0),
        ("train_truth_rival_bias.n_seen_rivals", 0),
        ("joint_sf_swap.ll_total.same_formula_n_pairs", 0),
        ("joint_sf_swap.ll_phys.same_formula_n_pairs", True),
        ("joint_sf_swap.n_matched_bags", 0),
        ("eval.full_total.n_scored", 0),
    ],
)
def test_positive_flags_cannot_qualify_invalid_or_vacuous_evidence(path, bad):
    ckpt = _trainer_checkpoint()
    row = ckpt["history"][-1]["val"]
    *parts, field = path.split(".")
    for key in parts:
        row = row[key]
    row[field] = bad
    assert checkpoint_gate_failures(ckpt)


def test_accepts_inclusive_and_stricter_limits():
    ckpt = _trainer_checkpoint()
    report = ckpt["history"][-1]["val"]
    report["train_truth_rival_bias"]["mean_bag_bias_nats"] = -0.15
    report["k_grad_probe_auc"].update(probe_auroc=0.52, pre_sub_max_abs_diff=0.1, pre_sub_max_rel_diff=0.05)
    assert checkpoint_gate_failures(ckpt) == []
    ckpt["training_args"]["swap_max_auroc"] = report["joint_sf_swap"]["max_auroc_threshold"] = 0.51
    assert checkpoint_gate_failures(ckpt) == []
    report["joint_sf_swap"]["ll_phys"]["per_bag_auroc"] = 0.515
    assert checkpoint_gate_failures(ckpt)


@pytest.mark.slow(reason="Assemble a synthetic release from git and run isolated Gate-2 contracts")
@pytest.mark.parametrize(
    "scan_selection,disable_alt_hyps,format_name",
    [
        (None, False, "legacy"),
        ("coverage-v1", False, "best"),
        (None, False, "ion"),
        ("coverage-v1", True, "last"),
        (None, False, "failed"),
    ],
)
def test_git_stage_release_and_gate2_use_identical_checkpoint_and_assets(
    tmp_path, monkeypatch, scan_selection, disable_alt_hyps, format_name
):
    import numpy as np

    model = _make_tiny_joint_model()
    ckpt = tmp_path / "trained.pt"
    saved = _trainer_checkpoint()
    final = saved["history"][-1]
    physics = "observed-ion-v1" if format_name == "ion" else None
    metadata = {"step": saved["step"], "epoch": saved["epoch"]}
    if format_name != "legacy":
        metadata["training_args"] = saved["training_args"]
    if physics:
        metadata["training_args"]["precursor_physics"] = physics
        metadata["reach_manifest_sha256"] = "1" * 64
        model.joint_cfg = replace(model.joint_cfg, precursor_physics=physics)
    if format_name in ("best", "ion"):
        metadata.update({k: final[k] for k in ("val", "gates_passed", "failed_gates")})
    elif format_name in ("last", "failed"):
        metadata["history"] = saved["history"]
        if format_name == "failed":
            # A trainer configured with a permissive limit can legitimately record a pass.
            swap = final["val"]["joint_sf_swap"]
            saved["training_args"]["swap_max_auroc"] = swap["max_auroc_threshold"] = 0.8
            swap["ll_total"]["same_formula_auroc"] = 0.623
            assert check_all_validation_gates(final["val"]) == (True, [])
    torch.save(
        {
            "ema_model_state_dict": model.state_dict(),
            "forward_cfg": asdict(model.forward_model.cfg),
            "pairformer_cfg": asdict(model.pairformer.cfg),
            "joint_cfg": asdict(model.joint_cfg),
            **metadata,
        },
        ckpt,
    )
    refs, sk, wheels = [tmp_path / n for n in ("refs", "sketches", "wheels")]
    for root in (refs, sk, wheels):
        root.mkdir()
    for k, v in dict(
        precursor_mz=[100.0],
        is_neg=[False],
        mol_metric_key=[b"Q" * 14],
        spec_mol=[0],
        spec_orig_row=[0],
        mol_charge=[0],
        mol_neutral_mass=[99.0],
        mol_h2_embargo=[False],
    ).items():
        np.save(refs / f"{k}.npy", v)
    (refs / "calibration.json").write_text("{}")
    for name in ("peak_in", "peak_mz", "peak_matched", "frag_sketch_32", "comp_sketch_32"):
        np.save(sk / f"{name}.npy", np.zeros(1))
    np.save(sk / "spec_off.npy", [0, 1])
    payload = wheels / "fixture.whl"
    payload.write_bytes(b"contract-only")
    assets, sketches = tmp_path / "dataset", tmp_path / "sketches_dataset"
    argv = [
        "stage",
        "--stage-dir",
        str(assets),
        "--sketches-stage-dir",
        str(sketches),
        "--joint-ckpt",
        str(ckpt),
        "--reflib-v2",
        str(refs),
        "--templates-store",
        str(sk),
        "--wheels-dir",
        str(wheels),
    ]
    for name in (
        "spec2fp-ckpt",
        "curated-prior",
        "curated-missing",
        "brics-index",
        "isorefine-ckpt",
        "isorefine-trunk-ckpt",
        "a1-priors",
        "heavy-stress-pq",
    ):
        argv.extend([f"--{name}", str(payload)])
    if physics:
        argv.extend(["--precursor-physics", physics])
    if disable_alt_hyps:
        argv.append("--disable-alt-hyps")
    if scan_selection is not None:
        argv.extend(["--scan-selection", scan_selection])
    monkeypatch.setattr(stage.sys, "argv", argv)
    diagnostic = format_name == "failed"
    if diagnostic:
        # A renamed last.pt must fail before touching any previous release assets.
        assets.mkdir()
        prior = assets / "joint_v33.pt"
        prior.write_bytes(b"previous release")
        with pytest.raises(ValueError, match="3350.*joint_sf_swap"):
            stage.main()
        assert prior.read_bytes() == b"previous release"
        assert not (assets / kernel.MANIFEST_NAME).exists()
        argv.append("--diagnostic-only")
    assert stage.main() == 0
    src = kernel._extract_casmi_src(assets, tmp_path)
    if diagnostic:
        with pytest.raises(ValueError, match="Diagnostic"):
            kernel.verify_release(assets, sketches, src, competition=True)
    actual = gate._verify_contracts_isolated(
        src,
        assets,
        gate._resolve_templates_store(assets, sketches),
        python_bin=sys.executable,
        scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps, precursor_physics=physics,
    )
    assert actual["passed"] is actual["verified_release"] is (not diagnostic)
    assert actual["ckpt_meta"]["step"] == 3350
    assert actual["ckpt_meta"].get("precursor_physics") == physics
    if format_name != "legacy":
        assert actual["ckpt_meta"]["gates_passed"] is (not diagnostic)


def test_canonical_ranking_and_commit_padding_have_25_distinct_issued_keys():
    import numpy as np

    from casmi.chem import metric_key

    candidates = [{"smiles": s} for s in ("C[C@H](F)O", "C[C@@H](F)O", "CCN", "CCO")]
    scores = np.array([-1.0, 3.0, 3.0, 3.0])
    physical = np.array([5.0, 3.0, 2.0, 2.0])
    top = serving.rank_joint_predictions_top_k(candidates, scores, physical)
    keys = [metric_key(s) for s in top]
    assert keys[0] == metric_key(candidates[1]["smiles"])
    assert keys[1:3] == sorted([metric_key("CCN"), metric_key("CCO")])
    assert len(set(keys)) == 25 and all(keys)
    stub = {metric_key(s) for s in kernel._FALLBACK_SMILES[:25]}
    assert len(stub) == 25 and None not in stub
    with pytest.raises(ValueError, match="Non-finite"):
        serving.rank_joint_predictions_top_k(candidates, scores * np.nan, physical)
