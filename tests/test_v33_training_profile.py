"""Resource profile fixtures, no target labels or real checkpoint inputs."""

import os
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.molstore import mol_cache
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle import run_v33_serve as runner
from scripts.v33 import profile_training_export as profile
from scripts.v33 import training_slates as train


def test_stratified_input_only_measurements_and_quantiles():
    measures = [(f"a{i}", [100.0 + i]) for i in range(8)]
    measures.extend([(f"b{i}", [200.0 + i, 200.0 + i]) for i in range(4)])
    measures.extend([(f"c{i}", [300.0 + i, 322.0 + i]) for i in range(4)])
    selected, cells = profile.sample(measures, 8)
    assert profile.sample(reversed(measures), 8) == (selected, cells)
    assert selected == {"a1", "a3", "a5", "a7", "b1", "b3", "c1", "c3"}
    assert [c["sample"] for c in cells] == [4, 2, 2]
    assert [c["multi_pmz"] for c in cells] == [False, False, True]
    for n in (2, 16):
        with pytest.raises(ValueError, match="strict sample"):
            profile.sample(measures, n)
    with pytest.raises(ValueError, match="invalid measured"):
        profile.sample([("a", [np.nan])], 1)


def _write_inputs(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    ids = [f"owner-{i}" for i in range(profile.N + 2)]
    rows = [
        {"molecule_id": uid, "spectrum_id": f"{uid}-{j}", "precursor_mz": 100.0 + j}
        for uid in ids
        for j in range(2)
    ]
    pl.DataFrame(rows).write_parquet(root / "test.parquet")
    train._write(root / "references.json", {"version": 1, "roster": ids, "global_rows": [0, 3, 5]})
    train._write(
        root / "catalogue.json",
        {
            "version": 1,
            "sha256": {"db": "untouched"},
            "isomer_rows": [7],
            "curated_prior_rows": [10],
            "curated_missing_rows": [4],
        },
    )
    return root


def test_global_masks_and_scan_order_survive_rebinding(tmp_path):
    root = _write_inputs(tmp_path)
    selected = profile.profile_inputs(root, tmp_path, [1, 3])
    assert selected == ["owner-1", "owner-3"]
    raw = pl.read_parquet(tmp_path / "test.parquet")
    assert raw["spectrum_id"].to_list() == ["owner-1-0", "owner-1-1", "owner-3-0", "owner-3-1"]
    refs = runner._read_exclusions(tmp_path / "references.json", selected, 6, require_global=True)
    assert refs["owner-1"] is refs["owner-3"] and refs["owner-1"].tolist() == [0, 3, 5]
    hashes = dict(
        db="untouched",
        test_pq=train._sha(tmp_path / "test.parquet"),
        reference_exclusions=train._sha(tmp_path / "references.json"),
    )
    masks, _ = runner._read_catalogue_exclusions(tmp_path / "catalogue.json", hashes)
    assert {k: v.tolist() for k, v in masks.items()} == dict(
        isomer_rows=[7], curated_prior_rows=[10], curated_missing_rows=[4]
    )
    for bad in ([3, 1], [1, 1], [0, -1], [0, 100]):
        with pytest.raises(ValueError, match="invalid profile roster"):
            profile.profile_inputs(root, tmp_path, bad)


def test_projection_charges_startup_only_once():
    result = profile.estimate(0, [64 * 10**9, 96 * 10**9, 144 * 10**9], 147 * 10**9)
    assert result["cold_first_chunk_s"] == 64 and result["finish_s"] == 3
    assert result["subsequent_wall_s_per_owner"] == 1.25
    assert result["projected_wall_s"] == 67 + 1.25 * (6810 - 32)
    lo, hi = result["sensitivity_wall_s"]
    assert lo < result["projected_wall_s"] < hi
    with pytest.raises(ValueError, match="partial writes"):
        profile.estimate(0, [4, 3, 8], 10)


@pytest.mark.parametrize("degraded", [False, True])
def test_profile_keeps_gate_ineligible_costs_only(tmp_path, monkeypatch, degraded):
    root = _write_inputs(tmp_path)
    design = tmp_path / "cost_sample.json"
    result = tmp_path / "cost_profile.json"
    train._write(design, {"cells": [], "positions": list(range(profile.N))})
    for key, v in {
        "ROOT": tmp_path,
        "DESIGN": design,
        "SAMPLE": train._sha(design),
        "RESULT": result,
    }.items():
        monkeypatch.setattr(profile, key, v)
    monkeypatch.setattr(profile, "_inputs", lambda: {"provenance": {"checkpoint_sha256": "seed"}})
    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path / "template")
    mol_cache().rows(pl.Series("smiles", ["CCC"]), workers=1)

    def issue(_python, src, runner_path, cli, work):
        assert src == profile.TREE / "src"
        assert runner_path == profile.TREE / "scripts/kaggle/run_v33_serve.py"
        args = runner.build_parser().parse_args(cli)
        assert args.spec2fp_ckpt == profile.SPEC
        assert args.joint_ckpt == root / "seed.pt"
        assert args.catalogue_exclusions.parent == args.test_parquet.parent == work.parent
        assert args.max_queries is None and args.strict_no_failsafe and args.slate_digests is None
        assert args.training_export_cache is not None and args.device == "cuda"
        ids = pl.read_parquet(args.test_parquet)["molecule_id"].unique(maintain_order=True).to_list()
        assert len(ids) == 96
        export = args.export_slates
        export.mkdir()
        provenance = dict(
            checkpoint_sha256="seed",
            policy=dict(spec2fp_ckpt=str(profile.SPEC), max_queries=None),
            test_sha256=train._sha(args.test_parquet),
            exclusions_sha256=train._sha(args.reference_exclusions),
            catalogue_exclusions_sha256=train._sha(args.catalogue_exclusions),
        )
        train._write(
            export / "receipt.json",
            dict(
                provenance=provenance,
                roster=ids,
                digests=dict.fromkeys(ids, "x"),
                training_cache=train._binding(),
                assembly_only=True,
            ),
        )
        for i in range(3):
            path = export / f"bags_shard_{i}.pt"
            torch.save({"bags": [SimpleNamespace(target=-1, cand_mc_rows=np.array([0]))] * 32}, path)
            os.utime(path, ns=(i + 1, i + 1))
        train._write(
            args.report_json,
            dict(
                n_queries=96,
                n_pass1_instances=99,
                max_slate_size=1,
                n_cands_total=96,
                checkpoint_meta=dict(step=0, used_ema=True),
                device="cuda",
                peak_rss_mb=1,
                peak_vram_mb=1,
                assembly_only=True,
                output_csv=None,
                amp_dtype="test",
                n_fallbacks=0,
                n_fp32_fallbacks=0,
                total_wall_s=4,
                timings_s=dict(joint_score_wall_s=int(degraded)),
                errors=[],
                n_deadline_skips=0,
            ),
        )
        return 4.0

    monkeypatch.setattr(gate, "_run_replay_runner", issue)
    times = iter([0, 4])
    monkeypatch.setattr(profile, "time", SimpleNamespace(time_ns=lambda: next(times)))
    if degraded:
        with pytest.raises(ValueError, match="unexpected scoring"):
            profile.run()
        assert not result.exists()
    else:
        summary = profile.run()
        assert summary["costs"]["rows_below_initial_size"] == 1
        assert not summary["allow_promotion"] and not summary["training_eligible"]
        assert "owner-" not in result.read_text()
        with pytest.raises(ValueError, match="already recorded"):
            profile.run()
    assert not list(tmp_path.rglob("*.pt")) and not list(tmp_path.rglob("receipt.json"))
