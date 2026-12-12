"""Exercise the staged v13 two-worker route with the archived, label-free H1 inputs.

See docs/experiments/2026-12-11_kaggle_v13-no-fwd5.md.  H1 ran 0,0 and
96-wide E2E. Verify the live 0,1 / 64-wide argv separately from decision
equivalence on fixed H1 scores. No GPU, raw spectrum, grade or issuance.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

BASE = Path("data/kaggle/casmi-v13-v8contract").resolve()
V7 = Path("data/tmp/kaggle_c3_live_20261126/package-v7").resolve()
REFIT = "c3a46ab50b684e1742336808e97c921bb89f20865c167fb17556fe773d99a142"


@pytest.mark.slow(reason="Isolated packaged imports, H1 shard validation and full archived slot comparison")
def test_v13_no_fwd5_fanout(tmp_path):
    from scripts.kaggle import v13_no_fwd5 as build

    if not BASE.is_dir() or not build.MODEL.is_file():
        pytest.skip("Local v13 release and job 37902 refit required")
    from scripts.discovery.release_features_inputs import LIVE, RANKED, SHARDS, bound, checked

    if not LIVE.is_dir():
        pytest.skip("Archived H1 shards required")
    source = build.render(build.MODEL.read_bytes(), REFIT)
    (tmp_path / "launcher.py").write_text(source)
    writer = tmp_path / "writer"
    writer.mkdir()
    for path, name in ((LIVE / "sub_slot_fill.parquet", "slot_fill.parquet"), (RANKED, "ranked.parquet")):
        (writer / name).symlink_to(bound(path).resolve())
    receipt = json.loads(bound(LIVE / "v8_stage_receipt.json").read_text())["receipt"]
    assert receipt["queries"] == 8 and receipt["slot_rows"] == 4166
    assert receipt["live"]["sharded_devices"] == ["0", "0"]
    for i, part in enumerate(receipt["live"]["shards"]):
        shard = LIVE / "out" / f"shard_{i}"
        assert json.loads((shard / "live_telemetry.json").read_text()) == part
        assert part["queries"] == 4 and part["precision"] == "fp16"
        assert part["engines"]["treecross_tta"]["rag_enabled"]
        assert part["engines"]["forward_v6"]["with_latent_ce"]
        assert part["engines"]["e2e_tta"]["e2e_max_candidates"] == 96
        assert part["union_rows"] == (436, 427)[i]
        replay = tmp_path / f"replay_{i}"
        replay.mkdir()
        (replay / "qids.json").symlink_to((shard / "qids.json").resolve())
        del part["engines"]["forward_v5"]
        assert set(part["engines"]) == set(SHARDS) - {"forward_v5"}
        for name, engine in part["engines"].items():
            assert engine["rows_scored"] == part["union_rows"]
            path = checked(shard / "live_scores" / f"{name}.parquet", SHARDS[name][i])
            (replay / path.name).symlink_to(path.resolve())
        (replay / "telemetry.json").write_text(json.dumps(part))

    # Avoid inheriting the repository's already imported casmi modules.
    src = str(BASE / "src")
    env = dict(os.environ, PYTHONPATH=src, CASMI_SRC=src, CUDA_VISIBLE_DEVICES="")
    subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], env=env, check=True)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _exercise(root):
    import numpy as np
    import polars as pl
    import torch

    import casmi
    from casmi import usage

    assert Path(casmi.__file__).is_relative_to(BASE)
    launch = _load("launcher", root / "launcher.py")
    local = root / "v13"
    header = json.loads((BASE / launch.V8_RELEASE).read_text())
    assert all((V7 / name).is_file() for name in launch.V7_NEEDED)
    assert set(launch.V13_CHECKPOINT_KEYS) == {
        "fwd45_relpath",
        "fwd5_relpath",
        "fwd6_relpath",
        "e2e_v2_relpath",
        "tc_v3_relpath",
    }
    for name, info in header["artifacts"].items():
        old, target = BASE / name, local / name
        assert old.stat().st_size == info["bytes"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == "model_bundle.json":
            target.write_bytes(old.read_bytes())
        else:
            target.symlink_to(old)
    (local / launch.V8_RELEASE).symlink_to(BASE / launch.V8_RELEASE)
    source = local / launch.DECISION
    source.parent.mkdir(parents=True)
    source.write_bytes((BASE / launch.DECISION).read_bytes())
    assert launch._prepare(local, launch.KO, REFIT, True) == launch.EXPECTED_READER
    original = _load("audit_reader", BASE / launch.DECISION)
    dual = _load("casmi.v8_unify.decision", source)
    scripts = local / "scripts/v8_release"
    stage = _load("stage", scripts / "run_v8_stage.py")
    serve = _load("serve", scripts / "serve_v8_on_v7fix.py")
    assert serve.score_bundle is dual.score_bundle
    work = root / "v8"
    cmd = launch._build_v8_stage_cmd(
        v8_local=local,
        v8_header=header,
        pkg_local=V7,
        writer_work=root / "writer",
        tree_dir=root,
        slot_fill_weights=local / "slot_fill.json",
        sample=root / "sample.csv",
        v8_work=work,
        workers=2,
    )
    launch._verify_stage_cli_compat(cmd, (scripts / "run_v8_stage.py").read_text())
    qids = sorted(pl.read_parquet(root / "writer/slot_fill.parquet", columns=["qid"])["qid"].unique())
    assert len(qids) == 8
    (root / "data/corpus/spectra_store").mkdir(parents=True)
    analogs = root / "data/test/work/analogs.parquet"
    analogs.parent.mkdir(parents=True)
    pl.DataFrame({"qid": [*qids, -1]}).write_parquet(analogs)
    (work / "iso_pack").mkdir(parents=True)
    pl.DataFrame({"qid": qids}).write_parquet(work / "iso_pack/queries.parquet")
    (work / "pack_report.json").write_text("{}")

    class StopBeforeIssuance(Exception):
        pass

    merged = []
    apply_plugins = serve.apply_plugins

    def attach(slots, specs):
        assert len(specs) == 6 and all(len(spec.paths) == 2 for spec in specs)
        result, names = apply_plugins(slots, specs)
        merged.extend(names)
        return result, names

    def check_scores(slots, bundle, weights, *, arm):
        assert arm == "arm2" and len(slots) == 4166
        assert not any(col.startswith(("fwd5", "fwd_v5", "fwd_v13_family")) for col in slots.columns)
        # The packaged validator accepts one finite observation globally.
        # Prove that both physical columns reached every co-scored H1 slot.
        support = slots.filter(pl.col("fwd45_tta_ll").is_finite() & pl.col("fwd6_lce_bilat").is_finite())
        assert support.height == 863
        for i in range(2):
            expected_keys = pl.read_parquet(root / f"replay_{i}/forward_v6.parquet", columns=["qid", "ik14"])
            actual_keys = support.filter(pl.col("qid").is_in(qids[i::2])).select("qid", "ik14")
            assert actual_keys.sort("qid", "ik14").equals(expected_keys.sort("qid", "ik14"))
        for prefix in ("fwd45", "fwd6"):
            cols = [c for c in slots.columns if c.startswith(prefix)]
            assert cols
            for invalid in (
                slots.drop(cols),
                slots.with_columns(pl.lit(float("nan")).alias(c) for c in cols),
            ):
                with pytest.raises(ValueError, match="fwd_v13_family"):
                    dual.validate_required_physics_engines(invalid, bundle.pure_physics)
        # Load both bundles with their own reader classes. Reusing the same
        # object would dispatch both calls through the patched methods.
        baseline = original.load_bundle(local / "model_bundle.json")
        expected, _ = original.score_bundle(slots, baseline, weights, arm=arm)
        actual, _ = dual.score_bundle(slots, bundle, weights, arm=arm)
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        print(
            "H1 rows",
            len(slots),
            "support",
            support.height,
            "max absolute error",
            np.abs(actual - expected).max(),
            usage.process(),
        )
        raise StopBeforeIssuance

    def launch_worker(command, *, env):
        i = int(env["CUDA_VISIBLE_DEVICES"])
        replay = root / f"replay_{i}"
        assert json.loads(Path(env["V8REL_QIDS_JSON"]).read_text()) == qids[i::2]
        assert json.loads((replay / "qids.json").read_text()) == qids[i::2]

        def engines(**opts):
            assert opts["fwd5_ckpt"] is None and not opts["fwd5_latent_ce"]
            assert not opts["enable_fwd40"] and opts["force_fp16"] and opts["prebuilt_pack"]
            for engine in ("fwd45", "fwd6", "tc_v3", "e2e_v2"):
                assert opts[f"{engine}_ckpt"] == local / header[f"{engine}_relpath"]
            assert opts["e2e_max_candidates"] == 64 and opts["e2e_anchor"] == 16 and opts["top_k"] == 64
            assert opts["e2e_tta_mode"] == "fast_v1" and opts["e2e_v2_tta_mode"] == "fast_v2_step_e3_nan"
            assert opts["reference_root"] == root / "data/corpus"
            assert opts["hybrid_queries"] == work / "iso_pack/queries.parquet"
            assert sorted(pl.read_parquet(opts["hybrid_hits"])["qid"]) == qids
            out = opts["out_scores_dir"]
            assert out == work / f"out/shard_{i}/live_scores"
            out.mkdir()
            for path in replay.glob("*.parquet"):
                (out / path.name).symlink_to(path)
            return [], json.loads((replay / "telemetry.json").read_text())

        with (
            patch.object(sys, "argv", command[1:]),
            patch.dict(os.environ, V8REL_QIDS_JSON=env["V8REL_QIDS_JSON"]),
            patch.object(serve, "_run_live_engines", side_effect=engines),
            patch.object(serve, "prepare_v7fix_slots") as prepare,
        ):
            serve.main()
            assert prepare.call_args.kwargs["qids_filter"] == set(qids[i::2])
        return Mock(**{"wait.return_value": 0})

    def run(command, *, check):
        assert check
        if "--pack-only" in command:
            assert "--fwd45-ckpt" in command
            return
        assert command[1].endswith("serve_v8_on_v7fix.py")
        with patch.object(sys, "argv", command[1:]):
            serve.main()

    with (
        patch.object(sys, "argv", cmd[2:]),
        patch.object(torch.cuda, "device_count", return_value=2),
        patch.object(subprocess, "run", side_effect=run) as runs,
        patch.object(subprocess, "Popen", side_effect=launch_worker) as workers,
        patch.object(serve, "apply_plugins", side_effect=attach),
        patch.object(serve, "score_bundle", side_effect=check_scores),
        pytest.raises(StopBeforeIssuance),
    ):
        stage.main()
    assert runs.call_count == workers.call_count == 2
    live = {
        "sharded_devices": ["0", "1"],
        "shards": [json.loads((work / f"out/shard_{i}/live_telemetry.json").read_text()) for i in range(2)],
    }
    assert len(merged) == 6
    launch._check_engines(dict(live=live, attached_plugins=merged))
    with pytest.raises(ValueError, match="Stale"):
        launch._check_engines(dict(live=live, attached_plugins=merged + ["merged_fwd5"]))
    for argv in [cmd, *(c.args[0] for c in runs.call_args_list + workers.call_args_list)]:
        assert not {"--fwd5-ckpt", "--fwd5-latent-ce"}.intersection(argv)


if __name__ == "__main__":
    _exercise(Path(sys.argv[1]))
