import hashlib
import importlib.util
import json
import sys

import numpy as np
import polars as pl
import pytest

from scripts.kaggle import v13_no_fwd5 as stage

pytestmark = pytest.mark.skipif(not stage.DATA.is_dir(), reason="needs the mounted v13 code")


def _import(path, name, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def patch(tmp_path, monkeypatch):
    base = json.loads((stage.DATA / "model_bundle.json").read_bytes())
    base.update(selected_arm="ko_fwd5")
    raw = json.dumps(base).encode()
    h = hashlib.sha256(raw).hexdigest()
    source = tmp_path / stage.FILE
    source.write_text(stage.render(raw, h))
    for name in stage.PINS:
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes((stage.DATA / name).read_bytes())
    kernel = _import(source, "ko_test_runtime", monkeypatch)
    assert kernel._prepare(tmp_path, raw, h, False) == kernel.EXPECTED_READER
    return kernel, raw, h


def test_stage_preflight_and_specialization_identical(patch, tmp_path, monkeypatch):
    kernel, raw, h = patch
    header = json.loads((tmp_path / kernel.V8_RELEASE).read_text())
    opts = dict(
        v8_local=tmp_path,
        v8_header=header,
        pkg_local=tmp_path,
        writer_work=tmp_path,
        tree_dir=tmp_path,
        slot_fill_weights=tmp_path,
        sample=tmp_path,
        v8_work=tmp_path,
        workers=4,
    )
    cmd = kernel._build_v8_stage_cmd(**opts)
    flags = kernel._verify_stage_cli_compat(
        cmd, (tmp_path / "scripts/v8_release/run_v8_stage.py").read_text()
    )
    assert len(flags) == 20
    assert {"--fwd45-ckpt", "--fwd6-ckpt", "--no-fwd40", "--tc-v3-ckpt", "--e2e-v2-ckpt"} <= set(flags)
    assert all("fwd5" not in arg for arg in cmd)
    assert kernel._prepare(tmp_path, raw, h, True) == kernel.EXPECTED_READER
    reader = _import(tmp_path / stage.DECISION, "ko_test_reader", monkeypatch)
    b = reader.load_bundle(tmp_path / "model_bundle.json")
    assert b.arm1_within_formula.physics_model == b.pure_physics
    df = pl.DataFrame(
        dict(
            qid=[1] * 4,
            fwd45_ll=[1.0, 3.0, 2.0, None],
            fwd6_lce_bilat=[3.0, 1.0, None, 2.0],
            e2e_score=1.0,
            e2e_v2_score=1.0,
            tc_rag=1.0,
            tc_v3_norag=1.0,
        )
    )
    reader.validate_required_physics_engines(df, b.pure_physics)
    for name in ("fwd6_lce_bilat", "fwd45_ll"):
        with pytest.raises(ValueError, match="missing required"):
            reader.validate_required_physics_engines(df.drop(name), b.pure_physics)
    got = reader.add_bilat_forward_column(df)["fwd_v13_family"].to_numpy()
    np.testing.assert_allclose(got, [-1 / 27, 1 / 27, 0, 0], atol=1e-13)
    bad = df.with_columns(fwd5_lce_bilat=pl.Series([8.0, 3.0, 2.0, 3.0]))
    assert np.array_equal(reader.add_bilat_forward_column(bad)["fwd_v13_family"].to_numpy(), got)


def test_no_substitution_of_parent_or_arm2(patch, tmp_path):
    kernel, raw, h = patch
    with pytest.raises(ValueError, match="Invalid Arm1"):
        kernel._prepare(tmp_path, raw + b" ", h, True)
    altered = json.loads(raw)
    altered["arm2_cross_channel"]["pi_bias"] += 0.1
    changed = json.dumps(altered).encode()
    with pytest.raises(ValueError, match="changed cross"):
        kernel._prepare(tmp_path, changed, hashlib.sha256(changed).hexdigest(), True)
    (tmp_path / stage.DECISION).write_text("different reader")
    with pytest.raises(ValueError, match="Changed release"):
        kernel._prepare(tmp_path, raw, h, True)


def test_require_every_active_shard_to_score_both_engines():
    names = ("e2e_tta", "e2e_v2", "treecross_tta", "treecross_v3", "forward_v4_5_tta", "forward_v6")
    shards = [dict(engines=dict.fromkeys(names)) for _ in range(2)]
    receipt = {"live": {"shards": shards, "sharded_devices": ["0", "1"]}, "attached_plugins": ["merged_fwd6"]}
    stage._check_engines(receipt)
    shards[1]["engines"]["forward_v5"] = {}
    with pytest.raises(ValueError, match="Unexpected"):
        stage._check_engines(receipt)
    shards[1]["engines"].pop("forward_v5")
    shards[0]["engines"].pop("forward_v6")
    with pytest.raises(ValueError, match="Unexpected"):
        stage._check_engines(receipt)
    shards.pop(0)
    with pytest.raises(ValueError, match="Incomplete"):
        stage._check_engines(receipt)
