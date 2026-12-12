"""Build the CPU bridge from generated weights and an isolated dummy V34 reader."""

import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi import disk
from casmi.lab.layout import source_path
from casmi.v35.choice import ARMS, PeakCompetition
from scripts.v34 import raw_reader
from scripts.v35 import live_model, live_stage

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("staging")
    raw, fit = folder / "raw", folder / "fit"
    # Stub only the upstream V34 implementation and tensor payload. The
    # V35 runtime, planner, feature calculations and neural classes are real.
    for module in ("scripts", "casmi", "casmi/v32", "casmi/v33", "casmi/v34"):
        payload(raw, module + "/__init__.py", "")
    payload(
        raw,
        "raw_reader.py",
        "class RawReader:\n    def __init__(self, identity, device):\n"
        "        self.identity, self.device = identity, device\n",
    )
    payload(raw, "casmi/compile_cache.py", "def grant(): return 1\n")
    payload(raw, "casmi/usage.py", "Scope = process = None\n")
    payload(raw, "casmi/metric.py", "MAX_RANK = 25\n")
    payload(
        raw, "casmi/v32/input.py", "CachedMetricKeys = guarantee_unique_top_k = strip_stereo_smiles = None\n"
    )
    payload(raw, "casmi/v33/serve_pipeline.py", "write_submission_csv_atomic = None\n")
    payload(raw, "casmi/v34/physical_grid.py", "MAX_PEAKS = 48\n")
    shutil.copyfile(ROOT / "src/casmi/models/v34/serving.py", raw / "casmi/v34/serving.py")
    for name in raw_reader.PINS:
        if not (raw / name).exists():
            payload(raw, name, "# synthetic V34 payload\n")
    files = raw_reader.inventory(raw)
    base = dict(schema=raw_reader.SCHEMA, projection_base=raw_reader.BASE, files=files)
    payload(raw, "manifest.json", json.dumps(base, sort_keys=True))
    fit.mkdir()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(35)
        torch.save({arm: PeakCompetition(arm).state_dict() for arm in ARMS}, fit / "weights.pt")
    receipt = dict(
        schema="casmi.v35.fit.v1",
        role="fit",
        allow_promotion=False,
        uniform=True,
        epochs=10,
        grid_sha=live_stage.GRID,
        arms=list(ARMS),
        scans=27292,
        slots=139808,
        ions=6403104,
        sources={
            "choice.py": digest(ROOT / "src/casmi/models/v35/choice.py"),
            "choice_plan.py": digest(ROOT / "scripts/v35/choice_plan.py"),
            "features.py": digest(ROOT / "scripts/v35/features.py"),
        },
        trainer=digest(ROOT / "scripts/v35/train.py"),
        inputs=digest(ROOT / "scripts/v35/choices.py"),
        weights=digest(fit / "weights.pt"),
    )
    payload(fit, "receipt.json", json.dumps(receipt))
    # A test-only copy of the standalone issuer has independent, synthetic
    # trust anchors. The production command has no pin override arguments.
    code = Path(live_stage.__file__).read_text()
    for expected, actual in (
        (live_stage.V34, digest(raw / "manifest.json")),
        (live_stage.FORWARD, files["assets/forward.pt"]),
        (live_stage.FIT, digest(fit / "receipt.json")),
        (live_stage.WEIGHTS, receipt["weights"]),
    ):
        assert code.count(expected) == 1
        code = code.replace(expected, actual)
    issuer = folder / "issuer.py"
    issuer.write_text(code)
    return SimpleNamespace(raw=raw, fit=fit, api=SimpleNamespace(**runpy.run_path(str(issuer))))


@pytest.fixture(autouse=True)
def tmpfs(monkeypatch):
    # Test fixture directories can be tmpfs. Production staging requires reflink.
    monkeypatch.setattr(disk, "clone", partial(disk.clone, fallback=True))


def stage(inputs, out):
    return inputs.api.stage(inputs.raw, inputs.fit, out, source=ROOT)


def test_repeatable_and_compatible_with_the_original_inventory(inputs, tmp_path, monkeypatch):
    raw, fit = inputs.raw, inputs.fit
    before = [raw_reader.inventory(d) for d in (raw, fit)]
    one, two = tmp_path / "one", tmp_path / "two"
    report = stage(inputs, one)
    assert report == stage(inputs, two)
    assert [raw_reader.inventory(d) for d in (raw, fit)] == before
    assert (one / live_stage.PARENT).read_bytes() == (raw / live_stage.MANIFEST).read_bytes()
    files = [p for p in one.rglob("*") if p.is_file()]
    assert (report["files"], report["bytes"]) == (len(files), sum(p.stat().st_size for p in files))
    monkeypatch.setattr(raw_reader, "PINS", {k: before[0][k] for k in raw_reader.PINS})
    raw_reader.verify(one, report["manifest_sha256"])
    assert not (one / "scripts/v35/choices.py").exists()
    with pytest.raises(FileExistsError):
        stage(inputs, one)
    with pytest.raises(ValueError, match="inside frozen"):
        stage(inputs, raw / "output")
    with pytest.raises(ValueError, match="external cache"):
        inputs.api.load(one, report["manifest_sha256"], cache=one / "cache")
    with pytest.raises(ValueError, match="mixed source tree"):
        inputs.api.load(one, report["manifest_sha256"])


@pytest.mark.parametrize(
    "name,action",
    [
        ("assets/forward.pt", "alter"),
        ("assets/v35_weights.pt", "alter"),
        ("assets/v35_fit.json", "alter"),
        ("v34_manifest.json", "alter"),
        ("scripts/v35/train.py", "delete"),
        ("scripts/v35/live_model.py", "link"),
        ("casmi/v35/__init__.py", "delete"),
        ("casmi/v35/grid.py", "alter"),
        ("scripts/v35/submit_contract.py", "delete"),
        ("scripts/v35/extra.py", "extra"),
    ],
)
def test_reject_damaged_package(inputs, tmp_path, name, action):
    out = tmp_path / "runtime"
    pin = stage(inputs, out)["manifest_sha256"]
    path = out / name
    if action == "delete":
        path.unlink()
    elif action == "link":
        path.unlink()
        path.symlink_to(ROOT / name)
    else:
        path.write_text("# changed\n")
    with pytest.raises(ValueError):
        inputs.api.verify(out, pin)


def test_fresh_digest_cannot_replace_declared_lineage(inputs, tmp_path):
    out = tmp_path / "runtime"
    original = stage(inputs, out)["manifest_sha256"]
    manifest = out / "manifest.json"
    data = json.loads(manifest.read_bytes())
    manifest.write_text('{"bridge": null,' + manifest.read_text()[1:])
    with pytest.raises(ValueError, match="noncanonical"):
        inputs.api.verify(out, digest(manifest))
    data["bridge"]["allow_promotion"] = True
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed manifest"):
        inputs.api.verify(out, original)
    with pytest.raises(ValueError, match="lineage"):
        inputs.api.verify(out, digest(manifest))


def test_invalid_inputs_never_publish_partial_output(inputs, tmp_path):
    out = tmp_path / "runtime"
    with pytest.raises(ValueError, match="manifest"):
        live_stage.stage(inputs.raw, inputs.fit, out)
    for name in ("receipt.json", "weights.pt"):
        damaged = tmp_path / name
        shutil.copytree(inputs.fit, damaged)
        (damaged / name).write_text("other")
        with pytest.raises(ValueError):
            inputs.api.stage(inputs.raw, damaged, out, source=ROOT)
        assert not out.exists()
    # Supply an apparently complete source tree with changed model logic.
    src = tmp_path / "src"
    for name in (*live_stage.SIGNED, live_stage.TRAIN, *live_stage.BRIDGE, "scripts/v35/choices.py"):
        rel = Path("src") / name if name.startswith("casmi/") else Path(name)
        payload(src, rel, source_path(name, ROOT).read_text())
    (src / "scripts/v35/features.py").write_text("raise RuntimeError()\n")
    with pytest.raises(ValueError, match="features.py"):
        inputs.api.stage(inputs.raw, inputs.fit, out, source=src)
    assert not out.exists()


@pytest.mark.parametrize("change", ["changed_asset", "extra", "symlink"])
def test_reject_drift_before_declaring_the_original_reader_preserved(inputs, tmp_path, change):
    raw, out = tmp_path / "raw", tmp_path / "runtime"
    shutil.copytree(inputs.raw, raw)
    if change == "changed_asset":
        (raw / "assets/config.json").write_text("{}")
    elif change == "extra":
        (raw / "local.py").touch()
    else:
        (raw / "scripts/v33").rename(tmp_path / "detached")
        (raw / "scripts/v33").symlink_to(tmp_path / "detached")
    with pytest.raises(ValueError):
        inputs.api.stage(raw, inputs.fit, out, source=ROOT)
    assert not out.exists()


def test_inference_in_an_interpreter_without_editable_installs(inputs, tmp_path):
    out = tmp_path / "runtime"
    pin = stage(inputs, out)["manifest_sha256"]
    weights = (inputs.fit / "weights.pt").read_bytes()
    models = live_model.load(weights, inputs.api.WEIGHTS, "cpu")
    data = {
        "start": np.array([0, 2, 3]),
        "ion_off": np.zeros(4, np.int64),
        "global": np.arange(12, dtype=np.float32).reshape(3, 4),
        "obs": np.zeros((0, 16), np.float32),
    }
    expected = {k: x.tolist() for k, x in live_model.score(models, data, "cpu").items()}
    # -I -S skips both PYTHONPATH and the workspace's .pth hook. Add the
    # dependency directory explicitly, without the repository or working tree.
    probe = """
import json, runpy, sys
from pathlib import Path
root, pin, packages = sys.argv[1:]
sys.path.append(packages)
load = runpy.run_path(str(Path(root) / "live_stage.py"))["load"]
reader = load(root, pin, cache=Path(root).parent / "cache")
assert reader.raw.device == "cpu" and reader.raw.identity == pin
import numpy as np
from scripts.v35 import live_model, submit_contract
assert callable(submit_contract.write_submission)
data = {"start": np.array([0,2,3]), "ion_off": np.zeros(4,np.int64),
        "global": np.arange(12,dtype=np.float32).reshape(3,4), "obs": np.zeros((0,16),np.float32)}
scores = live_model.score(reader.models, data, "cpu")
for k, m in sys.modules.items():
    if k.split(".")[0] in ("casmi", "scripts", "raw_reader"):
        assert Path(m.__file__).resolve().is_relative_to(root), k
print(json.dumps({k:v.tolist() for k,v in scores.items()}, allow_nan=False))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", probe, out, pin, Path(torch.__file__).parents[1]],
        cwd=tmp_path,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    assert json.loads(result.stdout) == expected
    inputs.api.verify(out, pin)
