import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts.kaggle.stage_arm_c3_v7 import KERNEL_SOURCE


@pytest.mark.parametrize("case", ["no-pin", "wrong-pin", "wrong-db", "missing", "mirror-error", "ready"])
def test_c3_handoff_only_uses_an_admitted_local_mirror(tmp_path, monkeypatch, capsys, case):
    inputs, tree, output = (tmp_path / name for name in ("input", "tree", "output"))
    monkeypatch.setenv("CASMI_INPUT", str(inputs))
    monkeypatch.setenv("CASMI_TREE", str(tree))
    monkeypatch.setenv("CASMI_WORK", str(output))
    monkeypatch.setenv("CASMI_LOCAL_VENV", "1")
    monkeypatch.setenv("CASMI_INVERSE_CATALOGUE", "/unverified")
    monkeypatch.setenv("CASMI_INVERSE_CATALOGUE_SHA256", "unverified")
    kernel = {"__name__": "_c3_kernel"}
    exec(compile(KERNEL_SOURCE, "casmi_arm_c3_v7.py", "exec"), kernel)

    def write(relative, value):
        path = inputs / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return path

    db = "data/db/structures.parquet"
    write("assets/casmi-assets.json", {})
    write("assets/casmi-release.json", {"files": {db: {"sha256": "served"}}})
    write(f"assets/{db}", {})
    write("package-v7/casmi-c3-v7.json", {})
    test = write("competition/test.parquet", {})
    write("competition/sample_submission.csv", {})
    catalog = json.dumps({"catalogue_sha256": "other" if case == "wrong-db" else "served"})
    pin = hashlib.sha256(catalog.encode()).hexdigest()
    if case != "missing":
        marker = inputs / "catalogue/casmi-inverse-catalogue.json"
        marker.parent.mkdir()
        marker.write_text(catalog)
    header = {"mode": "ranker"}
    if case != "no-pin":
        header["inverse_catalogue_sha256"] = "wrong" if case == "wrong-pin" else pin
    write("overlay/casmi-overlay.json", header)
    write("overlay/src/fixture.py", {})

    serving = tmp_path / "served-only.parquet"
    monkeypatch.setitem(kernel, "verify_release", lambda *args: None)
    monkeypatch.setitem(kernel, "harden", lambda *args: test)
    monkeypatch.setitem(kernel, "commit_subset", lambda *args: serving)
    monkeypatch.setitem(kernel, "atomic_publish", lambda *args: None)
    monkeypatch.setitem(kernel, "secure", lambda *args: {"fell_back": []})

    mirror = tree / "data/inverse-catalogue"
    calls = {}

    def run(args, **kwargs):
        if args[1] == "-c":
            assert args[3:8] == [str(inputs / "catalogue"), str(mirror), pin, str(serving), str(tree / db)]
            calls["mirror"] = True
            if case == "mirror-error":
                return subprocess.CompletedProcess(args, 1, "", "mirror unavailable")
            return subprocess.CompletedProcess(args, 0, '{"bytes": 10}', "")
        env = {key: kwargs["env"][key] for key in kernel["CATALOGUE_ENV"] if key in kwargs["env"]}
        if "casmi.data.test_set" in args:
            assert args[args.index("--src") + 1] == str(serving)
            calls["converter"] = env
        elif any(arg.endswith("/v7_handoff.py") for arg in args):
            calls["handoff"] = env
        elif any(arg.endswith("/v7_pipeline.py") for arg in args):
            calls["stage2"] = env
            receipt = Path(args[args.index("--out") + 1]) / "pipeline.json"
            receipt.parent.mkdir()
            receipt.write_text(json.dumps({"inputs": {"candidate": {}}, "config": {}}))
        else:
            pytest.fail(f"unexpected subprocess: {args}")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(subprocess, "run", run)
    kernel["main"]()
    assert calls["converter"] == calls["stage2"] == {}
    assert calls.get("mirror", False) == (case in {"mirror-error", "ready"})
    assert calls["handoff"] == ({
        "CASMI_INVERSE_CATALOGUE": str(mirror),
        "CASMI_INVERSE_CATALOGUE_SHA256": pin,
    } if case == "ready" else {})
    assert "FALLBACK" not in capsys.readouterr().out
