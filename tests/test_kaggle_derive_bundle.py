"""scripts/kaggle/derive_bundle.py: a staged release derived from another by replacing named files."""

import importlib.util
import json
import os
import stat
from pathlib import Path

spec = importlib.util.spec_from_file_location("derive_bundle", Path(__file__).parents[1] / "scripts/kaggle/derive_bundle.py")
derive_bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(derive_bundle)


def test_a_source_mounted_read_only_derives_and_only_the_named_file_changes(tmp_path):
    source = tmp_path / "data/kaggle/casmi-writer-x"
    derive_bundle.publish(source, lambda staging: [
        (staging / "src/casmi").mkdir(parents=True),
        (staging / "src/casmi/cuda_graph.py").write_text("old\n"),
        (staging / "src/casmi/serve.py").write_text("kept\n"),
        (staging / "casmi-writer.json").write_text("{}\n")])
    for path in (source, *source.rglob("*")):  # as local_e2e.sh leaves a mount during its run
        path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    fix = tmp_path / "cuda_graph.py"
    fix.write_text("new\n")
    try:
        out = derive_bundle.derive(source, "casmi-writer-x-nr", {"src/casmi/cuda_graph.py": fix}, tmp_path / "data")
    finally:
        for path in (source, *source.rglob("*")):
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
    assert (out / "src/casmi/cuda_graph.py").read_text() == "new\n"
    assert (out / "src/casmi/serve.py").read_text() == "kept\n"
    header = json.loads((out / "casmi-writer.json").read_text())
    assert header["derived"]["replaced"] == {"src/casmi/cuda_graph.py": derive_bundle.digest(fix)}
    files = json.loads((out / "casmi-release.json").read_text())["files"]
    assert files["src/casmi/cuda_graph.py"]["sha256"] == derive_bundle.digest(fix)
    assert json.loads((out / "dataset-metadata.json").read_text())["id"] == "marvintmb/casmi-writer-x-nr"
    assert os.access(out / "src/casmi/serve.py", os.W_OK)
