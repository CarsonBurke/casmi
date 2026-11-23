"""scripts/kaggle/bundle_receipt.py: a push needs a passing local e2e of its exact bundle, as uploaded."""

from __future__ import annotations

import importlib.util
import json
import os
import stat
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/kaggle/bundle_receipt.py"


@pytest.fixture
def receipt(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("bundle_receipt", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RECEIPTS", tmp_path / "data/kaggle/receipts")
    (tmp_path / "data/tmp").mkdir(parents=True)
    return module


def dataset(root: Path, name: str, release: str) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "casmi-release.json").write_text(release)
    (d / "dataset-metadata.json").write_text(json.dumps({"id": f"marvintmb/casmi-{name}"}))
    return d


def scratch(tmp_path: Path, rows: list[str], datasets: dict[str, Path]) -> Path:
    """A local_e2e.sh scratch: the mounts, the kernel copy and the run's submission."""
    s = tmp_path / "e2e"
    (s / "input").mkdir(parents=True)
    (s / "work").mkdir()
    comp = tmp_path / "test"
    comp.mkdir()
    (comp / "sample_submission.csv").write_text("molecule_id,smiles\nm1,C\nm2,C\n")
    (s / "input/competition").symlink_to(comp)
    for name, d in datasets.items():
        (s / "input" / name).symlink_to(d)
    (s / "kernel.py").write_text("kernel v1\n")
    (s / "work/submission.csv").write_text("molecule_id,smiles\n" + "".join(r + "\n" for r in rows))
    return s


def fake_kaggle(tmp_path: Path, monkeypatch, uploads: dict[str, str]) -> None:
    """A `kaggle` on PATH whose `datasets download SLUG -f casmi-release.json -p OUT` writes `uploads[SLUG]`."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (tmp_path / "uploads.json").write_text(json.dumps(uploads))
    exe = bin_ / "kaggle"
    exe.write_text(f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
a = sys.argv[1:]
uploads = json.loads(Path({str(tmp_path / "uploads.json")!r}).read_text())
slug, out = a[2], Path(a[a.index("-p") + 1])
if slug not in uploads:
    sys.exit("404")
(out / "casmi-release.json").write_text(uploads[slug])
""")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    if not os.environ["PATH"].startswith(f"{bin_}{os.pathsep}"):
        monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")


def test_a_push_needs_the_exact_bundle_a_local_e2e_passed(receipt, tmp_path, monkeypatch):
    # The local copy's directory name is not its Kaggle id (data/kaggle/assets is marvintmb/casmi-assets).
    ds = {"assets": dataset(tmp_path / "ds", "assets", "assets v1"),
          "overlay-x": dataset(tmp_path / "ds", "overlay-x", "overlay v1")}
    run = scratch(tmp_path, ["m1,CCO", "m2,CC"], ds)
    written = receipt.write(run)
    # Keyed by Kaggle id; the competition mount is not one of ours.
    assert json.loads(written.read_text())["datasets"].keys() == {"marvintmb/casmi-assets", "marvintmb/casmi-overlay-x"}

    (tmp_path / "push").mkdir()
    meta = tmp_path / "push/kernel-metadata.json"
    meta.write_text(json.dumps({"dataset_sources": ["marvintmb/casmi-assets", "marvintmb/casmi-overlay-x"]}))
    kernel = tmp_path / "push/casmi_w1_writer.py"
    kernel.write_text("kernel v1\n")
    fake_kaggle(tmp_path, monkeypatch, {"marvintmb/casmi-assets": "assets v1", "marvintmb/casmi-overlay-x": "overlay v1"})
    assert receipt.check(meta, kernel) == written.stem

    # The upload differs from what passed locally (a restage not uploaded, or uploaded and not rerun): refused.
    fake_kaggle(tmp_path, monkeypatch, {"marvintmb/casmi-assets": "assets v1", "marvintmb/casmi-overlay-x": "overlay v2"})
    with pytest.raises(SystemExit, match="no passing local e2e(.|\n)*differs in marvintmb/casmi-overlay-x"):
        receipt.check(meta, kernel)
    # Another kernel, or a dataset never uploaded: refused.
    fake_kaggle(tmp_path, monkeypatch, {"marvintmb/casmi-assets": "assets v1", "marvintmb/casmi-overlay-x": "overlay v1"})
    kernel.write_text("kernel v2\n")
    with pytest.raises(SystemExit, match="differs in kernel"):
        receipt.check(meta, kernel)
    meta.write_text(json.dumps({"dataset_sources": ["marvintmb/casmi-assets", "marvintmb/casmi-token-y"]}))
    with pytest.raises(SystemExit, match="could not read marvintmb/casmi-token-y"):
        receipt.check(meta, kernel)


def test_a_run_that_leaves_an_answer_out_writes_no_receipt(receipt, tmp_path):
    ds = {"assets": dataset(tmp_path / "ds", "assets", "assets v1")}
    with pytest.raises(SystemExit, match="1 rows missing and 0 blank"):
        receipt.write(scratch(tmp_path, ["m1,CCO"], ds))
    assert not receipt.RECEIPTS.exists()


def test_a_mount_without_a_release_manifest_has_no_identity(receipt, tmp_path):
    bare = tmp_path / "ds/bare"
    bare.mkdir(parents=True)
    with pytest.raises(SystemExit, match="has no casmi-release.json or dataset-metadata.json"):
        receipt.write(scratch(tmp_path, ["m1,CCO", "m2,CC"], {"bare": bare}))
