"""scripts/kaggle/bundle_receipt.py: a push needs a passing local e2e of its exact bundle, as uploaded."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/kaggle/bundle_receipt.py"


@pytest.fixture
def receipt(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("bundle_receipt", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RECEIPTS", tmp_path / "data/kaggle/receipts")
    monkeypatch.setattr(module, "STRESS", {})  # the stress sets' own test below
    (tmp_path / "data/tmp").mkdir(parents=True)
    return module


def dataset(root: Path, name: str, release: str) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "casmi-release.json").write_text(release)
    (d / "dataset-metadata.json").write_text(json.dumps({"id": f"marvintmb/casmi-{name}"}))
    return d


def scratch(tmp_path: Path, rows: list[str], datasets: dict[str, Path], test: str = "e2e") -> Path:
    """A local_e2e.sh scratch: the mounts (the competition's holding test set `test`), the kernel copy and the run's
    submission."""
    s = tmp_path / f"run-{test}"
    (s / "input").mkdir(parents=True)
    (s / "work").mkdir()
    comp = tmp_path / f"test-{test}"
    comp.mkdir()
    (comp / "sample_submission.csv").write_text("molecule_id,smiles\nm1,C\nm2,C\n")
    (comp / "test.parquet").write_text(test)
    (s / "input/competition").symlink_to(comp)
    for name, d in datasets.items():
        (s / "input" / name).symlink_to(d)
    (s / "kernel.py").write_text("kernel v1\n")
    (s / "work/submission.csv").write_text("molecule_id,smiles\n" + "".join(r + "\n" for r in rows))
    return s


def fake_kaggle(tmp_path: Path, monkeypatch, uploads: dict[str, str]) -> None:
    """A `kaggle` on PATH whose `datasets download SLUG -f casmi-release.json -p OUT` writes `uploads[SLUG]`, and
    whose `-f NAME` for another file writes `uploads["SLUG|NAME"]`."""
    bin_ = tmp_path / "bin"
    bin_.mkdir(exist_ok=True)
    (tmp_path / "uploads.json").write_text(json.dumps(uploads))
    exe = bin_ / "kaggle"
    exe.write_text(f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
a = sys.argv[1:]
uploads = json.loads(Path({str(tmp_path / "uploads.json")!r}).read_text())
slug, name, out = a[2], a[a.index("-f") + 1], Path(a[a.index("-p") + 1])
key = slug if name == "casmi-release.json" else slug + "|" + name
if key not in uploads:
    sys.exit("404")
(out / name).write_text(uploads[key])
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


@pytest.mark.parametrize("fault", [None, "legacy", "changed-database", "wrong-pin", "changed-bits", "missing-receipt"])
def test_compact_morgan_replaces_only_a_verified_dense_default(receipt, tmp_path, fault):
    def seal(root, files):
        identities = {}
        for rel, payload in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            identities[str(rel)] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
        (root / receipt.RELEASE).write_text(json.dumps({"files": identities}))

    source = "marvintmb/casmi-overlay-x"
    overlay, base = tmp_path / "casmi-overlay-x", tmp_path / "assets"
    db_bytes = b"db"
    pin = hashlib.sha256(db_bytes).hexdigest()
    binding = "other" if fault == "wrong-pin" else pin
    seal(base, {receipt.DB: db_bytes})
    compact = {receipt.COMPACT_MORGAN / name: b"compact" for name in receipt.COMPACT_FILES}
    compact[receipt.COMPACT_MORGAN / "meta.json"] = json.dumps(
        {"format": "morgan-rows-v1", "fingerprint": "morgan2-2048 bits",
         "source": {"database": {"sha256": binding}}}).encode()
    marker = {} if fault == "legacy" else {"compact_morgan": {"format": "morgan-rows-v1", "database_sha256": binding}}
    seal(overlay, {**compact, Path("src/casmi/models/generate/morgan_rows.py"): b"reader",
                   Path("casmi-overlay.json"): json.dumps(marker).encode()})
    if fault == "changed-database":
        (base / receipt.DB).write_bytes(b"xx")  # same length, different database
    if fault == "changed-bits":
        (overlay / receipt.COMPACT_MORGAN / "gaps.bin").write_bytes(b"Compact")  # same length, different bytes
    if fault == "missing-receipt":
        (overlay / receipt.RELEASE).unlink()
    sources = ["marvintmb/casmi-assets", source, receipt.DENSE_MORGAN, "marvintmb/casmi-torch-site"]
    assert receipt.prefer_compact_morgan(sources, tmp_path) == (sources if fault else sources[:2] + sources[3:])


def test_compressed_runtime_replaces_the_inherited_runtime_attachment(receipt):
    sources = ["marvintmb/casmi-assets", "marvintmb/casmi-torch-site", "marvintmb/casmi-writer-c2"]
    assert receipt.replace_dataset(sources, "casmi-torch", "") == sources
    want = [*sources[:1], "marvintmb/casmi-torch-site-compressed", *sources[2:]]
    assert receipt.replace_dataset(sources, "casmi-torch", "casmi-torch-site-compressed") == want
    with pytest.raises(ValueError, match="expected one dataset"):
        receipt.replace_dataset([*sources, "marvintmb/casmi-torch-legacy"], "casmi-torch", "casmi-torch-site-compressed")


def test_a_run_that_leaves_an_answer_out_writes_no_receipt(receipt, tmp_path):
    ds = {"assets": dataset(tmp_path / "ds", "assets", "assets v1")}
    with pytest.raises(SystemExit, match="1 rows missing and 0 blank"):
        receipt.write(scratch(tmp_path, ["m1,CCO"], ds))
    assert not receipt.RECEIPTS.exists()


def test_a_mount_without_a_release_manifest_has_no_identity(receipt, tmp_path):
    bare = tmp_path / "ds/bare"
    bare.mkdir(parents=True)
    with pytest.raises(SystemExit, match="has no casmi-release.json \\(or casmi-inverse-catalogue.json\\) or dataset-metadata.json"):
        receipt.write(scratch(tmp_path, ["m1,CCO", "m2,CC"], {"bare": bare}))


def test_a_push_needs_every_stress_set_passed_on_the_exact_bundle(receipt, tmp_path, monkeypatch, capsys):
    """After v7 (58747217): a bundle's e2e receipt is not enough; each stress set must have passed on it too, and a
    stress receipt is written only for the set's pinned test set."""
    import hashlib

    monkeypatch.setattr(receipt, "STRESS", {"ood": hashlib.sha256(b"ood").hexdigest(),
                                            "big": hashlib.sha256(b"big").hexdigest()})
    ds = {"assets": dataset(tmp_path / "ds", "assets", "assets v1")}
    base = receipt.write(scratch(tmp_path, ["m1,CCO", "m2,CC"], ds))
    (tmp_path / "push").mkdir()
    meta = tmp_path / "push/kernel-metadata.json"
    meta.write_text(json.dumps({"dataset_sources": ["marvintmb/casmi-assets"]}))
    kernel = tmp_path / "push/casmi_w1_writer.py"
    kernel.write_text("kernel v1\n")
    fake_kaggle(tmp_path, monkeypatch, {"marvintmb/casmi-assets": "assets v1"})
    with pytest.raises(SystemExit, match="has not passed stress set\\(s\\) ood, big"):
        receipt.check(meta, kernel)
    monkeypatch.setenv("STRESS_SET", "ood")
    with pytest.raises(SystemExit, match="not stress set 'ood'"):
        receipt.write(scratch(tmp_path, ["m1,CCO", "m2,CC"], ds, test="ood-older"))
    assert receipt.write(scratch(tmp_path, ["m1,CCO", "m2,CC"], ds, test="ood")).name == f"{base.stem}.ood.json"
    with pytest.raises(SystemExit, match="has not passed stress set\\(s\\) big"):
        receipt.check(meta, kernel)
    monkeypatch.setenv("STRESS_WAIVED", "lead approved the push before big finished")
    assert receipt.check(meta, kernel) == base.stem  # a waiver names its reason and the sets it skips
    assert "WAIVED stress set(s) big" in capsys.readouterr().out
    monkeypatch.delenv("STRESS_WAIVED")
    monkeypatch.setenv("STRESS_SET", "big")
    receipt.write(scratch(tmp_path, ["m1,CCO", "m2,CC"], ds, test="big"))
    assert receipt.check(meta, kernel) == base.stem


def test_a_sealed_inverse_catalogue_is_known_by_its_own_manifest(receipt, tmp_path, monkeypatch):
    """A catalogue has no casmi-release.json; its manifest, which pins every shard file, is its identity locally
    and as uploaded."""
    cat = tmp_path / "ds/inverse-catalogue-v1"
    cat.mkdir(parents=True)
    (cat / "casmi-inverse-catalogue.json").write_text("manifest d52f")
    (cat / "dataset-metadata.json").write_text(json.dumps({"id": "marvintmb/casmi-inverse-catalogue-v1"}))
    ds = {"assets": dataset(tmp_path / "ds", "assets", "assets v1"), "inverse-catalogue-v1": cat}
    written = receipt.write(scratch(tmp_path, ["m1,CCO", "m2,CC"], ds))
    (tmp_path / "push").mkdir()
    meta = tmp_path / "push/kernel-metadata.json"
    meta.write_text(json.dumps({"dataset_sources": ["marvintmb/casmi-assets", "marvintmb/casmi-inverse-catalogue-v1"]}))
    kernel = tmp_path / "push/casmi_w1_writer.py"
    kernel.write_text("kernel v1\n")
    slug = "marvintmb/casmi-inverse-catalogue-v1"
    fake_kaggle(tmp_path, monkeypatch, {"marvintmb/casmi-assets": "assets v1", f"{slug}|casmi-inverse-catalogue.json": "manifest d52f"})
    assert receipt.check(meta, kernel) == written.stem
    fake_kaggle(tmp_path, monkeypatch, {"marvintmb/casmi-assets": "assets v1", f"{slug}|casmi-inverse-catalogue.json": "manifest old"})
    with pytest.raises(SystemExit, match="differs in marvintmb/casmi-inverse-catalogue-v1"):
        receipt.check(meta, kernel)
