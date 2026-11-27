"""Derive local-only C3 rehearsal mounts from existing verified kernel bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import receipt
from scripts.kaggle.c3_stage_bundle import LOCAL_MANIFEST, V6_FORMAT, v5_assets
from scripts.kaggle.derive_bundle import derive

ARCHIVE = Path("data/tmp")
STOCK = Path("data/kaggle")
LIVE = ARCHIVE / "kaggle_c3_live_20261126"
SHADOW = ARCHIVE / "iso_kaggle_20261124/kaggle/casmi-overlay-isoformer-stage3-v2-shadow"
INCUMBENT = STOCK / "casmi-overlay-s2o-nbl-mk-em1-safe-fix"
WRITER = STOCK / "casmi-writer-c2-slotfill-safe"
KERNEL = ARCHIVE / "kaggle_arms/v7fix/casmi_w1_writer.py"


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError(f"historical rehearsal seam changed: {before[:90]}")
    return text.replace(before, after, 1)


def src_capture(out: Path) -> Path:
    rel = Path("src/casmi/submit.py")
    current = (Path("kaggle/overlay_s2o") / rel).read_text()
    old = (SHADOW / rel).read_text()
    old = replace_once(old, 'ISOFORMER_MODE = "CASMI_ISOFORMER_MODE"', 'C3_CAPTURE = "CASMI_C3_CAPTURE"\n'
                       'ISOFORMER_MODE = "CASMI_ISOFORMER_MODE"')
    old = replace_once(old, "    iso_release = omni\n    counted", "    iso_release = omni\n"
                       '    c3_capture = os.environ.get(C3_CAPTURE)\n    counted')
    before = '''        if iso_mode is not None:
            if iso_mode not in {"shadow", "rerank"} or not iso_binding:
                raise ValueError("IsoFormer requires a staged head and a shadow or rerank mode")
            counted = work / "iso-counted"'''
    after = '''        if iso_mode is not None and (iso_mode not in {"shadow", "rerank"} or not iso_binding):
            raise ValueError("IsoFormer requires a staged head and a shadow or rerank mode")
        if iso_mode is not None or (c3_capture is not None and omni is not None):
            counted = work / "iso-counted"'''
    old = replace_once(old, before, after)
    capture = current.split("    kept_counted = False\n", 1)[1].split(
        "    if counted is not None and iso_mode is not None:", 1,
    )[0]
    old = replace_once(old, "    if counted is not None:\n        try:\n            iso = isoformer_scores",
                       "    kept_counted = False\n" + capture +
                       "    if counted is not None and iso_mode is not None:\n        try:\n            iso = isoformer_scores")
    old = replace_once(old, "        finally:\n            shutil.rmtree(counted, ignore_errors=True)\n    print(",
                       "    if counted is not None and not kept_counted:\n"
                       "        shutil.rmtree(counted, ignore_errors=True)\n    print(")
    path = out / "submit.py"
    path.write_text(old)
    compile(old, str(path), "exec")
    return path


def stage(directory: Path, live: Path) -> None:
    if not (live / LOCAL_MANIFEST).exists():
        raise ValueError("the local C3 asset bundle must be staged before deriving the kernel")
    if "widened" in json.loads((live / LOCAL_MANIFEST).read_text()):
        raise ValueError("widened rehearsal must reuse the signed v5 parent composition")
    directory.mkdir(parents=True)
    a, b = (json.loads((root / "casmi-release.json").read_text())["files"] for root in (INCUMBENT, SHADOW))
    model = {name: dig for name, dig in a.items() if name.startswith("data/models") and
             ("ranker" in name or name.endswith(".pt"))}
    if any(dig != b.get(name) for name, dig in model.items()):
        raise ValueError("the existing counted producer changed the deployed incumbent weights")
    omni = "data/models/omni/omni.json"
    header = json.loads((SHADOW / omni).read_text())
    header.pop("isoformer", None)
    receipt.write(directory / "omni.json", header)
    overlay = derive(SHADOW, "local-c3-overlay", {"src/casmi/submit.py": src_capture(directory),
                                                omni: directory / "omni.json"}, directory)
    h = json.loads((WRITER / "casmi-writer.json").read_text())
    h["arguments"] = {"top": 500, "weight": 2, "policy": "fused"}
    for k in ("aprime", "f0", "slot_fill_sha256"):
        h.pop(k, None)
    receipt.write(directory / "writer.json", h)
    writer = derive(WRITER, "local-c3-legacy-2q", {"w1.py": Path("kaggle/writer/w1.py"),
                                                  "casmi-writer.json": directory / "writer.json"}, directory)

    # This local kernel shares the pinned v7-fix launcher, with the two C3 paths scoped to its work tree.
    kernel = KERNEL.read_text()
    package_manifest = receipt.file_digest(live / "casmi-c3-local.json")
    overlay_manifest = receipt.file_digest(overlay / "casmi-release.json")
    writer_manifest = receipt.file_digest(writer / "casmi-release.json")
    kernel = replace_once(kernel, "    verify(writer)\n", f'''    c3_check_file(overlay / "casmi-release.json", {overlay_manifest!r})
    c3_check_file(writer / "casmi-release.json", {writer_manifest!r})
    verify(overlay, "local C3 overlay")
    verify(writer)
''')
    helpers = f'''
def c3_check_file(path, expected):
    with path.open("rb") as stream:
        observed = hashlib.file_digest(stream, "sha256").hexdigest()
    if path.stat().st_size != expected["bytes"] or observed != expected["sha256"]:
        raise ValueError(f"local C3 artifact changed: {{path.name}}")


def c3_bundle(marker):
    c3_check_file(marker, {package_manifest!r})
    bundle = marker.parent
    files = json.loads(marker.read_text())["files"]
    actual = {{p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}}
    if actual - {{marker.name}} != set(files):
        raise ValueError("local C3 mount has an unbound file or a missing file")
    for name, record in files.items():
        if name.endswith(".py"):
            c3_check_file(bundle / name, record)
    return bundle


def c3_publish(candidate, out, expected):
    import tempfile

    fd, path = tempfile.mkstemp(dir=out.parent, prefix=".c3-")
    stage = Path(path)
    try:
        with os.fdopen(fd, "wb") as dest, candidate.open("rb") as src:
            shutil.copyfileobj(src, dest)
        c3_check_file(stage, expected)
        stage.replace(out)
    except BaseException:
        stage.unlink(missing_ok=True)
        raise


'''
    kernel = replace_once(kernel, "def stamp(what: str) -> None:\n", helpers + "def stamp(what: str) -> None:\n")
    at = '        run(writer / "w1.py", "--release", writer, "--source", source,'
    active = '''        c3_env = {
            "CASMI_C3_PARENT": "1",
            "CASMI_C3_CAPTURE": str(work / "c3-capture"),
            "CASMI_CACHE_ROOT": str(TREE / "data/cache"),
            "NUMBA_CACHE_DIR": str(work / "c3-numba"),
        }
'''
    kernel = replace_once(kernel, at, active + at)
    keyword = "            extra_env={**inverse_catalogue_env(w1_header, overlay, assets), **domains})"
    after = """        # The legacy Python process and its CUDA allocator have exited.
        c3_work = work / "c3"
        try:
            c3_marker = find("casmi-c3-local.json")
            if "c3" in os.environ.get("CASMI_FAULT", "").split(","):
                raise RuntimeError("c3: injected fault")
            bundle = c3_bundle(c3_marker)
            run(bundle / "kaggle/writer/c3_pipeline.py", "--bundle", bundle, "--capture", work / "c3-capture",
                "--test", TREE / "data/test", "--parent", work / "c3-parent.parquet",
                "--legacy-answers", work / "c3-baseline.parquet", "--sample", sample,
                "--out", c3_work, "--workers", workers, path=bundle / "src", module=False,
                extra_env={**c3_env, "PYTHONDONTWRITEBYTECODE": "1"})
            proof = json.loads((c3_work / "pipeline.json").read_text())
            c3_check_file(c3_marker, proof["inputs"]["bundle"])
            message = "C3 local rehearsal: " + json.dumps(proof["config"])
            c3_publish(c3_work / "candidate.csv", out, proof["inputs"]["candidate"])
        except Exception as error:
            note(ledger, "fell_back", "c3", error=str(error)[:2000])
            stamp(f"FALLBACK: c3 ({error}); pure legacy +2q answers retained")
        else:
            with contextlib.suppress(OSError):
                stamp(message)
"""
    kernel = replace_once(kernel, keyword, keyword.replace("**domains", "**domains, **c3_env") + "\n" + after.rstrip())
    path = directory / "kernel.py"
    path.write_text(kernel)
    compile(kernel, str(path), "exec")
    receipt.write(directory / "composition.json", {
        "format": "casmi-c3-local-rehearsal-v1", "kernel": receipt.file_digest(path),
        "overlay": str(overlay.resolve()), "writer": str(writer.resolve()), "package": str(live.resolve()),
        "package_manifest": package_manifest, "overlay_manifest": overlay_manifest, "writer_manifest": writer_manifest,
        "incumbent_weights_matched": len(model),
    })


def stage_widened(directory: Path, live: Path, from_v5: Path) -> None:
    """Reuse the qualified v5 launcher and parent mounts with a distinct v6 package."""
    meta, old_package, old_manifest = v5_assets(from_v5)
    marker = live / LOCAL_MANIFEST
    current = json.loads(marker.read_text())
    if (current["format"] != old_manifest["format"] or current["status"] != old_manifest["status"]
            or current["checkpoint_sha256"] != old_manifest["checkpoint_sha256"]
            or current["legacy_policy"] != old_manifest["legacy_policy"]
            or current.get("widened", {}).get("format") != V6_FORMAT):
        raise ValueError("v6 package and v5 composition must share the same qualified parent policy")
    for name, digest in old_manifest["files"].items():
        if not name.endswith(".py") and current["files"].get(name) != digest:
            raise ValueError(f"v6 changed a signed v5 parent asset: {name}")
    for key in ("overlay", "writer"):
        expected = meta[f"{key}_manifest"]
        if receipt.file_digest(Path(meta[key]) / "casmi-release.json") != expected:
            raise ValueError(f"the original v5 {key} mount is no longer available")
    template = from_v5 / "kernel.py"
    if receipt.file_digest(template) != meta["kernel"]:
        raise ValueError("the qualified v5 launcher changed")
    parent, package = receipt.file_digest(old_package / LOCAL_MANIFEST), receipt.file_digest(marker)
    if parent == package:
        raise ValueError("v6 must be a distinct local C3 package")
    kernel = replace_once(template.read_text(), f"    c3_check_file(marker, {parent!r})",
                          f"    c3_check_file(marker, {package!r})")
    compile(kernel, str(directory / "kernel.py"), "exec")
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(directory)
    with TemporaryDirectory(prefix=f".{directory.name}-", dir=directory.parent) as stage_root:
        destination = Path(stage_root) / "rehearsal"
        destination.mkdir()
        path = destination / "kernel.py"
        path.write_text(kernel)
        receipt.write(destination / "composition.json", meta | {
            "kernel": receipt.file_digest(path), "package": str(live.resolve()), "package_manifest": package,
            "base_composition": receipt.file_digest(from_v5 / "composition.json"),
            "variant": "active-v6", "widened_budget_pct": current["widened"]["budget_pct"],
        })
        destination.rename(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--package", type=Path, default=LIVE / "package-v3")
    parser.add_argument("--from-v5", type=Path, help="qualified v5 composition to reuse for active-v6")
    a = parser.parse_args()
    if a.from_v5 is None:
        stage(a.out, a.package)
    else:
        stage_widened(a.out, a.package, a.from_v5)
