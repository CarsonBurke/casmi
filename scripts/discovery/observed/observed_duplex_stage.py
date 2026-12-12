"""Apply the measured Duplex overlay to the sealed joint writer package."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from casmi import usage
from scripts.discovery import observed_writer_stage as writer
from scripts.discovery import retrieval_overlay as duplex
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.refit_model_data import digest

ROOT = writer.ROOT.parent / "discovery_observed_duplex_20261212"
RELEASE = ROOT / "release"
PARENT = "9445d4ee7d958250b2a535186e04d0e0e27571ed827f93bb946b1a3afaa1fae1"
MARKER = "cbffd69e1be0b2ab4ae10d0fe64374cbc7be4d7732e549b7ebce6536b7336f77"
CERTIFICATE = "6d097969e87f22d196221a8ac47afebfbad2eaa71487b0f1990aec535ead7528"
FIT = "ee3aa6a5294897c51b74cb4c816eca518c7ad5d42693435ec8abe81684f3eeeb"
delivery = writer.delivery


def code(source, dest, proof):
    with ZipFile(io.BytesIO(source)) as old:
        files = {k: old.read(k) for k in old.namelist()}
    model, contract, guard = (
        writer.D + k + ".py" for k in ("runtime", "observed_product_runtime", "observed_writer_c_graph")
    )
    require(hashlib.sha256(files[model]).hexdigest() == duplex.parent.RUNTIME, "unexpected source")
    files[model] = duplex.render()
    require(hashlib.sha256(files[model]).hexdigest() == proof["runtime"], "changed runtime")
    files[contract] = writer.patch(files[contract], [('inverse="balanced"', 'inverse="duplex"')])
    require(guard in files, "missing certificate guard")
    files[guard] = verified(Path(__file__).with_name("observed_writer_c_graph.py"), CERTIFICATE)
    with ZipFile(dest, "x") as z:
        for key, value in sorted(files.items()):
            compile(value, key, "exec")
            z.writestr(ZipInfo(key), value, compress_type=ZIP_DEFLATED)


def archive(stage, kind, slug, checks):
    dest = stage / "delivery" / kind
    dest.mkdir(parents=True)
    mounts = writer.product.mounts
    cfg = json.loads(verified(mounts.TEMPLATE / "reader/dataset-metadata.json", mounts.DATASET))
    name = writer.product.version(dest, slug, cfg)
    path = dest / (kind + ".tar")
    shared = delivery.archive(stage / kind, path, checks)
    return dict(
        id=name,
        archive=path.stat().st_size,
        shared=shared,
        sha256=digest(path),
        members=delivery.verify_archive(path, checks),
    )


def build(stage, seal):
    proof = json.loads(verified(duplex.ROOT / "overlay.json", seal))
    prior = json.loads(verified(writer.RELEASE / "release.json", PARENT))
    old = writer.RELEASE / "reader"
    doc = json.loads(verified(old / "manifest.json", prior["manifest"]))
    pins = doc["pins"]
    inverse, reader, kernel = (stage / folder for folder in ("inverse", "reader", "delivery/kernel"))
    for directory in (inverse, reader, kernel):
        directory.mkdir(parents=True)
    stamp, ancestry = duplex.install(inverse, FIT)
    require(ancestry == proof["ancestry"] and stamp == ancestry["weights"], "uncertified overlay")
    delivery.write(inverse / "inverse.json", dict(weights=stamp, arm="duplex", fit=FIT))
    marker = digest(inverse / "inverse.json")
    primary = archive(stage, "inverse", "duplex-model", {"inverse.pt": stamp, "inverse.json": marker})
    for name, pin in (
        ("reader.pt", pins["reader"]),
        ("products.npy", pins["products"]),
        ("run.py", pins["launcher"]),
        ("density/receipt.json", pins["density"]),
        ("density/density.npz", writer.product.upstream.selection_production.TABLE),
    ):
        writer.product.upstream.transfer(old / name, reader / name, pin)
    code(verified(old / "serve.zip", pins["source"]), reader / "serve.zip", ancestry)
    checks = {str(f.relative_to(reader)): digest(f) for f in reader.rglob("*") if f.is_file()}
    pins.update(source=checks["serve.zip"], inverse=stamp)
    require(pins["contract"]["inverse"] == "balanced", "unexpected inverse")
    pins["contract"]["inverse"] = "duplex"
    doc["sizes"].update({k: (reader / k).stat().st_size for k in checks})
    doc["sizes"]["inverse.pt"] = ancestry["bytes"]
    delivery.write(reader / "manifest.json", doc)
    manifest = checks["manifest.json"] = digest(reader / "manifest.json")
    patch = archive(stage, "reader", "duplex-joint", checks)
    entry = writer.RELEASE / "delivery/kernel"
    meta = json.loads(verified(entry / "kernel-metadata.json", prior["kernel"]))
    require(meta["dataset_sources"][1:3] == [prior["inverse"]["id"], prior["reader"]["id"]], "wrong mounts")
    body = writer.patch(
        verified(entry / meta["code_file"], prior["script"]),
        [(prior["manifest"], manifest), (MARKER, marker)],
    )
    slug = delivery.LABEL + "duplex"
    meta["dataset_sources"][1:3] = [primary["id"], patch["id"]]
    meta.update(id=meta["id"].split("/")[0] + "/" + slug, title=slug, code_file="observed_duplex.py")
    script = kernel / meta["code_file"]
    compile(body, str(script), "exec")
    script.write_bytes(body)
    delivery.write(kernel / "kernel-metadata.json", meta)
    return dict(
        parent=PARENT,
        fit=FIT,
        overlay=seal,
        guard=CERTIFICATE,
        reader=patch,
        inverse=primary,
        catalog=prior["catalog"],
        extras=prior["extras"],
        manifest=manifest,
        marker=marker,
        script=digest(script),
        kernel=digest(kernel / "kernel-metadata.json"),
        producer=digest(__file__),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("overlay")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        with usage.Scope() as scope:
            report = build(stage, args.overlay)
        report.update(scope=scope.report(), usage=usage.process())
        delivery.write(stage / "release.json", report)
        require(not RELEASE.exists(), "already published")
        stage.rename(RELEASE)
        print(digest(RELEASE / "release.json"), report)
