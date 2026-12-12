"""Bind one learned conditional response. The earlier balanced inverse mount remains untouched."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch

from casmi import usage
from scripts.discovery import observed_physical_delivery as delivery
from scripts.discovery import observed_product_mount as mount
from scripts.discovery import observed_product_stage as product
from scripts.discovery import observed_reprice_delta as delta
from scripts.discovery import observed_reprice_visible as prior
from scripts.discovery import observed_ring_guard as guard
from scripts.discovery import observed_scalar_reference as reference
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_physical_stage import replace_once
from scripts.discovery.refit_model_data import digest

ROOT = reference.ROOT
RELEASE = ROOT / "release"
WITNESS = "7132e41cd1d945934b8be0f72638b2f8622ea7d509e1ba1e00d5e34add35eb16"
GUARD = "217eb2418d029d9595fb4ffc796729b2973498c6231a348df8344ea960c3a050"
MODEL = "b06061397b14d284f71753b5d2d89f04b563fa6d79e4e422210906f78f4fd62d"
DECISION = "07961dbf8a6d4945bfded4749fde733b272768b135e13fabe53bd62d563dab0c"
PATH = "casmi/inverse/conditional_innovation.py"


def render(source, path):
    ring = json.loads(verified(ROOT.parent / "discovery_observed_ring_guard_20261212/probe.json", GUARD))
    decision = json.loads(verified(prior.ROOT / "visible.json", DECISION))
    priced = delta.bind(source, prior.ADAPTER)
    require(
        hashlib.sha256(priced).hexdigest() == decision["new_bytes"]["patched_src"]
        and ring["adapter"] == digest(guard.__file__)
        and ring["source"] == decision["new_bytes"]["reader_src"] == hashlib.sha256(source).hexdigest()
        and ring["counts"][0] == 9,
        "different isolated controls",
    )
    with ZipFile(io.BytesIO(guard.bind(priced))) as z:
        files = {k: z.read(k) for k in z.namelist()}
    files[PATH] = delta.checked(PATH, MODEL)
    body = replace_once(
        files[delta.SERVICE],
        b"import cooperative_cleavage, selection_production",
        b"import conditional_innovation, selection_production",
    )
    body = replace_once(body, b"in cooperative_cleavage.ARMS", b'== "scalar"')
    files[delta.SERVICE] = replace_once(
        body, b"model = cooperative_cleavage.Reader(arm)", b"model = conditional_innovation.Reader(arm)"
    )
    with ZipFile(io.BytesIO(source)) as baseline:
        require(
            {k for k in baseline.namelist() if baseline.read(k) != files[k]} == {delta.SERVICE, guard.PATHS},
            "unexpected gate or chemistry edit",
        )
    with ZipFile(path, "x") as archive:
        for name, data in sorted(files.items()):
            compile(data, name, "exec")
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


def response(stage, previous):
    parent = mount.RELEASE / "reader"
    manifest = json.loads(verified(parent / "manifest.json", previous["manifest"]))
    pins = manifest["pins"]
    require(
        pins["contract"]
        == dict(arm="like", mode="absolute", compact=False, inverse="balanced", density="fixed")
        and pins["inverse"] == digest(mount.RELEASE / "inverse/inverse.pt")
        and previous["marker"] == digest(mount.RELEASE / "inverse/inverse.json"),
        "different retrieval or calibration regime",
    )
    witness = json.loads(verified(ROOT / "reference.json", WITNESS))
    net, settings = reference.state()
    require(
        witness["fit"] == reference.FIT
        and witness["settings"] == settings
        and witness["reader"] == digest(reference.__file__)
        and witness["gate"] == prior.GATE
        and witness["source"] == prior.SOURCE,
        "different response state",
    )
    for name, seal in (
        ("products.npy", pins["products"]),
        ("density/receipt.json", pins["density"]),
        ("density/density.npz", product.upstream.selection_production.TABLE),
    ):
        product.upstream.transfer(parent / name, stage / name, seal)
    weights = net.state_dict()
    torch.save(weights, stage / "reader.pt")
    frozen = torch.load(stage / "reader.pt", weights_only=True)
    require(
        frozen.keys() == weights.keys()
        and all(torch.equal(value, weights[key]) for key, value in frozen.items()),
        "incomplete scalar state",
    )
    launcher = verified(parent / "run.py", pins["launcher"])
    launcher = replace_once(launcher, b'"like"', b'"scalar"')
    compile(launcher, "run.py", "exec")
    (stage / "run.py").write_bytes(launcher)
    render(verified(parent / "serve.zip", pins["source"]), stage / "serve.zip")
    checks = {str(p.relative_to(stage)): digest(p) for p in stage.rglob("*") if p.is_file()}
    pins["contract"]["arm"] = reference.ARM
    pins.update(
        reader=checks["reader.pt"],
        launcher=checks["run.py"],
        source=checks["serve.zip"],
        decision=dict(model="innovation", settings=settings),
    )
    manifest["sizes"].update({k: (stage / k).stat().st_size for k in checks})
    delivery.write(stage / "manifest.json", manifest)
    checks["manifest.json"] = digest(stage / "manifest.json")
    return checks


def pack(stage):
    previous = json.loads(verified(mount.RELEASE / "release.json", mount.LOCK))
    base = stage / "reader"
    dataset = stage / "delivery/reader"
    kernel = stage / "delivery/kernel"
    for directory in (base, dataset, kernel):
        directory.mkdir(parents=True)
    # Only for the isolated mount rehearsal. No inverse bytes in either new deliverable.
    (stage / "inverse").symlink_to(mount.RELEASE / "inverse", target_is_directory=True)
    checks = response(base, previous)
    cfg = json.loads(
        verified(product.mounts.TEMPLATE / "reader/dataset-metadata.json", product.mounts.DATASET)
    )
    identity = product.version(dataset, "overlap", cfg)
    tar = dataset / "reader.tar"
    shared = delivery.archive(base, tar, checks)
    reader = dict(
        id=identity,
        archive=tar.stat().st_size,
        shared=shared,
        sha256=digest(tar),
        members=delivery.verify_archive(tar, checks),
    )
    metadata = json.loads(
        verified(mount.RELEASE / "delivery/kernel/kernel-metadata.json", previous["kernel"])
    )
    require(
        metadata["dataset_sources"][-2:] == [previous["inverse"]["id"], previous["reader"]["id"]]
        and identity != previous["reader"]["id"]
        and metadata["is_private"]
        and metadata["enable_gpu"]
        and not metadata["enable_internet"],
        "unexpected kernel sources or permissions",
    )
    slug = delivery.LABEL + reference.ARM
    metadata["dataset_sources"][-1] = identity
    metadata.update(id=metadata["id"].split("/")[0] + "/" + slug, title=slug, code_file="observed_scalar.py")
    delivery.write(kernel / "kernel-metadata.json", metadata)
    script = kernel / metadata["code_file"]
    script.write_bytes(product.split(checks["manifest.json"], previous["marker"]))
    return dict(
        inverse=previous["inverse"],
        marker=previous["marker"],
        catalog=previous["catalog"],
        reader=reader,
        manifest=checks["manifest.json"],
        kernel=digest(kernel / "kernel-metadata.json"),
        script=digest(script),
        parents=dict(
            balanced=mount.LOCK, fit=reference.FIT, pricing=DECISION, reference=WITNESS, inventory=GUARD
        ),
    )


def publish(scope):
    require(not RELEASE.exists(), "already staged")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "stage"
        receipt = pack(stage)
        receipt.update(producer=digest(__file__), usage=usage.process(), scope=scope.report())
        delivery.write(stage / "release.json", receipt)
        stage.rename(RELEASE)
    print(digest(RELEASE / "release.json"), receipt["reader"], receipt["usage"], receipt["scope"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
