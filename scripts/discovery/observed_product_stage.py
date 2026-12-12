"""Offline packaging of a replaceable single-state response and one independent inverse mount."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch

from casmi import usage
from scripts.discovery import deployment_inverse_overlay as overlay
from scripts.discovery import observed_geometry_combined as physical
from scripts.discovery import observed_geometry_isolated as archive
from scripts.discovery import observed_geometry_stage as previous
from scripts.discovery import observed_physical_delivery as delivery
from scripts.discovery import observed_upgrade_delivery as mounts
from scripts.discovery import observed_upgrade_launcher as launcher
from scripts.discovery import observed_upgrade_stage as upstream
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_physical_stage import replace_once
from scripts.discovery.refit_model_data import digest

ROOT = Path("data/tmp/discovery_observed_product_20261212")
TARGET = ROOT / "release"
INVERSE = "475440cf84b46987b4efeac9d5e0650e287e0fe3994f3c41b954a8f762cee162"
PARITY = "0a11e1fc6a3cc89d7bb1e79f00e0a11fc8d0d9c3a0ad2bb070cbdbc6cc01686a"
LAUNCH = "1bf987c6169a20b02ff4663d65c6d2f2558e2a3000c83b2410b0c1a5ab8d6783"
ARM = "like"
D = "scripts/discovery/"


def reader_code(path):
    with ZipFile(io.BytesIO(archive.verified(archive.ROOT / "geometry.zip", archive.ARCHIVE))) as z:
        files = {name: z.read(name) for name in z.namelist()}
    core = D + "observed_physical_runtime.py"
    files[core] = replace_once(
        files[core], b'root / "structure.pt", pins["structure"]', b'root / "inverse.pt", pins["inverse"]'
    )
    for name in ("observed_geometry_novel", "observed_product_runtime"):
        files[D + name + ".py"] = Path(__file__).with_name(name + ".py").read_bytes()
    # Keep previous primitives but remove the obsolete entry point and scoring hooks.
    del files[D + "observed_upgrade_runtime.py"]
    files[D + "observed_upgrade_reader.py"] = previous.source.selected(
        previous.source.source_file(D + "observed_upgrade_reader"),
        "shift",
        "from casmi.inverse import selection_density\n" + previous.CHECK,
    )
    require(
        hashlib.sha256(files[D + "runtime.py"]).hexdigest() == overlay.RUNTIME,
        "different Structure evaluator",
    )
    with ZipFile(path, "x") as out:
        for key, src in sorted(files.items()):
            compile(src, key, "exec")
            out.writestr(ZipInfo(key), src, compress_type=ZIP_DEFLATED)


def entrypoint(prior):
    body = verified(previous.BASE / "run.py", prior["launcher"])
    body = replace_once(body, b'"separated"', json.dumps(ARM).encode())
    body = replace_once(body, b'"hierarchy"', b'"absolute"')
    body = replace_once(body, b"observed_upgrade_runtime", b"observed_product_runtime")
    compile(body, "run.py", "exec")
    return body


def split(pin, inverse):
    body = verified(Path(launcher.__file__), LAUNCH)
    for old, new in (
        (b"{manifest_sha256}", pin.encode()),
        (b"{residual_sha256}", mounts.STAMP.encode()),
        (b'"structure.pt", ', b""),
        (
            b'    presence = find("presence/receipt.json", pins["presence"])',
            b'    presence = find("presence/receipt.json", pins["presence"])\n'
            b'    inverse = find("inverse.json", "' + inverse.encode() + b'", "inverse")',
        ),
        (
            b"return reader, presence, physical, residual, doc",
            b"return reader, presence, physical, residual, inverse, doc",
        ),
        (b"residual, doc, root):", b"residual, inverse, doc, root):"),
        (b'sources = {"presence": presence,', b'sources = {"inverse.pt": inverse, "presence": presence,'),
        (b"(presence, physical, residual, reader)", b"(presence, physical, residual, inverse, reader)"),
        (b"residual, doc, test = paths", b"residual, inverse, doc, test = paths"),
        (b"residual, doc, Path(work)", b"residual, inverse, doc, Path(work)"),
    ):
        body = replace_once(body, old, new)
    compile(body, "observed_product.py", "exec")
    return body


def version(dest, name, config):
    slug = delivery.LABEL + name
    config = dict(config, id=config["id"].split("/")[0] + "/" + slug, title=slug)
    delivery.write(dest / "dataset-metadata.json", config)
    return config["id"]


def inverse(stage):
    proof = json.loads(verified(overlay.ROOT / "proof.json", INVERSE))["arms"]["balanced"]
    stamp, ancestry = overlay.install(stage, "balanced")
    require(ancestry == proof["ancestry"] and stamp == ancestry["weights"], "different inverse")
    delivery.write(stage / "inverse.json", dict(weights=stamp, arm="balanced", fit=ancestry["fit"]))
    return {"inverse.pt": stamp, "inverse.json": digest(stage / "inverse.json")}


def response(stage, primary, *, compact=False):
    parity = json.loads(verified(archive.ROOT / "like.json", PARITY))
    expected = ["cooperative_cleavage", ARM, physical.FIT, physical.LOCK]
    require(
        parity["controls"] == {"combined": expected}
        and parity["archive"] == archive.ARCHIVE
        and all(not x["native"]["combined"]["changed"] for x in parity["panels"].values()),
        "unverified reader",
    )
    parent = json.loads(verified(previous.BASE / "manifest.json", previous.MANIFEST))
    pins, sizes = parent["pins"], parent["sizes"]
    require(pins.pop("structure") == overlay.STRUCTURE, "changed residual")
    del sizes["structure.pt"]
    for name, seal in (
        ("products.npy", pins["products"]),
        ("density/receipt.json", pins["density"]),
        ("density/density.npz", upstream.selection_production.TABLE),
    ):
        upstream.transfer(previous.BASE / name, stage / name, seal)
    _, payload = physical.state()
    state = payload[ARM]
    torch.save(state, stage / "reader.pt")
    require(
        all(
            torch.equal(value, state[key])
            for key, value in torch.load(stage / "reader.pt", weights_only=True).items()
        ),
        "changed physical parameters",
    )
    reader_code(stage / "serve.zip")
    (stage / "run.py").write_bytes(entrypoint(pins))
    checks = {str(p.relative_to(stage)): digest(p) for p in stage.rglob("*") if p.is_file()}
    if compact:
        import numpy as np

        from scripts.discovery import observed_search_acquisition_fit

        weights = observed_search_acquisition_fit.load(
            "bb582afbbaab956d71ced1a97b9e7cf6ea4a246ddc7b393d961a6c09c0e65cac"
        )[0]
        require(weights.shape == (22,) and weights.dtype == np.float64, "unexpected acquisition channels")
        np.save(stage / "compact.npy", weights, allow_pickle=False)
        pins["compact"] = checks["compact.npy"] = digest(stage / "compact.npy")
    pins.update(
        contract=dict(arm=ARM, mode="absolute", density="fixed", inverse="balanced", compact=compact),
        source=checks["serve.zip"],
        launcher=checks["run.py"],
        reader=checks["reader.pt"],
        inverse=primary["inverse.pt"],
    )
    sizes.update({k: (stage / k).stat().st_size for k in checks})
    sizes["inverse.pt"] = (stage.parent / "inverse" / "inverse.pt").stat().st_size
    delivery.write(stage / "manifest.json", parent)
    checks["manifest.json"] = digest(stage / "manifest.json")
    return checks


def bundle(stage, name, checks):
    directory = stage / "delivery" / name
    directory.mkdir(parents=True)
    slug = "balanced" if name == "inverse" else "cooperative"
    cfg = json.loads(verified(mounts.TEMPLATE / "reader/dataset-metadata.json", mounts.DATASET))
    identity = version(directory, slug, cfg)
    path = directory / (name + ".tar")
    shared = delivery.archive(stage / name, path, checks)
    members = delivery.verify_archive(path, checks)
    return dict(id=identity, archive=path.stat().st_size, shared=shared, sha256=digest(path), members=members)


def stage_release(stage):
    for folder in ("reader", "inverse", "delivery/kernel"):
        (stage / folder).mkdir(parents=True)
    weights = inverse(stage / "inverse")
    checks = response(stage / "reader", weights)
    primary = bundle(stage, "inverse", weights)
    patch = bundle(stage, "reader", checks)
    cfg = json.loads(verified(mounts.TEMPLATE / "kernel/kernel-metadata.json", mounts.METADATA))
    stamp = json.loads(verified(mounts.RESIDUAL, mounts.STAMP))
    slug = delivery.LABEL + ARM
    require(cfg["is_private"] and not cfg["enable_internet"] and cfg["enable_gpu"], "wrong execution")
    cfg.update(
        id=cfg["id"].split("/")[0] + "/" + slug,
        title=slug,
        dataset_sources=[stamp["id"], primary["id"], patch["id"]],
        kernel_sources=stamp["outputs"],
        code_file="observed_product.py",
    )
    entry = stage / "delivery/kernel"
    delivery.write(entry / "kernel-metadata.json", cfg)
    script = entry / cfg["code_file"]
    script.write_bytes(split(checks["manifest.json"], weights["inverse.json"]))
    return dict(
        manifest=checks["manifest.json"],
        marker=weights["inverse.json"],
        inverse=primary,
        reader=patch,
        catalog=mounts.STAMP,
        parents=dict(fit=physical.FIT, inverse=INVERSE, parity=PARITY, geometry=archive.ARCHIVE),
        script=digest(script),
        kernel=digest(entry / "kernel-metadata.json"),
    )


def publish(scope):
    require(not TARGET.exists(), "already staged")
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "stage"
        doc = stage_release(stage)
        doc.update(producer=digest(__file__), usage=usage.process(), scope=scope.report())
        delivery.write(stage / "release.json", doc)
        stage.rename(TARGET)
    print(
        digest(TARGET / "release.json"),
        doc["inverse"]["archive"],
        doc["reader"]["archive"],
        doc["usage"],
        doc["scope"],
    )


if __name__ == "__main__":
    with usage.Scope() as resources:
        publish(resources)
