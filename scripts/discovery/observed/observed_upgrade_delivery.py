"""Offline package for the original and conditional readers on split immutable sources."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

from casmi import usage
from casmi.inverse import selection_production
from scripts.discovery import observed_path_check as old
from scripts.discovery import observed_physical_delivery as archive
from scripts.discovery import observed_upgrade_launcher as launch
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_bundle_build import digest
from scripts.discovery.observed_physical_stage import replace_once
from scripts.discovery.observed_upgrade_weights import ROOT

RESIDUAL = Path("data/tmp/discovery_mount_catalogue_20261212/delivery/mount.json")
STAMP = "6da63ddbef3c2595d79c5d13c248be44b852d62fe712e01682fcaea6544b8b26"
TEMPLATE = old.ROOT / "delivery"
OLD_RELEASE = "ad340ecd325a27e79447adc9d986994c604c8cea68bb98b9593b1e503bd28ed7"
METADATA = "51fe1a0bc4343bcd33ed2b0ee2d2c8059513837fc07598358167ccab75801ac9"
DATASET = "b67df989660bc63c81b0103451e0c76b89a27d8cce093e224909be245e415cb4"
NEW = ROOT / "separated-hierarchy-fixed"
PATCH = "d190158d8666134efd2ba61ac671d319ec14bee653dcd8aa6152d52bd074db01"
PARITY = {
    "path": "28cc3a7af95fafe5206401ed74841f726570da8c8fe44221d4bd9d59164b258c",
    "separated": "97da085e9cabd27bcfcab0953cb549a40c8e398e71f6dbf6851e44bb9aa55f7f",
}


def artifact(stage, name, bundle, doc, stamp):
    kernel = json.loads(verified(TEMPLATE / "kernel/kernel-metadata.json", METADATA))
    reader = json.loads(verified(TEMPLATE / "reader/dataset-metadata.json", DATASET))
    require(
        kernel["is_private"]
        and kernel["enable_gpu"]
        and not kernel["enable_internet"]
        and reader["id"] == kernel["dataset_sources"][1],
        "unexpected privacy or source declaration",
    )
    pins = doc["pins"]
    if name == "path":
        existing = json.loads(verified(TEMPLATE / "local-proof.json", OLD_RELEASE))
        require(
            existing["manifest"] == digest(bundle / "manifest.json")
            and existing["entry"] == digest(TEMPLATE / "kernel" / kernel["code_file"]),
            "wrong retained release",
        )
        patch = existing["reader"]
    else:
        slug = archive.LABEL + "conditional"
        owner = reader["id"].split("/")[0]
        reader.update(id=owner + "/" + slug, title=slug)
        slug = archive.LABEL + name
        kernel.update(id=owner + "/" + slug, title=slug)
        folder = stage / "reader"
        folder.mkdir()
        archive.write(folder / "dataset-metadata.json", reader)
        tar = folder / "reader.tar"
        files = {
            "manifest.json": digest(bundle / "manifest.json"),
            "serve.zip": pins["source"],
            "run.py": pins["launcher"],
            "products.npy": pins["products"],
            "reader.pt": pins["reader"],
        }
        if "density" in pins:
            files["density/receipt.json"] = pins["density"]
            files["density/density.npz"] = selection_production.TABLE
        cloned = archive.archive(bundle, tar, files)
        entries = archive.verify_archive(tar, files)
        patch = dict(archive=tar.stat().st_size, cloned=cloned, sha256=digest(tar), members=entries)
    kernel.update(
        code_file="observed_split.py",
        dataset_sources=[stamp["id"], reader["id"]],
        kernel_sources=stamp["outputs"],
    )
    return patch, kernel


def probe(program, doc, members, bundle, stamp):
    """Prove that assembly resolves to precisely the previously executed bytes."""
    with TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        inputs = work / "input"
        residual = inputs / "datasets" / stamp["id"] / "residual"
        presence, physical = [inputs / "notebooks" / slug for slug in stamp["outputs"]]
        reader = inputs / "datasets/user/model/reader"
        for path in (residual, reader, presence, physical):
            path.mkdir(parents=True)
        (inputs / program.COMPETITION).symlink_to(old.RAW)
        (residual / "mount.json").symlink_to(RESIDUAL.resolve())
        # Presence and physical output producers already verify each generated
        # block. Their local immutable parent represents those exact files here.
        catalogue = archive.BUNDLE.resolve()
        for key in program.WEIGHTS:
            (residual / key).symlink_to(catalogue / key)
        for key in program.PHYSICAL:
            (physical / key).symlink_to(catalogue / key)
        (presence / "presence").symlink_to(catalogue / "presence")
        for key in {Path(k).parts[0] for k in members}:
            (reader / ("serve.bin" if key == "serve.zip" else key)).symlink_to(bundle / key)
        *mounts, loaded, test = program.paths(inputs)
        run = program.assemble(*mounts, loaded, work / "installed")
        cmd = program.command(run, test, work / "submission.csv", loaded)
        require(
            loaded == doc
            and test.resolve() == old.RAW / "test.parquet"
            and cmd[cmd.index("--pin") + 1] == program.PIN
            and cmd[cmd.index("--policy") + 1] == "products",
            "wrong command or document",
        )
        for key in set(doc["sizes"]) | {"manifest.json"}:
            source = bundle if key in members else catalogue
            require((run.parent / key).samefile(source / key), "changed source " + key)
        return dict(arm=cmd[cmd.index("--arm") + 1], mode=cmd[cmd.index("--transport") + 1])


def qualify(root, stage, name, stamp, scope):
    gpu = json.loads(verified(root / "gpu.json", PARITY[name]))
    pin = gpu["pin"]
    require(
        gpu["identical"] and gpu["summary"]["fallback"]["positions"] == 0,
        "unverified deployment",
    )
    if name == "path":
        require(pin == old.PIN and gpu["independent"]["positions"] == 10000, "changed original")
    else:
        proof = json.loads(verified(root / "patch.json", PATCH))
        require(
            gpu["patch"] == PATCH
            and gpu["scores"]["positions"] == 10000
            and pin == proof["manifest"]
            and gpu["summary"]["contract"] == proof["contract"],
            "changed replacement",
        )
    bundle = (root / "bundle").resolve()
    doc = json.loads(verified(bundle / "manifest.json", pin))
    patch, kernel = artifact(stage, name, bundle, doc, stamp)
    parent = json.loads(verified(old.KERNEL.parent.parent / "local-proof.json", old.PROOF))
    shared = parent["reports"]["catalogue"]["members"]
    members = patch["members"]
    require(
        set(shared).isdisjoint(members)
        and shared | members == doc["sizes"] | {"manifest.json": (bundle / "manifest.json").stat().st_size}
        and all(
            stamp["sizes"][k] == size for k, size in shared.items() if Path(k).parts[0] in launch.WEIGHTS
        ),
        "wrong declaration for split assets",
    )
    marker = Path(launch.__file__).read_bytes()
    marker = replace_once(marker, b"{manifest_sha256}", pin.encode())
    marker = replace_once(marker, b"{residual_sha256}", STAMP.encode())
    folder = stage / "kernel"
    folder.mkdir()
    driver = folder / kernel["code_file"]
    driver.write_bytes(marker)
    archive.write(folder / "kernel-metadata.json", kernel)
    app = ModuleType("split")
    exec(compile(marker, str(driver), "exec"), vars(app))
    config = probe(app, doc, members, bundle, stamp)
    expected = doc["pins"].get("contract", dict(arm="independent", mode="cross"))
    require(all(v == expected[k] for k, v in config.items()), "incompatible launcher")
    report = dict(
        entry=digest(driver),
        manifest=pin,
        residual=STAMP,
        reader=patch,
        kernel=kernel,
        parity=PARITY[name],
        csv=gpu["csv_sha256"],
        configuration=config,
        producer=digest(Path(__file__)),
        usage=usage.process(),
        scope=scope.report(),
        uploaded=False,
    )
    receipt = stage / "receipt.json"
    archive.write(receipt, report)
    print(name, digest(receipt), report["entry"], config, patch["sha256"], patch["archive"])


def stage_both(scope):
    stamp = json.loads(verified(RESIDUAL, STAMP))
    require(stamp["origin"] == old.PROOF and stamp["schema"] == "casmi.discovery.mount.v1", "wrong mount")
    out = ROOT / "split"
    require(not out.exists() and not out.is_symlink(), "already staged")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        for name, root in (("path", old.ROOT), ("separated", NEW)):
            (stage / name).mkdir()
            qualify(root, stage / name, name, stamp, scope)
        stage.rename(out)


if __name__ == "__main__":
    with usage.Scope() as resources:
        stage_both(resources)
    print(usage.process(), resources.report())
