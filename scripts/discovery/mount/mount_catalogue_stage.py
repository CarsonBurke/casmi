"""Stage the small, private residual with no query data and no Kaggle operations."""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import mount_zstd
from scripts.discovery import observed_physical_delivery as physical
from scripts.discovery.observed_bundle import require, verified

ROOT = Path("data/tmp/discovery_mount_catalogue_20261212")
TARGET = ROOT / "delivery"
RESIDUAL = "marvintmb/casmi-discovery-residual"
PRESENCE = "marvintmb/casmi-discovery-presence"
GRAPH = "marvintmb/casmi-discovery-physical"
PREVIOUS = "61b688151c365b4a18108133983f1ca7dec3e046359416997534ccafb6fe58f4"
EXCEPTIONS = Path("data/tmp/discovery_mount_graph_20261212/restore.bin")
EXCEPTION_PIN = "0609e3a7de3f28f2a4d5fc4de3bec9a75997a2161ada79d3f433294c9be89d97"
ROOTS = {"adducts.txt", "structure.pt", "transfer.pt", "wheels"}
REBUILT = {"presence/blocks.zst", "graph/native.zst", "identity/smiles.zst"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def data():
    bulk = physical.BUNDLE
    signature = physical.kernel.PIN
    doc = json.loads(verified(bulk / "manifest.json", signature))
    pins = physical.expected(bulk, doc)
    old = json.loads(verified(physical.ROOT / "delivery/local-proof.json", PREVIOUS))
    authority = old["reports"]["catalogue"]["members"]
    require(
        old["manifest"] == signature and set(authority) == set(pins) - physical.READER, "foreign catalogue"
    )
    payload = {}
    signed = {}
    for name, size in authority.items():
        require(size == doc["sizes"][name], "different bulk size")
        if name in REBUILT or name.startswith("group_"):
            continue
        rel = name if Path(name).parts[0] in ROOTS else "PREP/" + name
        payload[rel] = bulk / name
        signed[rel] = pins[name]
    lib = mount_zstd.local()
    (license_file,) = lib.parent.parent.glob("pillow-*.dist-info/licenses/LICENSE")
    require("For Zstandard software" in license_file.read_text(), "missing codec license")
    for name, path, pin in (
        ("graph/restore.bin", EXCEPTIONS, EXCEPTION_PIN),
        ("zstd.bin", lib, mount_zstd.DIGEST),
        ("ZSTD-LICENSE", license_file, sha(license_file)),
    ):
        payload["PREP/" + name] = path
        signed["PREP/" + name] = pin
    return payload, signed


def stage(scope):
    ROOT.mkdir(exist_ok=True)
    require(not TARGET.exists() and not TARGET.is_symlink(), "existing residual")
    paths, pins = data()
    stamp = dict(
        schema="casmi.discovery.mount.v1",
        origin=PREVIOUS,
        id=RESIDUAL,
        outputs=[PRESENCE, GRAPH],
        sizes={name: file.stat().st_size for name, file in paths.items()},
        sha256=pins,
    )
    with TemporaryDirectory(dir=ROOT) as t:
        dest = Path(t) / "delivery"
        residual = dest / "residual"
        residual.mkdir(parents=True)
        anchor = dest / "mount.json"
        physical.write(anchor, stamp)
        pin = sha(anchor)
        paths["mount.json"] = anchor
        pins["mount.json"] = pin
        archive = residual / "residual.tar"
        saved = 0
        with archive.open("xb", buffering=0) as f:
            for name, src in sorted(paths.items()):
                # These two small virtualenv files are NOCOW, so Linux
                # rejects FICLONERANGE into the ordinary archive inode.
                if name in {"PREP/ZSTD-LICENSE", "PREP/zstd.bin"}:
                    raw = verified(src, pins[name])
                    require(len(raw) <= 2 << 20, "oversize encoder")
                    f.write(physical.header(name, len(raw), f.tell()))
                    f.write(raw)
                    f.write(bytes((-len(raw)) % tarfile.BLOCKSIZE))
                else:
                    saved += physical.member(f, src, name)
            f.write(bytes(2 * tarfile.BLOCKSIZE))
            f.write(bytes((-f.tell()) % tarfile.RECORDSIZE))
        verified_sizes = physical.verify_archive(archive, pins)
        total = archive.stat().st_size
        require(
            900_000_000 <= total < 1_020_000_000
            and verified_sizes == {**stamp["sizes"], "mount.json": anchor.stat().st_size},
            "mispriced residual",
        )
        physical.write(
            residual / "dataset-metadata.json",
            dict(id=RESIDUAL, title=RESIDUAL.split("/")[1], licenses=[{"name": "other"}]),
        )
        proof = dict(
            payload=pin,
            archive=sha(archive),
            cloned=saved,
            bytes=total,
            usage=usage.process(),
            scope=scope.report(),
            code=sha(Path(__file__)),
            uploaded=False,
        )
        physical.write(dest / "receipt.json", proof)
        print("Verified", json.dumps(proof), flush=True)
        os.rename(dest, TARGET)


if __name__ == "__main__":
    with usage.Scope() as scope:
        stage(scope)
    print(usage.process(), scope.report())
