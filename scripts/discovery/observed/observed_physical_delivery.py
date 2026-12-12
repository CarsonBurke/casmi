"""Private publication staging, entirely offline. The bulk and small revision are independent TARs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import struct
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import observed_physical_kaggle as kernel
from scripts.discovery import observed_search
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.panel_spectra import ADDUCTS_SHA

ROOT = Path("data/tmp/discovery_observed_physical_20261212/environment")
BUNDLE = ROOT / "bundle"
LABEL = "casmi-discovery-"
READER = {"manifest.json", "run.py", "serve.zip", "products.npy", "environment.pt"}
# Linux _IOW(0x94, 13, struct file_clone_range)
CLONE_RANGE = 0x4020940D
ALIGN = 4096


def header(name, size, offset):
    """Align each payload with PAX advisory comment records, including the >8GiB block bank."""
    entry = tarfile.TarInfo(name)
    entry.size = size
    entry.mode = 0o644
    if size < ALIGN:
        return entry.tobuf(tarfile.PAX_FORMAT)
    for pad in range(1, ALIGN // tarfile.BLOCKSIZE + 1):
        entry.pax_headers = {"comment": "." * (pad * tarfile.BLOCKSIZE - 128)}
        raw = entry.tobuf(tarfile.PAX_FORMAT)
        if (offset + len(raw)) % ALIGN == 0:
            return raw
    raise ValueError("unalignable archive member")


def member(out, source, name):
    """Share all complete Btrfs pages. Never fall back to a large byte copy."""
    require(source.is_file() and not source.is_symlink(), "non-regular member")
    with source.open("rb", buffering=0) as f:
        size = os.fstat(f.fileno()).st_size
        out.write(header(name, size, out.tell()))
        cloned = size - size % ALIGN
        if cloned:
            where = out.tell()
            fcntl.ioctl(out.fileno(), CLONE_RANGE, struct.pack("=qQQQ", f.fileno(), 0, cloned, where))
            out.seek(where + cloned)
            f.seek(cloned)
        tail = f.read(ALIGN)
        require(len(tail) == size - cloned, "changed member")
        out.write(tail)
        out.write(bytes((-size) % tarfile.BLOCKSIZE))
        return cloned


def archive(root, path, items):
    shared = 0
    with path.open("xb", buffering=0) as out:
        for name in sorted(items):
            shared += member(out, root / name, "serve.bin" if name == "serve.zip" else name)
        out.write(bytes(2 * tarfile.BLOCKSIZE))
        out.write(bytes((-out.tell()) % tarfile.RECORDSIZE))
    return shared


def expected(base, doc):
    pins = doc["pins"]
    presence = json.loads(verified(base / "presence/receipt.json", pins["presence"]))
    graph = json.loads(verified(base / "graph/identity.json", pins["graph"]))
    identity = json.loads(verified(base / "identity/identity.json", pins["identity"]))
    certs = identity["certs"]
    out = {
        "manifest.json": kernel.PIN,
        "adducts.txt": ADDUCTS_SHA,
        "products.npy": pins["products"],
        "presence/receipt.json": pins["presence"],
        "presence/index.npz": presence["index"],
        "presence/blocks.zst": presence["sha256"],
        "graph/identity.json": pins["graph"],
        "graph/native.zst": graph["blocks"],
        "identity/identity.json": pins["identity"],
        "identity/shared.npz": certs["shared"],
        "serve.zip": pins["source"],
        "run.py": pins["launcher"],
        **{"identity/" + k + ".npy": v for k, v in certs["keys"].items()},
        **{"identity/" + k + ".zst": identity[k]["blocks"] for k in ("public", "smiles")},
        **{"group_" + k + ".npy": v for k, v in observed_search.PINS.items()},
        **{"wheels/" + k: v for k, v in pins["wheels"].items()},
        **{k + ".pt": pins[k] for k in ("structure", "transfer", "environment")},
    }
    require(set(out) == set(doc["sizes"]) | {"manifest.json"}, "scope differs from signed manifest")
    return out


def verify_archive(path, checks):
    """Hash every archived payload against its producer, including all unqueried blocks."""
    with tarfile.open(path, "r:") as tf:
        seen = {}
        for info in tf:
            name = "serve.zip" if info.name == "serve.bin" else info.name
            require(info.isfile() and name in checks and name not in seen, "unrequested archive entry")
            data = checks[name]
            f = tf.extractfile(info)
            parts = ((info.size, 0, data),) if isinstance(data, str) else data
            total = 0
            begin = info.offset_data
            for width, _, proof in parts:
                remaining = width
                sha = hashlib.sha256()
                while remaining:
                    block = f.read(min(remaining, 8 << 20))
                    require(block, "short archive entry")
                    sha.update(block)
                    remaining -= len(block)
                    total += len(block)
                    if info.offset_data + total - begin >= 128 << 20:
                        os.posix_fadvise(
                            tf.fileobj.fileno(),
                            begin,
                            info.offset_data + total - begin,
                            os.POSIX_FADV_DONTNEED,
                        )
                        begin = info.offset_data + total
                require(sha.hexdigest() == proof, "different archive " + name)
            require(total == info.size and not f.read(1), "extra file bytes")
            seen[name] = total
            print("verified", name, total, flush=True)
    require(set(seen) == set(checks), "missing members")
    return seen


def write(path, x):
    with path.open("x") as f:
        json.dump(x, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def stage(scope):
    doc = json.loads(verified(BUNDLE / "manifest.json", kernel.PIN))
    proof = expected(BUNDLE, doc)
    run = json.loads((ROOT / "gpu.json").read_bytes())
    require(
        run["identical"] and run["pin"] == kernel.PIN and run["environment"]["positions"] == 10000,
        "unverified visible integration",
    )
    template = json.loads(Path("kaggle/kernel/kernel-metadata.json").read_bytes())
    owner = template["id"].split("/")[0]
    target = ROOT / "delivery"
    require(not target.exists() and not target.is_symlink(), "existing release")
    with TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp) / "release"
        dest.mkdir()
        mounts = []
        reports = {}
        for tag, paths in (("catalogue", set(proof) - READER), ("reader", READER)):
            folder = dest / tag
            folder.mkdir()
            slug = LABEL + tag
            ref = owner + "/" + slug
            mounts.append(ref)
            path = folder / (tag + ".tar")
            shared = archive(BUNDLE, path, paths)
            names = verify_archive(path, {k: proof[k] for k in paths})
            reports[tag] = dict(archive=path.stat().st_size, cloned=shared, members=names)
            write(folder / "dataset-metadata.json", dict(id=ref, title=slug, licenses=[{"name": "other"}]))
        entry = dest / "kernel"
        entry.mkdir()
        source = Path(kernel.__file__)
        (entry / source.name).write_bytes(source.read_bytes())
        slug = LABEL + "environment"
        settings = dict(
            id=owner + "/" + slug,
            title=slug,
            code_file=source.name,
            language="python",
            kernel_type="script",
            is_private=True,
            enable_gpu=True,
            enable_tpu=False,
            enable_internet=False,
            competition_sources=template["competition_sources"],
            dataset_sources=mounts,
            kernel_sources=[],
            model_sources=[],
            docker_image=template["docker_image"],
            machine_shape="NvidiaTeslaT4",
        )
        write(entry / "kernel-metadata.json", settings)
        write(
            dest / "local-proof.json",
            dict(
                manifest=kernel.PIN,
                reports=reports,
                scope=scope.report(),
                usage=usage.process(),
                entry=hashlib.sha256(source.read_bytes()).hexdigest(),
                uploaded=False,
            ),
        )
        dest.rename(target)
    print(target, [(k, r["archive"], r["cloned"]) for k, r in reports.items()])


if __name__ == "__main__":
    with usage.Scope() as scope:
        stage(scope)
    print(usage.process(), scope.report())
