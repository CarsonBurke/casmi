"""Stage a small private path-reader revision against the already verified catalogue."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import usage
from scripts.discovery import observed_path_check as check
from scripts.discovery import observed_physical_delivery as bulk
from scripts.discovery.observed_bundle import require, verified


def stage(scope):
    root = check.ROOT
    bundle = root / "bundle"
    proof = json.loads(verified(check.KERNEL.parent.parent / "local-proof.json", check.PROOF))
    previous = json.loads(verified(bulk.BUNDLE / "manifest.json", proof["manifest"]))
    doc = json.loads(verified(bundle / "manifest.json", check.PIN))
    pins = doc["pins"]
    shared = proof["reports"]["catalogue"]["members"]
    change = check.READER
    require(
        set(shared).isdisjoint(change)
        and set(shared) | change == set(doc["sizes"]) | {"manifest.json"}
        and all(doc["sizes"][name] == previous["sizes"][name] == size for name, size in shared.items())
        and all(
            pins[k] == v
            for k, v in previous["pins"].items()
            if k not in {"environment", "source", "launcher"}
        ),
        "different immutable catalogue",
    )
    gpu = json.loads((root / "gpu.json").read_bytes())
    require(
        gpu["pin"] == check.PIN
        and gpu["authority"] == check.AUTHORITY
        and gpu["identical"]
        and gpu["independent"]["positions"] == 10000
        and gpu["summary"]["arm"] == "independent"
        and gpu["summary"]["policy"] == "products",
        "unverified readout",
    )
    payloads = {
        "manifest.json": check.PIN,
        "run.py": pins["launcher"],
        "serve.zip": pins["source"],
        "products.npy": pins["products"],
        "independent.pt": pins["independent"],
    }
    source = check.render()
    metadata = json.loads((check.KERNEL.parent / "kernel-metadata.json").read_bytes())
    slug = bulk.LABEL + "path"
    metadata.update(
        id=metadata["id"].split("/")[0] + "/" + slug, title=slug, code_file="observed_path_kaggle.py"
    )
    require(
        metadata["enable_gpu"] and metadata["is_private"] and not metadata["enable_internet"],
        "unexpected kernel settings",
    )
    dest = root / "delivery"
    require(not dest.exists() and not dest.is_symlink(), "already deployed")
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "delivery"
        stage.mkdir()
        patch = stage / "reader"
        patch.mkdir()
        archive = patch / "reader.tar"
        cloned = bulk.archive(bundle, archive, change)
        names = bulk.verify_archive(archive, payloads)
        reader = json.loads((check.KERNEL.parent.parent / "reader/dataset-metadata.json").read_bytes())
        require(reader["id"] == metadata["dataset_sources"][1], "wrong mounted reader")
        bulk.write(patch / "dataset-metadata.json", reader)
        kernel = stage / "kernel"
        kernel.mkdir()
        compile(source, metadata["code_file"], "exec")
        (kernel / metadata["code_file"]).write_bytes(source)
        bulk.write(kernel / "kernel-metadata.json", metadata)
        record = dict(
            manifest=check.PIN,
            catalogue=check.PROOF,
            authority=check.AUTHORITY,
            entry=hashlib.sha256(source).hexdigest(),
            reader=dict(
                archive=archive.stat().st_size,
                sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                cloned=cloned,
                members=names,
            ),
            parity=gpu["csv_sha256"],
            usage=usage.process(),
            scope=scope.report(),
            uploaded=False,
        )
        report = stage / "local-proof.json"
        bulk.write(report, record)
        print(hashlib.sha256(report.read_bytes()).hexdigest(), record["reader"], record["entry"])
        stage.rename(dest)


if __name__ == "__main__":
    with usage.Scope() as scope:
        stage(scope)
    print(usage.process(), scope.report())
