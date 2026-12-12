"""Stage only a local private kernel and dataset metadata. No network operations."""

import hashlib
import json
from pathlib import Path

from scripts.discovery import observed_bundle_kaggle as kernel

ROOT = Path("data/tmp/discovery_observed_bundle_20261212")
DATASET = "casmi-discovery-ecross"
ENTRY = "casmi-discovery-ecross-run"


def stage():
    template = json.loads(Path("kaggle/kernel/kernel-metadata.json").read_bytes())
    owner = template["id"].split("/")[0]
    source = Path(kernel.__file__)
    dataset = ROOT / "bundle"
    manifest = (dataset / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != kernel.PIN:
        raise ValueError("unexpected package")
    if (
        hashlib.sha256((dataset / "run.py").read_bytes()).hexdigest()
        != json.loads(manifest)["pins"]["launcher"]
    ):
        raise ValueError("unexpected loader")
    target = ROOT / "kernel"
    metadata = dict(id=owner + "/" + DATASET, title=DATASET, licenses=[dict(name="other")])
    job = dict(
        id=owner + "/" + ENTRY,
        title=ENTRY,
        code_file=source.name,
        language="python",
        kernel_type="script",
        is_private=True,
        enable_gpu=True,
        enable_tpu=False,
        enable_internet=False,
        competition_sources=template["competition_sources"],
        dataset_sources=[metadata["id"]],
        kernel_sources=[],
        model_sources=[],
        docker_image=template["docker_image"],
        machine_shape="NvidiaTeslaT4",
    )
    target.mkdir()
    (target / source.name).write_bytes(source.read_bytes())
    (target / "kernel-metadata.json").write_text(json.dumps(job, indent=2) + "\n")
    # The manifest directory is frozen. Keep the publication metadata next to it.
    with (ROOT / "dataset-metadata.json").open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    stage()
