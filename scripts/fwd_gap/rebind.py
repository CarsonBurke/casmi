"""Requalify the allocation experiment's sealed inputs after a mount device-ID change."""

import argparse
import json
import os
from pathlib import Path

from casmi import receipt, usage
from scripts.forward_v3.score import checked_endpoint
from scripts.frag_physics.roster import Inputs, read
from scripts.fwd_gap.fit import AUDIT, COMPARISON, FEATURES, PARENT, prepare
from scripts.fwd_gap.fit_eval import registered_inputs

DATA = Path("data")
SHARED = DATA / "tmp/codex_shared_yield_20261126"


def open_proof(output):
    if os.environ.get(receipt.IDENTITY_REBIND):
        raise ValueError("build the relocation proof with raw filesystem identities")
    inputs = Inputs()
    _, parent = checked_endpoint(PARENT, AUDIT)
    guard = read(inputs.bind(AUDIT, parent["guard"]))
    drawing = read(inputs.bind(COMPARISON / "admission.json"))
    if drawing["audit"] != parent["guard"] or any(drawing["overlap"].values()):
        raise ValueError("drawing stage varies the original boot-independent fit guard")
    files, confirmed = {}, {}

    def add(path, expected, digest=None):
        path = path.resolve()
        current = receipt.raw_file_identity(path)
        if expected[1:] != current[1:]:
            raise ValueError(f"more than a device number changed: {path}")
        entry = {"original": expected, "current": current}
        if files.setdefault(str(path), entry) != entry:
            raise ValueError(f"archived manifests disagree on the same physical input: {path}")
        if digest is not None:
            confirmed[str(path)] = digest

    def marks(root, stamps, digests=None):
        for name, stamp in stamps.items():
            add(root / name, stamp, None if digests is None else digests.get(name))

    def epoch(root, expected):
        manifest = read(inputs.bind(root / "manifest.json", expected))
        for name, binding in manifest["outputs"].items():
            add(root / name, binding["identity"], binding["digest"])

    epoch(Path(guard["epoch"]["path"]), guard["epoch"]["manifest"])
    for name, digest in drawing["arms"].items():
        epoch(COMPARISON / name, digest)
    for name, stamp in drawing["source_identities"].items():
        add(Path(name), stamp)

    _, stages, sidecars, markers = registered_inputs(DATA, inputs)
    for folder in stages:
        panel = folder.name
        stage = read(inputs.bind(folder / "manifest.json", markers[panel]["binding"]["stage"]))
        marks(folder, stage["outputs"])
        marks(Path(stage["spectra"]), stage["spectra_stamps"])

    replay = read(inputs.bind(SHARED / "replay/replay.json"))
    shared = read(inputs.bind(SHARED / "stage/receipt.json"))
    if (shared["checkpoint"] != parent["checkpoint"] or replay["checkpoint"] != parent["checkpoint"]
            or shared["plans"]["w1"]["stage"] != replay["panels"]["w1"]["stage"]):
        raise ValueError("compact replay belongs to a different parent")
    folder = SHARED / "stage/w1"
    stage = read(inputs.bind(folder / "manifest.json", shared["plans"]["w1"]["stage"]))
    marks(folder, stage["outputs"])
    marks(Path(stage["spectra"]), stage["spectra_stamps"])

    sides = {FEATURES: read(PARENT / "config.json")["fit_peak_features"]}
    sides.update({path: markers[panel]["binding"]["peaks"] for panel, path in sidecars.items()})
    for folder, digest in sides.items():
        side = read(inputs.bind(folder / "manifest.json", digest))
        marks(Path(side["packed_path"]), side["packed"])
        marks(Path(side["raw_path"]), side["raw"])
        marks(folder, side["output_stamps"], side["outputs"])

    transition = {(x["original"][0], x["current"][0]) for x in files.values() if x["original"] != x["current"]}
    if len(transition) != 1 or not confirmed:
        raise ValueError(f"expected one corroborated filesystem device transition, got {transition}")
    for name, digest in confirmed.items():
        inputs.bind(Path(name), digest)
    if any(receipt.raw_file_identity(Path(name)) != stamp["current"] for name, stamp in files.items()):
        raise ValueError("a physical artifact changed during rebind verification")
    proof = {"format": "casmi-file-identity-rebind-v1", "boot_id": receipt.BOOT_ID.read_text().strip(),
             "files": files, "confirmed": confirmed, "manifests": inputs.digests,
             "device_transition": [list(t) for t in sorted(transition)]}
    if output.exists():
        raise FileExistsError(output)
    receipt.write(output, proof)
    os.environ[receipt.IDENTITY_REBIND] = str(output.resolve())
    # Reuse the exact job entry point to validate the rebound preparation.
    config = prepare(COMPARISON, AUDIT, "original", "owner")[0]
    return {"files": len(files), "confirmed": len(confirmed),
            "confirmed_bytes": sum(d["bytes"] for d in confirmed.values()),
            "device_transition": proof["device_transition"], "schedule": config["shared"]["schedule"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = open_proof(args.out)
    print(json.dumps(result | {"usage": scope.report()}), flush=True)


if __name__ == "__main__":
    main()
