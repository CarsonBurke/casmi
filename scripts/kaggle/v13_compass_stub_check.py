"""Check local evidence or a downloaded Compass stub. No API access or scoring."""

import argparse
import json
from pathlib import Path

from scripts.kaggle.discovery_parity import check_metadata, digest, require
from scripts.kaggle.v13_compass_stub import ROOT, SLUG, material
from scripts.kaggle.v13_compass_stub_runtime import report

INTEGRATION = "b573ecb146f8e1ff475abb6a41c23d36569aaaead4e35a48da109fa7d709177f"


def telemetry(entries, receipt, spec):
    stdout = "".join(t["data"] for t in entries if t["stream_name"] == "stdout")
    text = "".join(t["data"] for t in entries)
    for marker in ("Traceback (most recent call last)", "v8-stage] COMPLETE", "v13-v8contract published"):
        require(marker not in text, "unexpected runtime activity " + marker)
    for key, value in [
        ("v13 evidence ", spec["stage"] + " " + spec["provider"]),
        ("Compass preflight complete ", str(receipt["total_seconds"])),
    ]:
        require(
            stdout.count(key) == 1 and stdout.split(key)[1].splitlines()[0].strip() == value, "wrong " + key
        )
    require(report(stdout) == receipt["fixture"], "log and fixture disagree")


def inspect_receipt(record, reference, hosted):
    mutable = {"cuda", "elapsed_s", "fixture", "free_disk_gb", "slot_fill_weights", "total_seconds"}
    for key in reference.keys() - mutable:
        require(record[key] == reference[key] and type(record[key]) is type(reference[key]), "changed " + key)
    require(0 <= record["elapsed_s"] < 60 and 0 < record["total_seconds"] < 300, "preflight deadline")
    cuda = record["cuda"]
    devices = [d["name"] for d in cuda["devices"]]
    fixture = record["fixture"]
    runtime = fixture["runtime"]
    require(cuda["available"] is True and len(devices) == cuda["device_count"], "device probe")
    if hosted:
        require(
            len(devices) == 2 and all("T4" in d for d in [*devices, runtime["device"]]), "expected two T4s"
        )
        require(fixture["ion"]["dtype"] == "torch.float16", "expected T4 FP16")
    for name in ("torch", "triton", "rdkit", "polars"):
        require(runtime[name] == reference["fixture"]["runtime"][name], "changed " + name)
    ion = fixture["ion"]
    require(
        ion["blocks"] == 1 and ion["largest_paths"] == reference["fixture"]["ion"]["largest_paths"],
        "geometry",
    )
    require(
        not any(
            ion.get(k, 0) for k in ("measurement", "path_limit", "geometry", "unsupported_graph", "nonfinite")
        ),
        "guard failure",
    )
    policy = fixture["policy"]
    issue = fixture["contrast"]["issue"]
    require(
        issue["active"] is True and issue["added"] == 0 and 0 < policy["positions"] <= 30, "changed support"
    )
    require(0 <= policy["first"] <= policy["lists"] <= 2 and policy["prefixes"] == 2, "invalid prefixes")


def check(remote=None, output=None):
    stamp = ROOT / "integration.json"
    require(digest(stamp) == INTEGRATION, "changed integration")
    reference = json.loads(stamp.read_bytes())
    release = ROOT / "release.json"
    require(digest(release) == reference["release"], "changed release")
    files = json.loads(release.read_bytes())["files"]
    for filename, pin in files.items():
        require(digest(ROOT / "kernel" / filename) == pin, "changed local " + filename)
    hosted = remote is not None
    require(hosted == (output is not None), "provide both remote and output")
    if hosted:
        meta = json.loads((remote / "kernel-metadata.json").read_bytes())
        check_metadata(json.loads((ROOT / "kernel/kernel-metadata.json").read_bytes()), meta)
        require(
            meta["code_file"] == SLUG + ".py"
            and digest(remote / meta["code_file"]) == files["v13_discovery.py"],
            "hosted script",
        )
    else:
        output = ROOT / "verify/output"
    path = output / "commit_stub_receipt.json"
    require(digest(output / "submission.csv") == reference["stub"], "wrong visible placeholder")
    receipt = json.loads(path.read_bytes())
    inspect_receipt(receipt, reference["record"], hosted)
    if hosted:
        telemetry(json.loads((output / (SLUG + ".log")).read_bytes()), receipt, material()[0])
    else:
        require(digest(path) == reference["receipt"], "local receipt drift")
    return dict(
        hosted=hosted,
        receipt=digest(path),
        source=files["v13_discovery.py"],
        seconds=receipt["total_seconds"],
        fixture=receipt["fixture"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--remote", type=Path)
    group.add_argument("--local", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.remote, args.output), sort_keys=True))
