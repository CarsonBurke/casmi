"""Verify a pulled Kaggle rehearsal against a pinned local Discovery build."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_source(path):
    # Kaggle serializes the PyTorch enum in title case when pulling a script.
    parts = path.split("/")
    require(len(parts) == 5 and all(parts), "unversioned model mount")
    if parts[2] == "PyTorch":
        parts[2] = "pytorch"
    return tuple(parts)


def check_metadata(local, hosted):
    require(local["is_private"] is True and local["enable_internet"] is False, "unsafe local settings")
    require(local["enable_gpu"] is True and "@sha256:" in local["docker_image"], "unbound accelerator")
    for key, expected in local.items():
        if key == "code_file":
            continue  # Pull renames the script to the kernel slug.
        actual = hosted[key]
        if key == "model_sources":
            require(isinstance(actual, list) and isinstance(expected, list), "invalid model mounts")
            expected, actual = [sorted(map(model_source, rows)) for rows in (expected, actual)]
        elif isinstance(expected, list):
            expected, actual = sorted(expected), sorted(actual)
        require(actual == expected and type(actual) is type(expected), f"changed hosted {key}")


def read_predictions(path, owners):
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        require(next(rows) == ["molecule_id", "smiles"], "invalid header")
        total = 0
        for (owner, predictions), expected in zip(rows, owners, strict=True):
            require(owner == expected, "changed query order")
            keys = predictions.split(";")
            require(
                len(keys) == len(set(keys)) == 25 and all(k.strip() for k in keys), "invalid literal list"
            )
            total += len(keys)
    return total


def check(release, hosted, pin, csv_pin, sample):
    manifest = release / "release.json"
    require(digest(manifest) == pin, "different local release")
    seals = json.loads(manifest.read_bytes())
    meta = release / "delivery/kernel/kernel-metadata.json"
    require(digest(meta) == seals["kernel"], "changed local metadata")
    actual = json.loads((hosted / "kernel-metadata.json").read_bytes())
    check_metadata(json.loads(meta.read_bytes()), actual)
    name = actual["id"].split("/")[-1]
    require(actual["code_file"] == name + ".py", "unexpected script name")
    require(digest(hosted / actual["code_file"]) == seals["script"], "different hosted source")
    log = hosted / (name + ".log")
    summaries = []
    for entry in json.loads(log.read_bytes()):
        if entry["stream_name"] != "stdout":
            continue
        for line in entry["data"].splitlines():
            if line.startswith("{"):
                record = json.loads(line)
                if "fallback" in record:
                    summaries.append(record)
    require(len(summaries) == 1, "missing or ambiguous runtime summary")
    report = summaries[0]
    with sample.open(newline="") as stream:
        owners = [r["molecule_id"] for r in csv.DictReader(stream)]
    require(len(set(owners)) == len(owners) == report["owners"] == 400, "unexpected rehearsal population")
    require(report["fallback"]["positions"] == report["fallback"]["owners"] == 0, "fallback was used")
    output = hosted / "submission.csv"
    count = read_predictions(output, owners)
    require(digest(output) == csv_pin, "different predictions from the independent rehearsal")
    return dict(
        kernel=actual["id"],
        release=pin,
        source=seals["script"],
        image=actual["docker_image"],
        log=digest(log),
        csv=csv_pin,
        positions=count,
        runtime=report,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("hosted", type=Path)
    parser.add_argument("pin")
    parser.add_argument("csv_pin")
    args = parser.parse_args()
    print(
        json.dumps(check(**vars(args), sample=Path("data/raw/competition/sample_submission.csv")), indent=2)
    )
