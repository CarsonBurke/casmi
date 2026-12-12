"""Audit the private Compass v1 rehearsal. Never grades a competition query."""

import argparse
import csv
import inspect
import json
import math
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.kaggle.discovery_parity import check_metadata, digest, read_predictions, require
from scripts.kaggle.v13_triad_check import (
    RECEIPT,
    SAMPLE,
    SAMPLE_PIN,
    SKIPS,
    TORCH,
    TORCH_PIN,
    check_receipt,
    count,
    kernel_identity,
    metric_lists,
    seconds,
)

ROOT = Path("data/tmp/discovery_v13_compass_20261212")
PIN = "85bc3f071273510f8675daa9c01b73cd08b3e68692f212903dbbeef6cdc88d71"
KERNEL = "marvintmb/casmi-v13-compass"
VERSION = KERNEL + "/1"
LOG = "casmi-v13-compass.log"


def local():
    require(digest(ROOT / "release.json") == PIN, "changed release")
    spec = json.loads((ROOT / "release.json").read_bytes())
    for filename, sha in spec["files"].items():
        require(digest(ROOT / "kernel" / filename) == sha, "changed Compass source")
    require(digest(ROOT / "model/triad.pt") == spec["weights"], "changed checkpoint")
    require(digest(SAMPLE) == SAMPLE_PIN and digest(TORCH) == TORCH_PIN, "different sample or dependencies")
    return spec


def source():
    spec = local()
    remote = ROOT / "remote"
    meta = json.loads((remote / "kernel-metadata.json").read_bytes())
    check_metadata(json.loads((ROOT / "kernel/kernel-metadata.json").read_bytes()), meta)
    require(meta["code_file"] == "casmi-v13-compass.py" and meta["id"] == KERNEL, "different script")
    require(type(meta["id_no"]) is int and meta["id_no"] > 0, "invalid kernel ID")
    require(digest(remote / meta["code_file"]) == spec["files"]["v13_discovery.py"], "hosted source")
    return dict(spec, id_no=meta["id_no"])


def contrast(audit, info, policy):
    require(audit["dtype"] == "torch.float16" and audit["owners"] == 400, "wrong ion population")
    require(all(count(v) for k, v in audit.items() if k not in ("dtype", "seconds")), "invalid audit count")
    require(audit["abstained"] == sum(audit.get(k, 0) for k in SKIPS), "missing abstention reason")
    require(audit["applied"] + audit["abstained"] == 400 and audit["applied"] > 0, "wrong coverage")
    require(0 < audit["largest_atoms"] <= 128 and 0 < audit["largest_paths"] <= 8_000_000, "guard overflow")
    require(
        math.ceil(audit["applied"] / 32) <= audit["blocks"] <= 400 and seconds(audit["seconds"]),
        "bad block census",
    )
    require(info["selected"] == "compass" and set(info["comparisons"]) == {"original"}, "wrong selection")
    issue = info["issue"]
    require(issue["active"] is True and issue["added"] == 0 and count(issue["changed"]), "invalid changes")
    require(set(info["seconds"]) == {"ion"} and seconds(info["seconds"]["ion"]), "wrong provider")
    base = info["comparisons"]["original"]
    require(
        base["active"] is False and base["added"] == base["changed"] == base["new"] == 0, "changed support"
    )
    require(base["owners"] == 400 and base["output"] == 10000, "wrong contrast size")
    require(all(count(base[k]) for k in ("first", "lists", "positions")), "invalid movement count")
    require(base["first"] <= base["lists"] <= audit["applied"], "wrong list count")
    require(
        2 * base["lists"] <= base["positions"] <= 15 * base["lists"]
        and base["positions"] <= issue["changed"],
        "impossible rank movement",
    )
    require(all(count(v) for v in policy.values()), "noninteger Compass telemetry")
    applied = policy["applied"]
    require(
        policy["prefixes"] == 400 - audit["short_or_tied"]
        and applied + policy["missing_flags"] == audit["applied"]
        and applied > 0,
        "unaccounted Compass owner",
    )
    require(
        policy["lists"] <= applied and all(policy[k] == base[k] for k in ("positions", "first", "lists")),
        "changed ranks disagree with issue",
    )
    require(
        policy["mixed"] <= applied and policy["mixed"] <= policy["listed"] <= 15 * applied - policy["mixed"],
        "impossible source composition",
    )
    require(
        policy["vs_weak_first"] <= policy["mixed"]
        and 2 * policy["vs_weak_first"] <= policy["vs_weak_positions"] <= 15 * policy["mixed"],
        "invalid weak contrast",
    )
    return dict(
        no_abstentions=applied == 400,
        observed_movement=base["positions"] > 0,
        listing_movement=policy["vs_weak_positions"] > 0,
        coverage=applied / 400,
        first_rate=base["first"] / 400,
    )


def telemetry(entries, spec, stage, packages):
    stdout = "".join(t["data"] for t in entries if t["stream_name"] == "stdout")
    text = "".join(t["data"] for t in entries)
    for failure in (
        "Traceback (most recent call last)",
        "commit_stub: ACTIVATED",
        "catalogue mirror FAILED",
        "isomers catalogue FAILED",
        "isomers catalogue IGNORED",
    ):
        require(failure not in text, "failure in runtime log: " + failure)

    def one(marker):
        require(stdout.count(marker) == 1, "missing or ambiguous " + marker)
        return stdout.split(marker, 1)[1].splitlines()[0].strip()

    def record(marker):
        return json.loads(one(marker))

    require(one("v13 evidence ") == spec["stage"] + " " + spec["provider"], "different live hook")
    runtime = json.loads(one("torch runtime: ").split(" ", 1)[1])
    require(runtime["packages"] == packages and runtime["torch"] == packages["torch"], "different runtime")
    require(
        len(runtime["devices"]) == 2
        and all("T4" in d["name"] and d["capability"] == [7, 5] for d in runtime["devices"]),
        "non-T4 host",
    )
    require(
        record("v8-stage] COMPLETE (" + str(stage["wall_s"]) + "s): ") == stage["submission"],
        "inconsistent stage log",
    )
    require(
        record("v13-v8contract published (FAIL-CLOSED verified): wall=" + str(stage["wall_s"]) + "s sub=")
        == stage["submission"],
        "publication differs",
    )
    audit = record("Ion result ")
    info = record("v13 contrasts ")
    policy = record("Compass result ")
    # Isomer fingerprints may instead be computed on demand under disk pressure.
    # Record that fallback independently of receipt validity and provider abstention.
    catalogue = "unconfirmed"
    for marker, state in (
        ("isomers catalogue LOADED:", "loaded"),
        ("isomers catalogue: NOT COPIED", "compute_on_demand"),
        ("isomers catalogue: not attached", "unmounted"),
    ):
        if marker in text:
            require(catalogue == "unconfirmed", "ambiguous isomers mount")
            catalogue = state
    listed = sum(s["queries"] for s in stage["receipt"]["live"]["shards"])
    return dict(
        runtime=runtime,
        ion=audit,
        contrast=info,
        isomers=catalogue,
        listed_queries=listed,
        policy=policy,
        **contrast(audit, info, policy),
    )


def check(output, spec):
    from casmi.chem import MetricKeys
    from casmi.compile_cache import grant

    csv_path = output / "submission.csv"
    stage = json.loads((output / RECEIPT).read_bytes())
    stamp = check_receipt(stage, csv_path)
    entries = json.loads((output / LOG).read_bytes())
    audit = telemetry(entries, spec, stage, json.loads(TORCH.read_bytes())["packages"])
    with SAMPLE.open(newline="") as f:
        owners = [r["molecule_id"] for r in csv.DictReader(f)]
    require(
        len(owners) == len(set(owners)) == 400 and read_predictions(csv_path, owners) == 10000,
        "owner mismatch",
    )
    with csv_path.open(newline="") as f:
        literals = [s for r in csv.DictReader(f) for s in r["smiles"].split(";")]
    require(all(s == s.strip() for s in literals), "unexpected whitespace")
    cache = {}
    keys = MetricKeys().keys(literals, workers=min(4, grant()), counts=cache)
    metric_lists(keys, len(owners))
    return dict(
        audit,
        kernel=VERSION,
        release=PIN,
        id_no=spec["id_no"],
        source=spec["files"]["v13_discovery.py"],
        image=spec["image"],
        model=spec["weights"],
        receipt=digest(output / RECEIPT),
        log=digest(output / LOG),
        stage_seconds=stage["wall_s"],
        submission=stamp,
        checked_keys=len(keys),
        cache=cache,
    )


def status():
    expected = source()["id_no"]
    # CLI 2.2.4 parses /1 but discards the version on status and output requests.
    launcher = Path(shutil.which("kaggle"))
    python = launcher.read_text().splitlines()[0].removeprefix("#!").split()[0]
    result = subprocess.run(
        [python, "-I", "-c", inspect.getsource(kernel_identity) + "\nkernel_identity()", KERNEL],
        text=True,
        capture_output=True,
        check=True,
    )
    *identity, state = json.loads(result.stdout.splitlines()[-1])
    require(identity == [KERNEL, expected, 1, True], "latest session no longer private v1")
    return state


def fetch(output):
    if output.exists():
        raise FileExistsError(output)
    require(status() == "COMPLETE", "rehearsal is not complete")
    with TemporaryDirectory(dir=ROOT) as tmp:
        subprocess.run(
            [
                "kaggle",
                "kernels",
                "output",
                KERNEL,
                "-p",
                tmp,
                "--file-pattern",
                r"^(submission\.csv|v8_stage_receipt\.json|casmi-v13-compass\.log)$",
            ],
            check=True,
        )
        require(status() == "COMPLETE", "version changed during download")
        for filename in (LOG, RECEIPT, "submission.csv"):
            require((Path(tmp) / filename).is_file(), "incomplete output: " + filename)
        Path(tmp).rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--local", action="store_true", help="Verify the offline package without a hosted pull."
    )
    group.add_argument("--status", action="store_true")
    group.add_argument("--source-only", action="store_true")
    group.add_argument("--fetch", action="store_true", help="Download v1 outputs before checking them.")
    args = parser.parse_args()
    if args.local:
        print(json.dumps(local(), indent=2))
        return
    spec = source()
    if args.status:
        print(VERSION, status())
        return
    if args.source_only:
        print(json.dumps(spec, indent=2))
        return
    output = ROOT / "output"
    if args.fetch:
        fetch(output)
    from casmi import usage

    with usage.Scope() as scope:
        result = check(output, spec)
    result.update(code=digest(Path(__file__)), scope=scope.report(), process=usage.process())
    text = json.dumps(result, sort_keys=True, indent=2, allow_nan=False)
    print(text)
    with (ROOT / "audit.json").open("x") as f:
        f.write(text + "\n")
    print("audit", digest(ROOT / "audit.json"))


if __name__ == "__main__":
    main()
