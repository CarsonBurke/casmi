"""Audit the private, guarded v1 rehearsal. Never grades a competition query."""

import argparse
import csv
import inspect
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.kaggle.discovery_parity import check_metadata, digest, read_predictions, require

ROOT = Path("data/tmp/discovery_triad_host_20261212")
LOCAL = ROOT.parent / "discovery_v13_portable_ion_20261212/guarded"
PIN = "a8b6f1600f3318cff4acde01aec33b86eae8b7937cae6db45b0599258b21a44f"
SAMPLE = Path("data/raw/competition/sample_submission.csv")
SAMPLE_PIN = "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"
TORCH = Path("data/kaggle/casmi-torch-site/casmi-torch.json")
TORCH_PIN = "45e470c2fae4d95012451688b4469b8b02bd91bea7982b258422923184b1eb0a"
KERNEL = "marvintmb/casmi-v13-triad"
VERSION = KERNEL + "/1"
LOG = "casmi-v13-triad.log"
RECEIPT = "v8_stage_receipt.json"
PLUGINS = ["merged_" + x for x in ("fwd45_tta", "fwd5", "fwd6", "e2e_tta", "e2e_v2", "tc_tta", "tc_v3")]
ENGINES = {
    "forward_v4_5_tta",
    "forward_v5",
    "forward_v6",
    "e2e_tta",
    "e2e_v2",
    "treecross_tta",
    "treecross_v3",
}
SKIPS = ("short_or_tied", "measurement", "path_limit", "geometry", "unsupported_graph", "nonfinite")


def source():
    require(digest(LOCAL / "release.json") == PIN, "changed release")
    spec = json.loads((LOCAL / "release.json").read_bytes())
    for filename, sha in spec["files"].items():
        require(digest(LOCAL / "kernel" / filename) == sha, "changed guarded source")
    remote = ROOT / "remote"
    meta = json.loads((remote / "kernel-metadata.json").read_bytes())
    check_metadata(json.loads((LOCAL / "kernel/kernel-metadata.json").read_bytes()), meta)
    require(meta["code_file"] == "casmi-v13-triad.py" and meta["id"] == KERNEL, "different script")
    require(meta["id_no"] == 151621801, "wrong kernel")
    require(digest(remote / meta["code_file"]) == spec["files"]["v13_discovery.py"], "hosted source")
    require(digest(ROOT / "instance/triad.pt") == spec["weights"], "different uploaded checkpoint")
    require(digest(SAMPLE) == SAMPLE_PIN and digest(TORCH) == TORCH_PIN, "different sample or dependencies")
    return spec


def count(value):
    return type(value) is int and value >= 0


def seconds(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def check_receipt(stage, output):
    require(stage["format"] == "casmi-v8-stage-v1" and seconds(stage["wall_s"]), "wrong stage")
    require(stage["devices"] == "0,1", "wrong device pair")
    r = stage["receipt"]
    require(
        r["format"] == "casmi-v8-release-serve-v1" and r["bundle_version"] == "v13-v8contract-cleanlib-v1",
        "wrong serving contract",
    )
    require(r["arm"] == "arm2" and r["attached_plugins"] == PLUGINS, "different merger")
    require(
        stage["slot_fill_queries"] == stage["pack"]["queries_total"] == r["queries"] == 400, "missing queries"
    )
    require(r["nan_scores"] == 0 and r["slot_rows"] >= 10000, "incomplete score table")
    live = r["live"]
    require(live["sharded_devices"] == ["0", "1"] and len(live["shards"]) == 2, "missing shard")
    for shard in live["shards"]:
        require(shard["precision"] == "fp16" and shard["queries"] > 0, "wrong shard")
        require(set(shard["engines"]) == ENGINES, "incomplete engines")
        for info in shard["engines"].values():
            require(info["rows_scored"] > 0 and info.get("nan_count", 0) == 0, "engine scoring failure")
    require(sum(s["queries"] for s in live["shards"]) <= 400, "wrong shard count")
    stamp = {"sha256": digest(output), "bytes": output.stat().st_size}
    require(r["outputs"]["submission"] == stamp, "merger CSV digest")
    expected = dict(
        stamp, rows=400, const_cco_rows=0, min_answers=25, max_answers=25, duplicate_metric_keys=0
    )
    require(stage["submission"] == expected, "published CSV receipt")
    return expected


def contrast(audit, info):
    require(audit["dtype"] == "torch.float16" and audit["owners"] == 400, "wrong ion population")
    require(all(count(v) for k, v in audit.items() if k not in ("dtype", "seconds")), "invalid audit count")
    require(audit["abstained"] == sum(audit.get(k, 0) for k in SKIPS), "missing abstention reason")
    require(audit["applied"] + audit["abstained"] == 400 and audit["applied"] > 0, "wrong coverage")
    require(0 < audit["largest_atoms"] <= 128 and 0 < audit["largest_paths"] <= 8_000_000, "guard overflow")
    require(
        math.ceil(audit["applied"] / 32) <= audit["blocks"] <= 400 and seconds(audit["seconds"]),
        "bad block census",
    )
    require(info["selected"] == "weak" and set(info["comparisons"]) == {"original"}, "wrong selection")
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
    return {
        "no_abstentions": audit["abstained"] == 0,
        "observed_movement": base["positions"] > 0,
        "eligibility_forecast": audit["applied"] >= 380,
        "firsts_forecast": base["first"] < 20,
    }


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
        **contrast(audit, info),
    )


def metric_lists(keys, owners):
    require(len(keys) == owners * 25, "incomplete key table")
    for start in range(0, len(keys), 25):
        row = keys[start : start + 25]
        require(
            all(re.fullmatch(rb"[A-Z]{14}", key) for key in row) and len(set(row)) == 25,
            "invalid or duplicate metric key",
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


def kernel_identity():
    """Run inside the interpreter of the authenticated Kaggle CLI."""
    import json
    import sys

    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    from kaggle import api

    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = sys.argv[1].split("/")
    with api.build_kaggle_client() as kaggle:
        meta = kaggle.kernels.kernels_api_client.get_kernel(request).metadata
    print(
        json.dumps(
            [
                meta.ref,
                meta.id,
                meta.current_version_number,
                meta.is_private,
                api.kernels_status(sys.argv[1]).status.name,
            ]
        )
    )


def status():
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
    require(identity == [KERNEL, 151621801, 1, True], "latest session no longer private v1")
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
                r"^(submission\.csv|v8_stage_receipt\.json|casmi-v13-triad\.log)$",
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
    group.add_argument("--status", action="store_true")
    group.add_argument("--source-only", action="store_true")
    group.add_argument("--fetch", action="store_true", help="Download v1 outputs before checking them.")
    args = parser.parse_args()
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
