"""Run the offline competition release, then compare to the independent visible-only issuer."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

MOUNT = runpy.run_path("scripts/discovery/observed/observed_upgrade_mount.py")
ROOT = MOUNT["ROOT"]
RAW = MOUNT["RAW"]
AUTHORITY = "30eb87d9b6d6ab163ffa38e3fffbd6a92ac1607a4e0d5e88d646e7d359b52b10"


def execute(work, name, sha):
    start = perf_counter()
    root, pins, proof = MOUNT["mount"](work, name, sha)
    import torch

    from scripts.discovery import observed_upgrade_runtime as program
    from scripts.discovery.observed_bundle import require

    contract = program.reader.Contract(**pins["contract"])
    require(
        contract.density in ("none", "fixed")
        and os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        and Path(program.__file__).is_relative_to(work),
        "wrong comparison path",
    )
    torch.cuda.init()
    captured = {}
    timed = {"cold": perf_counter() - start}

    def watch(module, obj):
        function = getattr(module, obj)

        def wrapper(*args, **kwargs):
            begin = perf_counter()
            result = function(*args, **kwargs)
            timed[obj] = perf_counter() - begin
            if obj == "measurements":
                captured["ids"] = result[1].ids
            elif obj == "native":
                captured["native_sha256"] = hashlib.sha256(result[0]).hexdigest()
            elif obj == "search":
                captured["menu"] = result[0]
            elif obj == "read":
                captured["exposure"] = args
                captured["absolute"] = result
            elif obj == "prices":
                captured["base"] = args[1]
                captured["scores"] = result
            print(obj, timed[obj], flush=True)
            return result

        setattr(module, obj, wrapper)
        return function

    for obj in ("measurements", "native", "covariates", "search"):
        watch(program.catalog, obj)
    watch(program.paths, "physical")
    read = watch(program.reader, "read")
    prices = watch(program.reader, "prices")
    csv_path = work / "submission.csv"
    summary = program.run(
        root,
        pins,
        RAW / "test.parquet",
        csv_path,
        "products",
        contract.arm,
        contract.mode,
        RAW / "sample_submission.csv",
    )
    torch.cuda.synchronize()
    captured.update(
        elapsed=perf_counter() - start,
        timing=timed,
        summary=summary,
        device=torch.cuda.get_device_name(),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        csv=csv_path.read_bytes(),
    )
    begin = perf_counter()
    alternate = read(*captured.pop("exposure"), native_bf16=False)
    captured["portable"] = prices(captured["menu"].groups, captured["base"], alternate, contract.mode)
    captured["portable_s"] = perf_counter() - begin
    captured["portable_reserved"] = torch.cuda.max_memory_reserved() / 2**30
    return root, pins, proof, captured


def compare(root, pins, proof, got):
    import numpy as np

    from scripts.discovery import observed_bundle_runtime as submit
    from scripts.discovery.observed_bundle import read_smiles, require, verified

    config = pins["contract"]
    key = config["density"] + "_" + config["mode"]
    comparison = ROOT / (config["arm"] + ".json")
    doc = json.loads(verified(comparison, AUTHORITY))
    require(
        doc["visible_only"]
        and proof["state"] == doc["state"]
        and (config["density"] == "none" or pins["density"] == doc["density"]),
        "wrong test conditions",
    )
    ids = got.pop("ids")
    menu = got.pop("menu")
    price_file = verified(comparison.with_suffix(".npz"), doc["prices"])
    with np.load(io.BytesIO(price_file), allow_pickle=False) as expected:
        require(np.array_equal(ids, expected["ids"]), "wrong roster")
        for col in ("sid", "positions", "groups"):
            require(np.array_equal(getattr(menu, col), expected[col]), "wrong positions for " + col)
        score = expected[key]
        base = expected["scores"]
        if config["density"] == "fixed":
            base += expected["density"]
        wanted = submit.select(menu, score)
        for name, values, control in (
            ("native", menu.native, expected["native"]),
            ("early", menu.scores, expected["scores"]),
            ("absolute", got.pop("absolute"), expected["response"]),
            ("base", got.pop("base"), base),
            ("scores", got.pop("scores"), score),
            ("portable", got.pop("portable"), score),
        ):
            diff = values - control
            got[name] = dict(
                maximum=float(np.abs(diff).max()),
                rms=float(np.sqrt(np.mean(diff**2))),
                changed=int(np.count_nonzero(diff)),
            )
            if name in ("scores", "portable"):
                equal = submit.select(menu, values) == wanted
                got[name].update(first=int(equal[:, 0].sum()), positions=int(equal.sum()))
    smiles = read_smiles(root / "identity", wanted, pins["identity"])
    reference = dict(zip(ids, smiles.tolist(), strict=True))
    raw = got.pop("csv")
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    with (RAW / "sample_submission.csv").open() as f:
        require(
            [r["molecule_id"] for r in rows] == [r["molecule_id"] for r in csv.DictReader(f)],
            "wrong displayed owner order",
        )
    identical = all(r["smiles"].split(";") == reference[r["molecule_id"]] for r in rows)
    got.update(identical=identical, bytes=len(raw), csv_sha256=hashlib.sha256(raw).hexdigest())
    print(json.dumps(got, allow_nan=False), flush=True)
    require(
        len(rows) == 400
        and identical
        and got["scores"]["positions"] == 10000
        and all(got[k]["maximum"] < 3e-5 for k in ("native", "early", "base", "scores"))
        and got["absolute"]["changed"] == 0
        and got["summary"]["fallback"]["positions"] == 0,
        "deployment mismatch",
    )
    return raw


def run(name, sha):
    driver = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    usage = runpy.run_path("src/casmi/core/usage.py")
    target = ROOT / name
    if (target / "gpu.json").exists() or (target / "submission.csv").exists():
        raise FileExistsError("already measured")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=target) as tmp:
        root, pins, proof, got = execute(Path(tmp), name, sha)
        raw = compare(root, pins, proof, got)
    got.update(
        driver=driver,
        authority=AUTHORITY,
        patch=sha,
        pin=proof["manifest"],
        scope=scope.report(),
        usage=usage["process"](),
    )
    with (target / "submission.csv").open("xb") as f:
        f.write(raw)
    report = target / "gpu.json"
    with report.open("x") as f:
        json.dump(got, f, indent=2, allow_nan=False)
    print(hashlib.sha256(report.read_bytes()).hexdigest(), got["usage"], got["scope"])


if __name__ == "__main__":
    run(*sys.argv[1:])
