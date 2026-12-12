"""Run the mounted product model first. Open the independent reference after its output closes."""

import csv
import hashlib
import io
import json
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

session = runpy.run_path("scripts/discovery/observed/observed_path_check.py")
ROOT, PIN, RAW, AUTHORITY = (session[k] for k in ("ROOT", "PIN", "RAW", "AUTHORITY"))


def execute(work):
    root = session["mount"](work)
    os.chdir(work)
    start = perf_counter()
    pins = runpy.run_path(str(root / "run.py"))["install"](root, PIN, work)
    import torch

    from scripts.discovery import observed_physical_runtime as program

    torch.cuda.init()
    captured = {}
    timed = {"cold": perf_counter() - start}
    print("cold", timed, torch.cuda.get_device_name(), flush=True)

    def watch(name):
        function = getattr(program, name)

        def measure(*args, **kwargs):
            t = perf_counter()
            result = function(*args, **kwargs)
            timed[name] = perf_counter() - t
            if name == "measurements":
                captured["ids"] = result[1].ids
            elif name == "native":
                captured["native_sha256"] = hashlib.sha256(result[0]).hexdigest()
            elif name == "search":
                captured["menu"] = result[0]
            elif name == "read":
                captured["delta"] = result
                captured["exposure"] = args
            print(name, timed[name], flush=True)
            return result

        setattr(program, name, measure)
        return function

    for name in ("measurements", "terms", "native", "covariates", "search", "physical"):
        watch(name)
    read = watch("read")
    path = work / "submission.csv"
    report = program.run(
        root,
        pins,
        RAW / "test.parquet",
        path,
        "products",
        "independent",
        "cross",
        RAW / "sample_submission.csv",
    )
    torch.cuda.synchronize()
    captured.update(
        timing=timed,
        seconds=perf_counter() - start,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        device=torch.cuda.get_device_name(),
        summary=report,
        csv=path.read_bytes(),
    )
    fallback = perf_counter()
    captured["portable_delta"] = read(*captured.pop("exposure"), native_bf16=False)
    captured["portable_s"] = perf_counter() - fallback
    captured["portable_reserved"] = torch.cuda.max_memory_reserved() / 2**30
    return root, pins, captured


def compare(root, pins, report):
    import numpy as np

    from scripts.discovery import observed_bundle_runtime as submit
    from scripts.discovery.observed_bundle import read_smiles, require, verified

    receipt = json.loads(verified(ROOT / "authority.json", AUTHORITY))
    with np.load(io.BytesIO(verified(ROOT / "authority.npz", receipt["prices"])), allow_pickle=False) as ref:
        menu = report.pop("menu")
        ids = report.pop("ids")
        require(np.array_equal(ids, ref["ids"]), "owner mismatch")
        for key in ("sid", "positions", "groups"):
            require(np.array_equal(getattr(menu, key), ref[key]), "changed support " + key)
        wanted = submit.select(menu, ref["final"])
        for name, values, source in (
            ("native", menu.native, "native"),
            ("early", menu.scores, "scores"),
            ("independent", menu.scores + report.pop("delta"), "final"),
            ("portable", menu.scores + report.pop("portable_delta"), "final"),
        ):
            diff = values - ref[source]
            report[name] = dict(
                maximum=float(np.abs(diff).max()),
                rms=float(np.sqrt(np.mean(diff**2))),
                changed=int(np.count_nonzero(diff)),
            )
            if source == "final":
                same = submit.select(menu, values) == wanted
                report[name].update(first=int(same[:, 0].sum()), positions=int(same.sum()))
    expect = dict(zip(ids, read_smiles(root / "identity", wanted, pins["identity"]).tolist(), strict=True))
    raw = report.pop("csv")
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    with (RAW / "sample_submission.csv").open() as official:
        require(
            [row["molecule_id"] for row in rows] == [row["molecule_id"] for row in csv.DictReader(official)],
            "changed public roster",
        )
    identical = all(row["smiles"].split(";") == expect[row["molecule_id"]] for row in rows)
    report.update(identical=identical, bytes=len(raw), csv_sha256=hashlib.sha256(raw).hexdigest())
    print(json.dumps(report, allow_nan=False), flush=True)
    require(
        len(rows) == 400
        and identical
        and report["independent"]["positions"] == 10000
        and all(report[k]["maximum"] < 3e-5 for k in ("native", "early", "independent"))
        and report["summary"]["fallback"]["positions"] == 0,
        "serving mismatch",
    )
    path = ROOT / "products.independent.cross.csv"
    with path.open("xb") as f:
        f.write(raw)


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        root, pins, report = execute(Path(tmp))
        compare(root, pins, report)
    report.update(pin=PIN, scope=scope.report(), usage=usage["process"](), authority=AUTHORITY)
    print(report["usage"], report["scope"])
    with (ROOT / "gpu.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
