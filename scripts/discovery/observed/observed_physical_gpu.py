"""Run the mounted deployment at raw input parity. Open reference prices only after its CSV closes."""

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

ROOT = Path("data/tmp/discovery_observed_physical_20261212/environment").resolve()
RAW = Path("data/raw/competition").resolve()
AUTHORITY = "5d9f251d00f167f12dd93b717c7909cc7772546432361541c65dcd806994e12c"


def execute(root, pin, work):
    os.chdir(work)
    start = perf_counter()
    pins = runpy.run_path(str(root / "run.py"))["install"](root, pin, work)
    import torch

    from scripts.discovery import observed_physical_runtime as run

    torch.cuda.init()
    timing = {"cold": perf_counter() - start}
    capture = {}
    print("cold", timing, torch.cuda.get_device_name(), flush=True)

    def watch(name):
        original = getattr(run, name)

        def call(*args, **kwargs):
            t = perf_counter()
            result = original(*args, **kwargs)
            timing[name] = perf_counter() - t
            if name == "measurements":
                capture["ids"] = result[1].ids
            if name == "native":
                capture["native_sha256"] = hashlib.sha256(result[0]).hexdigest()
            if name == "search":
                capture["menu"] = result[0]
            if name == "read":
                capture["delta"] = result
                capture["control"] = args
            print(name, timing[name], flush=True)
            return result

        setattr(run, name, call)
        return original

    for name in ("measurements", "terms", "native", "covariates", "search", "physical"):
        watch(name)
    original = watch("read")
    path = work / "submission.csv"
    summary = run.run(
        root,
        pins,
        RAW / "test.parquet",
        path,
        "products",
        "environment",
        "cross",
        RAW / "sample_submission.csv",
    )
    torch.cuda.synchronize()
    capture.update(
        timing=timing,
        seconds=perf_counter() - start,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        device=torch.cuda.get_device_name(),
        summary=summary,
        csv=path.read_bytes(),
    )
    for name, mod in sys.modules.items():
        if (
            name.split(".")[0] in {"casmi", "scripts", "polars", "rdkit"}
            and getattr(mod, "__file__", None)
            and not Path(mod.__file__).resolve().is_relative_to(work)
        ):
            raise ValueError("external module " + name)
    alt = perf_counter()
    control = capture.pop("control")
    capture["portable_delta"] = original(*control, native_bf16=False)
    paired = run.reader(
        run.weight(
            ROOT.parent / "bundle",
            {"paired": "d0d8e2285da4231ba56feebbf268d283a49a810985f46d7568ebb196cd62416c"},
            "paired",
        ),
        "paired",
    )
    capture["paired_delta"] = original(control[0], paired)
    capture["portable_s"] = perf_counter() - alt
    return capture, pins


def compare(capture, root, pins):
    import numpy as np

    from scripts.discovery import observed_bundle_runtime as submit
    from scripts.discovery.observed_bundle import read_smiles, require, verified

    ref = json.loads(verified(ROOT / "authority.json", AUTHORITY))
    with np.load(io.BytesIO(verified(ROOT / "authority.npz", ref["prices"])), allow_pickle=False) as f:
        archive = {k: f[k] for k in f.files}
    menu = capture.pop("menu")
    ids = capture.pop("ids")
    require(np.array_equal(ids, archive["ids"]), "changed owner order")
    for key in ("sid", "positions", "groups"):
        require(np.array_equal(getattr(menu, key), archive[key]), "changed support " + key)
    score = menu.scores + capture.pop("delta")
    alt = menu.scores + capture.pop("portable_delta")
    chosen = submit.select(menu, archive["final"])
    for key, values, reference in (
        ("native", menu.native, archive["native"]),
        ("early", menu.scores, archive["scores"]),
        ("environment", score, archive["final"]),
        ("paired", menu.scores + capture.pop("paired_delta"), archive["paired"]),
        ("portable", alt, archive["final"]),
    ):
        offset = values - reference
        capture[key] = dict(
            maximum=float(np.abs(offset).max()),
            rms=float(np.sqrt(np.mean(offset**2))),
            changed=int(np.count_nonzero(offset)),
        )
        if key in ("paired", "environment", "portable"):
            eq = submit.select(menu, values) == submit.select(menu, reference)
            capture[key].update(first=int(eq[:, 0].sum()), positions=int(eq.sum()))
    file = capture.pop("csv")
    rows = list(csv.DictReader(io.StringIO(file.decode())))
    with (RAW / "sample_submission.csv").open() as official:
        require(
            [r["molecule_id"] for r in rows] == [r["molecule_id"] for r in csv.DictReader(official)],
            "changed roster or order",
        )
    expected = read_smiles(root / "identity", chosen, pins["identity"])
    by_id = dict(zip(ids, expected.tolist(), strict=True))
    identical = all(r["smiles"].split(";") == by_id[r["molecule_id"]] for r in rows)
    capture.update(identical=identical, csv_sha256=hashlib.sha256(file).hexdigest(), bytes=len(file))
    print(json.dumps(capture, allow_nan=False), flush=True)
    require(
        len(rows) == 400
        and identical
        and capture["paired"]["positions"] == capture["environment"]["positions"] == 10000
        and max(capture["paired"]["maximum"], capture["environment"]["maximum"]) < 0.00003
        and capture["early"]["maximum"] < 0.00003
        and capture["summary"]["fallback"]["positions"] == 0,
        "serving mismatch",
    )
    out = ROOT / "products.environment.cross.csv"
    if out.exists():
        require(file == out.read_bytes(), "different earlier release")
    else:
        with out.open("xb") as f:
            f.write(file)
    return capture


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    pin = sys.argv[1]
    root = ROOT / "bundle"
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        captured, pins = execute(root, pin, Path(tmp))
        stats = compare(captured, root, pins)
    stats.update(pin=pin, scope=scope.report(), usage=usage["process"](), authority=AUTHORITY)
    print(stats["usage"], stats["scope"])
    with (ROOT / "gpu.json").open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=2)
