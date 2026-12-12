"""Cold, offline, answer-free raw menu conformance. This verifier is excluded from the package."""

import csv
import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path("data/tmp/discovery_observed_bundle_20261212").resolve()
TEST = Path("data/raw/competition").resolve()
ISSUE = Path("data/tmp/discovery_observed_issue_20261212/test").resolve()
REFINEMENT = Path("data/tmp/discovery_observed_transfer_20261212").resolve()
SCORES = "840e59ad775c48feae9bcc90e9c4348e22a328d6fd6dd36671aa743ae9556484"
MENU = "0021ec7a5b86df45ce6cb1f282e6da120e7d54b6d245cb3f22e0dc6d3d4acb1c"
INPUT = "4bc9f539ad58684d4bb4b9c422bc76db79e1ae1116c4204961f0bcd057ec3966"
OUTPUT = "834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891"


def check(root, pin, work):
    # Simulate an empty local working disk. All imported competition code must be in the ZIP.
    os.chdir(work)
    launch = runpy.run_path(str(root / "run.py"))
    pins = launch["install"](root, pin, work)
    import numpy as np
    import torch

    from scripts.discovery import observed_bundle_runtime as serving
    from scripts.discovery import observed_transfer, runtime
    from scripts.discovery.observed_bundle import Certificates, read_smiles, require, verified

    print("imports", len(sys.modules), flush=True)
    grid = serving.bank(root, TEST / "test.parquet", pins)
    require(
        hashlib.sha256(grid.sid).hexdigest()
        == "8b3b07ac5adca3b698639982a37100b77ef385cb2c4b83e8d18979f324b1ed88",
        "address disagreement",
    )
    layout = runtime.Layout(grid)
    weights = runtime.restore(root / "structure.pt", pins["structure"], device="cpu")
    with torch.inference_mode():
        ptr, idx, x = grid.search.sparse
        q = runtime.encode(weights, (ptr, idx, torch.as_tensor(x).bfloat16().float().numpy()), layout)
    print("raw", len(grid.ids), len(grid.sid), q.shape, "inputs", len(x), flush=True)
    del weights, q
    doc = json.loads(verified(ISSUE / "issue" / "scores.json", SCORES))
    z = np.memmap(
        ISSUE / "issue" / "scores.f32", mode="r", dtype=np.float32, shape=tuple(doc["binding"]["shape"])
    )
    require(hashlib.sha256(z).hexdigest() == doc["sha256"], "changed tape")
    cert = Certificates(root / "identity", pins["identity"])
    out, audit = runtime.order(grid, layout, z, cert, resolve=cert.resolve)
    meta = json.loads(verified(ISSUE / "menu" / "receipt.json", MENU))
    with np.load(
        io.BytesIO(verified(ISSUE / "menu" / "menu.npz", meta["sha256"])), allow_pickle=False
    ) as truth_free:
        require(
            set(out) == set(truth_free.files) and all(np.array_equal(out[k], truth_free[k]) for k in out),
            "changed prefix",
        )
    print("prefix", audit, "certificates", cert.resolved, flush=True)
    del z
    loc = REFINEMENT / "test" / "input"
    doc = json.loads(verified(loc / "receipt.json", INPUT))
    with np.load(io.BytesIO(verified(loc / "inputs.npz", doc["sha256"])), allow_pickle=False) as ref:
        require(
            np.array_equal(ref["ids"], grid.ids) and np.array_equal(ref["ions"], grid.search.ions.values),
            "changed ions",
        )
        ids = ref["physical"]
        sites, public = serving.project(root, pins, ids)
        require(
            np.array_equal(sites, ref["sites"]) and np.array_equal(public, ref["public"]),
            "changed transfer evidence",
        )
    print("graphs", len(ids), sites.shape, public.shape, flush=True)
    i = runtime.POLICIES.index("evidence")
    menu = serving.menu(out, i)
    buf = verified(root / "transfer.pt", pins["transfer"])
    models = observed_transfer.from_state(
        torch.load(io.BytesIO(buf), weights_only=True, map_location="cpu"), device="cpu"
    )
    del buf

    def project(rows):
        k = np.searchsorted(ids, rows)
        require(np.array_equal(ids[k], rows), "bad projection")
        return sites[k], public[k]

    y = observed_transfer.score(
        models, grid.search.ions.values, {"evidence": menu}, project, arms=("joint",)
    )["evidence"].cross[0]
    loc = REFINEMENT / "scores"
    doc = json.loads(verified(loc / "receipt.json", OUTPUT))
    with np.load(
        io.BytesIO(verified(loc / "test.npz", doc["reports"]["test"]["sha256"])), allow_pickle=False
    ) as ref:
        signed = ref["cross"][i, -1]
    chosen = serving.select(menu, signed)
    cpu = serving.select(menu, y)
    eq = cpu == chosen
    print(
        "cpu-reference",
        abs(y - signed).max(),
        "top1",
        int(eq[:, 0].sum()),
        "positions",
        int(eq.sum()),
        flush=True,
    )
    fallback = serving.fill_short(root, TEST / "test.parquet", grid, cert, chosen)
    require(fallback["owners"] == 0, "unexpected incomplete owners")
    text = read_smiles(root / "identity", chosen, pins["identity"])
    output = work / "submission.csv"
    sample = TEST / "sample_submission.csv"
    serving.submit(output, grid.ids, text, sample)
    with output.open() as ours, sample.open() as official:
        rows = list(csv.DictReader(ours))
        require(len(rows) == 400 and all(len(r["smiles"].split(";")) == 25 for r in rows), "bad CSV")
        require(
            [r["molecule_id"] for r in rows] == [r["molecule_id"] for r in csv.DictReader(official)], "order"
        )
    print(
        "submission",
        output.stat().st_size,
        hashlib.sha256(output.read_bytes()).hexdigest(),
        fallback,
        flush=True,
    )
    for name, module in sys.modules.items():
        if name.split(".")[0] in {"casmi", "scripts", "polars", "rdkit"} and getattr(
            module, "__file__", None
        ):
            require(Path(module.__file__).resolve().is_relative_to(work), "external module " + name)
    target = ROOT / "evidence.joint.cross.csv"
    if target.exists():
        require(target.read_bytes() == output.read_bytes(), "changed output")
    else:
        output.rename(target)


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as temp:
        check(ROOT / "bundle", sys.argv[1], Path(temp))
    print(usage["process"](), scope.report())
