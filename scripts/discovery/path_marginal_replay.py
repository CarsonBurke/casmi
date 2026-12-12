"""Verify portable K2 emission against both previously locked product menus, without labels."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import path_marginal as portable
from scripts.discovery import event_issue, observed_two_channel
from scripts.discovery import path_contamination as locked
from scripts.discovery import path_opportunity as source
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_path_marginal_20261212")
PRICE = "db94d88b669927f849c47c8c788a196c08bbec359b492ff2fa43f9f5dba90333"
ACTIVITY = "3d9d07d22440bbb63ab50b957c5c04d24b5545a84a834ec6702d7da9e12b1bf3"


def corrections(net, table, ids, cap):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = portable.corrections(net, *args)
    return output, args[0][0].overflow | args[3].batch.overflow


def replay(role, network, run, menu, reference, headers, tape):
    start = perf_counter()
    expected = headers["products"]
    virtual = source.direct.resolve.load(role)["products"]
    require(
        np.array_equal(virtual.source.sid[virtual.source.index], menu.sid)
        and data.sha(virtual.source.owners) == headers["owners"]
        and data.sha(menu.sid) == expected["sid"]
        and data.sha(menu.groups) == expected["groups"]
        and data.sha(menu.scores) == expected["input"],
        "invalid positions",
    )
    second = observed_two_channel.load(role, "products", bridge=virtual)
    table = run.TRAIN.Physical(virtual, second, virtual.sites)
    slots = int((menu.groups >= 0).sum())
    count = len(second.hits)
    del second
    driver = SimpleNamespace(TRAIN=run.TRAIN, ARMS=("native", "mixed_delta"), corrections=corrections)
    torch.cuda.synchronize()
    before = perf_counter()
    result = virtual.restore(event_issue.increments(driver, network, table)).cpu().numpy()
    after = perf_counter()
    fields = dict(zip((*source.ARMS, *source.PEER, *source.FIELDS), tape, strict=True))
    require(result.shape == (2, *menu.sid.shape) and result.dtype == np.float32, "incorrect shape")
    for name, out in zip(("native", "mix"), result, strict=True):
        diff = abs(out - fields[name])
        require(not diff.any(), f"{role} {name} drift: {diff.max()}, {np.count_nonzero(diff)}")
    require(np.array_equal(reference, result[0]), "independent control drift")
    final = portable.prices(menu.groups, menu.scores, result)
    require(data.sha(final) == expected["hashes"]["marginal"], "new formula score")
    alternative = portable.tensor_prices(*map(torch.from_numpy, (menu.groups, menu.scores, result))).numpy()
    discrepancy = float(np.max(np.abs(alternative - final)))
    require(discrepancy < 1e-10, "nested differentiable score mismatch")
    return dict(
        rows=len(menu.groups),
        positions=slots,
        events=count,
        owner=headers["owners"],
        nominal=data.sha(result[0]),
        change=data.sha(result[1]),
        score=data.sha(final),
        torch64_error=discrepancy,
        setup=before - start,
        inference=after - before,
        elapsed=perf_counter() - start,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        usage=usage.process(),
    )


@torch.no_grad()
def run_all(scope):
    start = perf_counter()
    require(
        not ROOT.exists()
        and not ROOT.is_symlink()
        and data.digest(locked.LOCK) == PRICE
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "invalid replay",
    )
    receipt = json.loads(locked.LOCK.read_bytes())["binding"]
    require(
        receipt["pressures"] == ACTIVITY
        and receipt["source"] == source.CONTROL
        and receipt["fit"] == source.FIT,
        "unrelated chemistry",
    )
    source.direct.event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    run = source.direct.event.trial(source.MODEL)
    net = source.direct.event.event_fit.models(run.TRAIN, source.FIT)["independent"]
    ref, doc = source.direct.load(run, source.FIT, source.CONTROL)
    menu, base = source.direct.event.products.menus()
    proof, tape = source.read(ACTIVITY)
    rows = {}
    for i, role in enumerate(locked.ROLES):
        owner = base["reports"][role]["owners"]
        require(
            owner
            == doc["reports"][role]["owners"]
            == proof["report"][role]["owners"]
            == receipt["roles"][role]["owners"],
            "invalid owners",
        )
        nominal = ref[role]["products"][source.direct.event.arms(run).index("independent")]
        row = replay(role, net, run, menu[role]["products"], nominal, receipt["roles"][role], tape[role])
        print(role, row, perf_counter() - start, flush=True)
        rows[role] = row
        if not i:
            require(perf_counter() - start + row["inference"] * 2 < 17, "over profile budget")
    summary = dict(
        reports=rows,
        prices=PRICE,
        activity=ACTIVITY,
        helper=data.digest(portable.__file__),
        script=data.digest(__file__),
        scope=scope.report(),
        usage=usage.process(),
        elapsed=perf_counter() - start,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
    )
    ROOT.mkdir()
    path = ROOT / "receipt.json"
    with path.open("x") as out:
        json.dump(summary, out, indent=2, allow_nan=False)
    print(data.digest(path), summary["usage"], summary["scope"], summary["elapsed"], summary["reserved"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        run_all(scope)
