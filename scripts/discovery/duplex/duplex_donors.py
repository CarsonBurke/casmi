"""Fresh W parent competition and product scoring with signed two-stream queries."""

import argparse
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_writer_w_issue as io
from scripts.discovery.observed_bundle import require

ROOT = io.ROOT.with_name("discovery_duplex_donors_20261212")
RAW = "60839d43654439236ecb0082c6e3dc82df77240ab5011e59ac176d8021ad6fd1"
PLAN = "de2a23cfd4918e3c578b62e3eb6438e809adbef1a5f59ab5d1380acc74d33bdf"
FIT = "ee3aa6a5294897c51b74cb4c816eca518c7ad5d42693435ec8abe81684f3eeeb"
SEAL = "2f677f5ed4ea36dccaa39d3c9f1f9b54289c16fef2ef1faf428c0d012ee23042"
BALANCED = {
    "diagnostic": "f11d816b7cefd377bb90a64adbe336d0526f369007f6a9d152e18bb5d062391b",
    "visible": "d9f3d1ff13e3ad684b4a5a9d9cb8c58b4c9671ea432da49adb7e6a42d3cb0966",
}


def inputs(roles, pin):
    """Check the measured projection, including rows without admitted inventory support."""
    from scripts.discovery import duplex_completion as c
    from scripts.discovery import retrieval_production_issue as source

    require(c.FIT == FIT, "changed production state")
    if roles == io.audit.ROLES:
        require(pin == RAW, "unrecognised measurement authority")
        axes = source.receipt(roles[0], FIT, pin)["axes"]
        require(all(axes[r]["search"] == io.observed_issue_release.PINS[r][0] for r in roles), "wrong axis")
        return pin
    require(roles == ("test",), "mixed authorities")
    proof = io.prior(c.VISIBLE.with_suffix(".json"), pin)
    require(
        proof["release"] == SEAL
        and proof["owners"] == io.prior(ROOT / "visible/prepare.json", PLAN)["owners"],
        "wrong visible issue",
    )
    return proof["sha256"]


def scorer(roles, pin):
    import torch

    from scripts.discovery import duplex_completion as c
    from scripts.discovery import observed_issue

    model = c.reader("diagnostic" if roles == io.audit.ROLES else "test", inputs(roles, pin))
    owners, filled = [], []
    start = 0
    with torch.inference_mode():
        for role in roles:
            projection = io.observed_search.load(role, io.observed_issue_release.PINS[role][0])
            owners.append(io.routes.digest(projection.ids))
            end = start + len(projection)
            part = model.query[start:end]
            expected = projection.observed > 0
            missing = expected & ~part.any(1).cpu().numpy()
            if missing.any():
                # The raw DB receiver only encoded owners with an admitted position.
                layout = SimpleNamespace(offsets=np.r_[0, missing.cumsum()])
                extra = observed_issue.encode(model.model, projection.sparse, layout)
                where = torch.from_numpy(missing).to(part.device)
                part[where] = extra[where]
            require(np.array_equal(expected, part.any(1).cpu().numpy()), "unmeasured W projection")
            filled.append(int(missing.sum()))
            start = end
    require(start == len(model.query), "unassigned projections")
    return model, dict(owners=owners, filled=filled, query=io.routes.digest(model.query.cpu().numpy()))


def price(root, roles, pin):
    import torch

    asset = io.proof.reader(io.routes.PARENT)
    if roles == io.audit.ROLES:
        reports = io.prior(io.audit.ROOT / "routes.json", io.ROUTE)["reports"]
        owners = [reports[r]["owners"] for r in roles]
        plans = [io.routes.archived(r) for r in roles]
    else:
        plan = io.prior(root / "prepare.json", PLAN)
        owners = [plan["owners"]]
        plans = [io.writer.law.Routes(**io.load(root / "plan.npz", plan["plan"]))]
    model, proof = scorer(roles, pin)
    require(owners == proof["owners"], "query order mismatch")
    values, parent = io.writer.parent_values(asset, plans, model, grant())
    tag = (
        "a6a71603da86a3384643293d9ae061f24a5a3fe03ceafc622b57e0038817507f"
        if roles == io.audit.ROLES
        else "da1b2f584a7fcd47e3f544b11e7f66ef5989df31c0bb5de3d8761a044b2abba3"
    )
    old = io.prior(io.ROOT / root.name / "price.json", tag)["parent"]
    require(all(parent[k] == old[k] for k in ("sid", "parents", "prices")), "parent roster mismatch")
    rows = io.writer.select(plans, asset, values)
    stamp = io.save(root / "rows.npz", **rows)
    return dict(rows=stamp, parent=parent, reserved=torch.cuda.max_memory_reserved() / 2**30, **proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authority", choices=io.ROLES)
    steps = dict(price=price, geometry=io.geometry)
    parser.add_argument("step", choices=steps)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    roles = io.ROLES[args.authority]
    root = ROOT / args.authority
    root.mkdir(exist_ok=True, parents=True)
    started = perf_counter()
    with usage.Scope() as scope:
        doc = steps[args.step](root, roles, args.pin)
    doc.update(
        fit=FIT,
        roles=roles,
        upstream=args.pin,
        code=io.audit.sha(__file__),
        base=io.audit.sha(io.__file__),
        writer=io.audit.sha(io.writer.__file__),
        elapsed=perf_counter() - started,
        usage=usage.process(),
        scope=scope.report(),
    )
    print(doc, flush=True)
    io.audit.stamp(root / (args.step + ".json"), doc)


if __name__ == "__main__":
    main()
