"""Resolve three competing physical generation routes on one catalogue log scale."""

from time import perf_counter

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import novel_competition as policy
from scripts.discovery import analog_memory_closure as plans
from scripts.discovery import inverse_writer as io
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "9d3631f17042af57919e18c0e1e1a12aa9fc22ec409b02374c53f9820c599531"
ROOT, ROLES = plans.ROOT, plans.ROLES
wide = plans.wide
ARMS = (
    "c",
    "h",
    "w",
    "ch",
    "cw",
    "hw",
    "all",
    "split",
    "flat",
    "joint",
    "raw",
    "outside",
    "unlisted",
    "unmeasured",
)


def binding():
    return dict(
        overlap=PIN,
        sources=plans.binding(),
        operator=io.digest(__file__),
        competition=io.digest(policy.__file__),
        price=io.digest(plans.old.law.__file__),
        arms=list(ARMS),
        promotion=False,
    )


def assignments(plan):
    words = np.unique(np.concatenate([p["words"] for p in plan]))
    keys = chem.metric_keys([s.decode() for s in words], workers=grant())
    for p in plan:
        matched = keys[np.searchsorted(words, p["words"])[p["codes"]]]
        yield plans.law.close(p["classes"], p["position"], matched)


def inventory_size():
    source = wide.order
    projected = read_receipt(source.ROOT / "effects.json", source.PIN)["binding"]["projection"]
    return int(read_receipt(source.ROOT / "inputs.json", projected)["known"])


def recovered(old, new, posterior, aliases, size):
    """Offer the same molecule at most once, preserving all original source offsets."""
    c = old["logits"][plans.old.ARMS.index("completion"), :, :128]
    h = old["logits"][plans.old.ARMS.index("preserve"), :, 128:]
    w = new["logits"][wide.PRESERVE]
    require(
        np.array_equal(old["db"], new["db"])
        and np.array_equal(old["sid"], new["sid"])
        and (new["db_groups"] < size).all(),
        "nonidentical catalogue",
    )
    rows = np.arange(len(c), dtype=np.int64)[:, None]
    width = np.int64(max(new["groups"].max(), size)) + 1
    seen = (rows * width + new["db_groups"])[np.isfinite(old["db"])]
    measured = np.isin(rows * width + new["groups"], seen, kind="sort")
    missing = np.where(new["groups"] >= size, w, -np.inf)
    unseen = np.where(~measured, w, -np.inf)
    flat = old["logits"][plans.old.ARMS.index("flat"), :, 128:]
    x = np.full_like(w, -np.inf)
    scores = np.empty((len(ARMS), len(c), aliases.shape[1]), np.float64)
    for dst, name in zip(scores, ARMS, strict=True):
        if name in ("c", "h", "w", "ch", "cw", "hw"):
            dst[:, :128] = c if "c" in name else x
            dst[:, 128:256] = h if "h" in name else x
            dst[:, 256:] = w if "w" in name else x
            continue
        dst[:, :128] = c
        dst[:, 128:256] = flat if name == "flat" else h
        if name in ("joint", "raw", "outside"):
            dst[:, 256:] = posterior[wide.ARMS.index(name)]
        else:
            dst[:, 256:] = {"unlisted": missing, "unmeasured": unseen}.get(name, w)
        if name == "split":
            dst -= np.log(3.0)
    z = policy.unique_prices(scores, aliases)
    require(
        np.array_equal(np.isfinite(z[ARMS.index("c"), :, :128]), np.isfinite(c))
        and np.array_equal(np.isfinite(z[ARMS.index("h"), :, 128:256]), np.isfinite(h))
        and np.array_equal(np.isfinite(z[ARMS.index("w"), :, 256:]), np.isfinite(w)),
        "new metric denial in an active singleton control",
    )
    support = np.isfinite(scores[ARMS.index("all")])
    novel = np.isfinite(z[ARMS.index("all")])
    collapsed = support.sum(1) - novel.sum(1)
    return dict(
        db=old["db"],
        owners=new["owners"],
        db_groups=new["db_groups"],
        groups=np.column_stack((old["groups"], new["groups"])),
        alias=aliases,
        logits=z,
    ), dict(
        owners=io.sha(new["owners"]),
        alias=io.sha(aliases),
        scores=io.sha(z),
        active=int(support.sum()),
        collapsed=int(collapsed.sum()),
        affected=int((collapsed > 0).sum()),
        unique_keys=int(novel.sum()),
        offered=np.isfinite(z).sum(axis=(1, 2)).tolist(),
        unlisted=int(np.isfinite(missing).sum()),
        unmeasured=int(np.isfinite(unseen).sum()),
        first=(z.max(2) > old["db"].max(1)).sum(1).tolist(),
    )


def proposals(plan, aliases):
    lower = plans.old.load(plans.EARLIER)
    products, prices = wide.load(plans.QUARTETS)
    size = inventory_size()
    for role, old, new, proposal, alias in zip(
        ROLES, wide.panels(lower), wide.panels(products), plan, aliases, strict=True
    ):
        require(alias.shape == proposal["classes"].shape, "changed physical positions")
        views, report = recovered(old, new, prices[role], alias, size)
        altered = proposal["classes"] != alias
        report.update(changed=int(altered.sum()), denied=int(((alias < 0) & altered).sum()))
        yield role, views, report


def issue():
    start = perf_counter()
    _, plans_by_role = plans.load(PIN)
    plan = wide.panels(plans_by_role)
    aliases = list(assignments(plan))
    ready = perf_counter()
    report, patch = {}, {}
    for (role, result, summary), p in zip(proposals(plan, aliases), plan, strict=True):
        report[role] = summary
        changed = result["alias"] != p["classes"]
        patch[role + "_address"] = np.flatnonzero(changed)
        patch[role + "_values"] = result["alias"][changed]
    path = ROOT / "alias.npz"
    with path.open("xb") as f:
        np.savez(f, **patch)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        reports=report,
        metric_s=ready - start,
        price_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "issued.json", pin)
    require(doc["binding"] == binding(), "changed pricing activity")
    _, plans_by_role = plans.load(PIN)
    plan = wide.panels(plans_by_role)
    aliases = []
    with np.load(checked(ROOT / "alias.npz", doc["sha"]), allow_pickle=False) as f:
        for layer, role in zip(plan, ROLES, strict=True):
            alias = layer["classes"].copy()
            alias.ravel()[f[role + "_address"]] = f[role + "_values"]
            aliases.append(alias)
    for role, views, report in proposals(plan, aliases):
        require(report == doc["reports"][role], "identity or price drift")
        yield role, views


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "issued.json", doc)
