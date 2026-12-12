"""Post-issue exact log probabilities under each locked full-catalogue policy."""

from __future__ import annotations

import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import motif_forensic as audit
from scripts.discovery import motif_raw as raw
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import require

FIELDS = ("structure", "formula", "total", "d_structure", "d_formula", "d_total")


def decompose(native, offset, first, answer, group):
    """The derivative is of the log probability vs the common native coefficient at 1."""
    a = first[group]
    b = first[group + 1] if group + 1 < len(first) else len(native)
    require(a <= answer < b, "answer outside declared group")
    z = np.asarray(native, dtype=float)
    q = z + offset
    ma = q.max()
    weights = np.exp(q - ma)
    mass = float(weights.sum())
    group_mass = float(weights[a:b].sum())
    # A stable fallback if the solution branch is very far below the maximum.
    if group_mass < 1e-200:
        mg = q[a:b].max()
        local = np.exp(q[a:b] - mg)
        part = mg + np.log(local.sum())
        center = local @ z[a:b] / local.sum()
    else:
        part = ma + np.log(group_mass)
        center = weights[a:b] @ z[a:b] / group_mass
    total = ma + np.log(mass)
    overall = weights @ z / mass
    return np.array(
        (
            part - q[answer],
            total - part,
            total - q[answer],
            z[answer] - center,
            center - overall,
            z[answer] - overall,
        )
    )


def collect():
    label = raw.original.read_receipt(raw.ROOT / "grade.json", audit.GRADE)
    require(label["arms"] == list(audit.ARMS) and not label["allow_promotion"], "wrong grade")
    bank, layout, reference, _ = rank.open_all(raw.ROLE, *raw.PINS)
    trial = raw.issue.kernel.open_prices(
        raw.TRIAL.issue, label["issue"], raw.binding(label["fit"], bank, layout)
    )
    table = audit.census.report.table(raw.ROLE)
    routes = bank.search.routes
    size = routes.visible[layout.routes]
    adjustment = np.log(routes.probability[layout.routes]) - np.log(size)
    require(np.array_equal(size, np.diff(layout.slot)) and np.isfinite(adjustment).all(), "shift drift")
    path = raw.ROOT / "outcomes.npz"
    require(data.digest(path) == label["outcomes"], "changed prior grades")
    owner = table["owner"].to_numpy()
    with np.load(path, allow_pickle=False) as outcomes:
        require(np.array_equal(owner, np.flatnonzero(outcomes["offered"])), "admission changed")
        names = ("all", *audit.census.study.SOURCES[raw.ROLE], "no_nitrogen", "oxygen_rich", "both")
        masks = {k: outcomes[k][owner] for k in names}
    addresses = table.select("owner", "address", "sid", "width", "start")
    results = np.empty((len(table), len(audit.ARMS), len(FIELDS)))
    prices = (reference[0], *trial)
    for t, (i, address, sid, width, start) in enumerate(addresses.iter_rows()):
        a, b = layout.offsets[i : i + 2]
        lo, hi = layout.route_off[i : i + 2]
        group = np.searchsorted(layout.slot[lo:hi], address, side="right") - 1
        row = lo + group
        require(
            group >= 0
            and layout.slot[row] == start
            and size[row] == width
            and bank.sid[layout.starts[row] + address - start] == sid,
            "incorrect assignment",
        )
        first = layout.slot[lo:hi] - a
        offset = np.repeat(adjustment[lo:hi], size[lo:hi])
        for j, tape in enumerate(prices):
            results[t, j] = decompose(tape[a:b], offset, first, address - a, group)
    require(
        np.isfinite(results).all()
        and (results[:, :, :3] >= -1e-10).all()
        and np.allclose(results[:, :, ::3] + results[:, :, 1::3], results[:, :, 2::3]),
        "likelihood decomposition failed",
    )
    return results, masks, table["family"].to_numpy()


def main():
    out = raw.ROOT / "categorical.json"
    require(not out.exists() and not out.is_symlink(), "existing diagnostic")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        values, masks, family = collect()
        report = {}
        for key, keep in masks.items():
            v = values[keep]
            _, band = round_grade.intervals(family[keep], v[:, 1:] - v[:, :1], draws=8192)
            report[key] = dict(
                n=int(keep.sum()),
                means={k: v[:, :, i].mean(0).tolist() for i, k in enumerate(FIELDS)},
                delta95={k: band[:, i].tolist() for i, k in enumerate(FIELDS)},
            )
        doc = dict(
            issuer=data.digest(__file__),
            grade=audit.GRADE,
            arms=audit.ARMS,
            results=report,
            usage=usage.process(),
            scope=scope.report(),
            allow_promotion=False,
        )
        content = json.dumps(doc, indent=2, allow_nan=False) + "\n"
        with out.open("x") as f:
            f.write(content)
    print("Diagnostic", data.digest(out), usage.process(), scope.report())


if __name__ == "__main__":
    main()
