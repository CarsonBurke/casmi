"""Fixed-menu exposure diagnostics after score and candidate ordering have both been sealed."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.inverse.biosynthesis import component, reattach, signature
from scripts.discovery import biosynthesis_issue as issue
from scripts.discovery import observed_context_grade as common
from scripts.discovery import (
    observed_objective_grade,
    observed_path_mass_grade,
    observed_transfer_grade,
    round_grade,
    system_grade,
)
from scripts.discovery import regate_innovation_grade as reference
from scripts.discovery.biosynthesis_inputs import ROLES, ROOT, checked
from scripts.discovery.refit_model_data import digest, require, sha

PAIRS = [(name, "scalar") for name in issue.ARMS[1:]] + [
    ("both", "permuted"),
    ("both", "menus"),
    ("both", "placement"),
]
PRIOR = {
    "history": "4aa81ec8f1b7548a85b3e9386474ce832c04a271a436c545d0b73030b84f1876",
    "prospective": "57cdf9aac0b535fb7f45335d35797ca870535a026c086848c7143892b3222d19",
}


@njit(cache=True)
def token(graph):
    """One-hop neighborhood tokens without atom order or address."""
    n = 0
    codes = np.empty(48, np.uint64)
    for i in range(48):
        if not graph[i, 0]:
            break
        z = np.uint64(0)
        for j in range(4):
            z = z * np.uint64(256) + np.uint64(graph[i, j])
        h = np.uint64(0)
        for j in range(4, 8):
            entry = graph[i, j]
            if not entry:
                break
            u = (entry & 63) - 1
            k = np.uint64(graph[u, 0] * 32 + (graph[u, 2] & 7) * 4 + (entry >> 6))
            t = k * np.uint64(0x9E3779B185EBCA87)
            h += t ^ (t >> np.uint64(23))
        codes[i] = z * np.uint64(0xA24BAED4963EE407) + h
        n += 1
    return np.sort(codes[:n])


@njit(cache=True)
def overlap(left, right):
    i = j = common_count = 0
    while i < len(left) and j < len(right):
        if left[i] < right[j]:
            i += 1
        elif right[j] < left[i]:
            j += 1
        else:
            i += 1
            j += 1
            common_count += 1
    return common_count / (len(left) + len(right) - common_count)


@njit(cache=True)
def exchanges(graph, n):
    queue = np.empty(48, np.int32)
    seen = np.empty(48, np.bool_)
    scratch = np.empty_like(graph)
    keys = np.empty(48 * 4 * 48, np.uint64)
    count = 0
    if n < 3 or np.any(graph[:n, 2] >= 64) or component(graph, 0, -1, seen, queue) != n:
        return keys[:0]
    start = signature(graph, n)
    for i in range(n):
        a = graph[i]
        if a[1] >> 3 != 8 or a[2] & 7 < 2:
            continue
        for k in range(4, 8):
            tag = a[k]
            if not tag or tag > 63:
                continue
            component(graph, tag - 1, i, seen, queue)
            if seen[i]:
                continue
            for j in range(n):
                b = graph[j]
                if (
                    not seen[j]
                    and a[0] == b[0]
                    and b[2] + 1 == a[2]
                    and b[1] == a[1] + 1
                    and b[1] >> 3 == 8
                    and a[3] == b[3]
                ):
                    reattach(graph, i, k, j, scratch)
                    key = signature(scratch, n)
                    if key != start:
                        keys[count] = key
                        count += 1
    return np.sort(keys[:count])


@njit(cache=True)
def pairs(index, sites, same, slot):
    close = np.zeros_like(same)
    bridge = np.zeros_like(same)
    cache = np.zeros((len(sites), 48), np.uint64)
    sizes = np.zeros(len(sites), np.uint8)
    signatures = np.zeros(len(sites), np.uint64)
    for i in range(len(index)):
        if slot[i] >= index.shape[1]:
            continue
        ref = sites[index[i, slot[i]]]
        z = token(ref)
        keys = exchanges(ref, len(z))
        for j in range(index.shape[1]):
            if not same[i, j]:
                continue
            k = index[i, j]
            if not sizes[k]:
                w = token(sites[k])
                cache[k, : len(w)] = w
                sizes[k] = len(w)
                signatures[k] = signature(sites[k], len(w))
            close[i, j] = overlap(z, cache[k, : sizes[k]]) >= 0.60
            loc = np.searchsorted(keys, signatures[k])
            bridge[i, j] = loc < len(keys) and keys[loc] == signatures[k]
    return close, bridge


def discriminate(m, slot, rows, values, sites, index):
    live = np.arange(len(slot))
    at = np.minimum(slot, m.sid.shape[1] - 1)
    same = (m.sid >= 0) & (m.groups == m.groups[live, at, None]) & (slot[:, None] < m.sid.shape[1])
    same[live, at] = False
    close, bridge = pairs(index, sites, same, slot)
    differences = {k: z[live, at, None] - z for k, z in values.items()}
    small = np.abs(differences["scalar"]) <= 2
    result = {}
    for name, mask in dict(
        all=same, close=close, ambiguous=same & small, close_ambiguous=close & small, bridge=bridge
    ).items():
        n = mask.sum(1)
        use = n > 0
        p = (
            {
                k: float((((d > 0) + 0.5 * (d == 0)) * mask).sum(1)[use].__truediv__(n[use]).mean())
                for k, d in differences.items()
            }
            if use.any()
            else {}
        )
        result[name] = dict(
            owners=int(use.sum()),
            pairs=int(n.sum()),
            accuracy=p,
            rr={k: float(v["rr"][use].mean()) for k, v in rows.items()} if use.any() else {},
        )
    return result


def run(role, pin):
    doc = json.loads(checked(ROOT / "prices.json", pin).read_bytes())
    require(
        doc["held"] == issue.fit.PINS["held"] and doc["program"] == digest(issue.__file__),
        "wrong score ancestry",
    )
    cols, binding = issue.fit.read("held")
    require(
        binding["price"] == reference.PIN and binding["owners"] == doc["owners"], "changed exposure menus"
    )
    with np.load(checked(ROOT / "prices.npz", doc["scores"]), allow_pickle=False) as f:
        values = {k: f[f"{role}_{k}"] for k in issue.ARMS}
    require(np.array_equal(values["scalar"], cols[f"{role}_score"]), "changed baseline order")
    m = SimpleNamespace(**{k: cols[f"{role}_{k}"] for k in ("sid", "groups", "positions")})
    labels, _, _ = reference.attach(role, doc["owners"][role])
    slot = observed_transfer_grade.target_slots(m, labels)
    rows = common.outcomes(values, m, slot)
    losses = observed_path_mass_grade.costs(m, values, slot, rows)
    require(
        all(np.allclose(f, losses["scalar"][1], rtol=0, atol=1e-10) for _, f in losses.values()),
        "changed composition",
    )
    rr = {k: v["rr"] for k, v in rows.items()}
    cells = reference.report.previous.baseline.strata(labels)
    if role == "history":
        cells.update(
            {
                k: labels.cells[k]
                for k in ("np250", "np_lowlit", "np_highlit", "heavy550_notwin", "pub", "e180", "c3")
            }
        )
        full = system_grade.intervals(labels.family, cells, rr, PAIRS, draws=8192)
        points = full["scores"]["exact"]
        primary = full["contrasts"]["both - scalar"]["exact"]
    else:
        points, intervals = common.intervals(role, labels.family, labels.cells, rr, PAIRS)
        primary = intervals["both - scalar"]
        full = dict(scores=points, contrasts=intervals)
        extra = {}
        for key in ("enveda-np-examples", "enveda-180", "tims", "oxygen_rich"):
            if key not in cells:
                continue
            selected = cells[key]
            matrix = np.column_stack([rr[a] - rr[b] for a, b in PAIRS])[selected]
            ci, bands = round_grade.intervals(labels.family[selected], matrix[..., None], draws=8192)
            extra[key] = {
                f"{a} - {b}": dict(
                    delta=matrix[:, j].mean(), ci95=ci[j, 0].tolist(), simultaneous95=bands[j, 0].tolist()
                )
                for j, (a, b) in enumerate(PAIRS)
            }
        full["strata"] = extra
    old = json.loads(checked(reference.ROOT / role / "report.json", PRIOR[role]).read_bytes())
    require(abs(points["scalar"] - old["prices"]["balanced.D.scalar"]) < 1e-12, "wrong 40569/70 control")
    indices = np.searchsorted(cols["sid"], m.sid)
    require(np.array_equal(cols["sid"][indices], m.sid), "uncovered drawing")
    return dict(
        points=points,
        primary=primary,
        intervals=full,
        nll=observed_objective_grade.intervals(labels.family, rows["scalar"]["match"], losses, PAIRS),
        strata={
            k: {name: reference.report.profile(row, losses[name], mask) for name, row in rows.items()}
            for k, mask in cells.items()
        },
        pairwise=discriminate(m, slot, rows, values, cols["sites"], indices),
        input=pin,
        owners=doc["owners"][role],
        family=sha(labels.family),
        truth=sha(labels.truth_key),
        grader=digest(__file__),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run(args.role, args.pin)
        report.update(scope=scope.report(), process=usage.process())
        path = ROOT / f"{args.role}.json"
        with path.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
        print(digest(path), report["primary"], report["points"], report["scope"], report["process"])
