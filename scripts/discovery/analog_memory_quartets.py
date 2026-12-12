"""Price disjoint evidence on measured 39914 writer candidates and catalogue exposures."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logit, logsumexp
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import analog_memory_quartets as law
from casmi.inverse import convergent_rank, local_parent
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_physical_order as order
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_analog_raw_20261212/quartets")
ORDER = "53f0170fd66854e99b9afd960490dd87721ba6e1bb3af3f478bbd0bc456dd56d"
ranking = order.projection.rank
ARMS = ("joint", "quartet", "raw", "free", "outside", "conditional", "exchangeable")
PAIR = ranking.ARMS.index("pair")
PRESERVE = order.ARMS.index("preserve")
CONTROL = order.ARMS.index("pair")


def binding():
    return dict(
        ordering=ORDER,
        source=order.binding(),
        ranking=order.projection.PIN,
        producer=io.digest(__file__),
        references={
            m.__name__: io.digest(m.__file__)
            for m in (law, convergent_rank, local_parent, order.policy, order.catalogue)
        },
        formula={k: order.catalogue.PINS[k] for k in ("group_formula", "group_off")},
        arms=list(ARMS),
        promotion=False,
    )


def formula_groups(candidates, source, order_index, selected, slots, assigned, projection):
    """Read one certified parent equation per active product, keeping every element."""
    links = candidates["path"][order_index[selected]]
    request = candidates["request"][links]
    eq = source["eq"][request]
    index, table = map(order.catalogue._read, ("group_off", "group_formula"))
    old = np.searchsorted(index, source["sid"][eq], side="right") - 1
    formula = table[old].astype(np.int16) + local_parent.DELTA[source["shift"][eq]]
    require((formula >= 0).all(), "invalid parent equation")
    # Independent check against groups measured on the actual unmasked
    # physical slots, including compositions absent from the catalogue.
    projection_doc = read_receipt(order.ROOT / "inputs.json", projection)
    extended = np.load(checked(order.ROOT / "extension.npy", projection_doc["extension"]), allow_pickle=False)
    at = np.full(len(order_index), -1, np.int32)
    live = slots >= 0
    at[slots[live]] = assigned[live]
    group = at[selected]
    known = (group >= 0) & (group < len(table))
    new = group >= len(table)
    require(
        np.array_equal(formula[known], table[group[known]])
        and np.array_equal(formula[new], extended[group[new] - len(table)]),
        "measured formula changed",
    )
    code = np.ascontiguousarray(formula).view(np.dtype((np.void, formula.strides[0])))
    result = np.full(len(order_index), -1, np.int32)
    result[selected] = np.unique(code, return_inverse=True)[1].ravel()
    return result


def panels(data):
    return [
        {k.removeprefix(role + "_"): v for k, v in data.items() if k.startswith(role + "_")}
        for role in order.ROLES
    ]


def corroboration(rows, data, projection):
    _, graph = ranking.encode.support.load(ranking.encode.verify.PIN)
    _, source = ranking.scan.source.load(ranking.scan.PIN)
    count = graph["counts"][:, -1]
    ptr, key, mass, _ = convergent_rank.representatives(
        graph["path"],
        graph["request"],
        source["eq"],
        source["skeleton"],
        source["score"],
        source["sid"],
        graph["legal"],
        count,
    )
    index = rows["order"]
    pair = np.empty_like(rows["pair"])
    pair[index] = rows["pair"]
    require(
        np.array_equal(rows["support"], np.maximum(1, count[index]))
        and np.allclose(mass, graph["opportunity"][:, -1], atol=1e-8, rtol=1e-6),
        "changed support axis",
    )
    four, six = law.disjoint(ptr, key, len(source["eq"]), count, pair)
    raw = law.gains(rows["power"], rows["pair"], four[index], six[index])
    selected = np.flatnonzero((raw > 0).any(0))
    slots, groups = (np.vstack([h[name] for h in data]) for name in ("slots", "groups"))
    formula = formula_groups(graph, source, index, selected, slots, groups, projection)
    # Original nonfinite class before any emission denials identifies the
    # graph-verified, authorized catalogue products among all proposals.
    listed = ~np.isfinite(rows["scores"][PAIR])
    adjusted = law.conditioned(raw, rows["ptr"], listed, formula)
    active = np.flatnonzero(raw[0] > 0)
    diagnostics = dict(
        pairs=len(key),
        order4=int(np.count_nonzero(four)),
        order6=int(np.count_nonzero(six)),
        listed=int(listed[active].sum()),
        reference_reductions=int(((adjusted[0] < raw[0]) & ~listed).sum()),
        maximum=adjusted.max(1).tolist(),
    )
    return raw, adjusted, diagnostics, dict(position=active, four=four[index[active]], six=six[index[active]])


def competition(h, delta, price, z, raw, adjusted):
    prior, db = h["prior"], h["db"]
    slots = h["slots"]
    valid = slots >= 0
    before = np.full(slots.shape, -np.inf)
    q, j = np.nonzero(valid)
    before[q, j] = price[slots[q, j]] - z[q] + logit(order.PRIORS[0])
    _, free, preserve = order.policy.compete(prior, db, before[None], delta, h["alias"])
    require(
        np.allclose(free[0], h["logits"][CONTROL], atol=1e-10, rtol=0)
        and np.allclose(preserve[0], h["logits"][PRESERVE], atol=1e-10, rtol=0),
        "inconsistent catalogue odds",
    )
    # Human-readable criterion: an existing catalogue candidate competes
    # on the same formula. Empty inventories must retain unknown branches.
    width = np.int64(max(h["db_groups"].max(), h["groups"].max(), 0)) + 1
    row = np.arange(len(slots), dtype=np.int64)[:, None]
    table = (row * width + h["db_groups"])[np.isfinite(db)]
    eligible = valid & np.isin(row * width + h["groups"], table, kind="sort")
    gain = np.where(eligible, adjusted[:, slots], 0)
    unconditional = np.where(valid, adjusted[0, slots], 0)
    unreferenced = np.where(eligible, raw[0, slots], 0)
    standard = before + delta
    base = order.policy.unique_prices(standard[None], h["alias"])[0]
    masked = order.policy.unique_prices(
        standard[None] + np.stack((gain[0], gain[1], unreferenced, unconditional, gain[2])), h["alias"]
    )
    # Keep the exact 39914 free and preserved offsets. Reassigning a
    # winning alias alters the entry receiving that offset, never its size.
    live = np.isfinite(base).any(1)
    reference = base.argmax(1)
    owners = np.arange(len(slots))

    def offset(v):
        out = np.zeros(len(slots))
        i = owners[live]
        out[i] = v[i, reference[i]] - base[i, reference[i]]
        return out[:, None]

    a = offset(h["logits"][PRESERVE])
    b = offset(h["logits"][CONTROL])
    normalized = np.zeros_like(a)
    normalized[live, 0] = logsumexp(base[live], axis=1) - logsumexp(masked[0, live], axis=1)
    prices = np.stack(
        (
            masked[0] + a,
            masked[1] + a,
            masked[2] + a,
            masked[0] + b,
            masked[3] + a,
            masked[0] + a + normalized,
            masked[4] + a,
        )
    )
    require(
        not np.isnan(prices).any()
        and np.array_equal(
            np.isfinite(prices).sum(axis=2), np.broadcast_to(np.isfinite(base).sum(1), prices.shape[:2])
        )
        and not np.isfinite(prices[:, h["alias"] < 0]).any(),
        "invalid posterior support",
    )
    return prices, dict(
        rows=len(slots),
        active=int(valid.sum()),
        eligible=int(eligible.sum()),
        modified=int(((gain[0] > 0) & (h["alias"] >= 0)).sum()),
        outside=int(((unconditional > 0) & ~eligible & (h["alias"] >= 0)).sum()),
        assigned=int((gain[0] > 0).any(1).sum()),
        first=(prices.max(2) > db.max(1)).sum(1).tolist(),
        owner=io.sha(h["owners"]),
        alias=io.sha(h["alias"]),
    )


def issue():
    start = perf_counter()
    _, payload = order.load(ORDER)
    data = panels(payload)
    effects, info = order.shift.load(order.PIN)
    _, rows = ranking.load(order.projection.PIN)
    ready = perf_counter()
    raw, adjusted, report, arrays = corroboration(rows, data, info["binding"]["projection"])
    joins = perf_counter()
    price = rows["scores"][PAIR]
    partition = np.array(
        [logsumexp(price[a:b]) for a, b in zip(rows["ptr"][:-1], rows["ptr"][1:], strict=True)]
    )
    first = 0
    stats = {}
    for role, h in zip(order.ROLES, data, strict=True):
        last = first + len(h["slots"])
        require(
            info["reports"][role]["slots"] == io.sha(h["slots"])
            and info["reports"][role]["owners"] == io.sha(h["owners"]),
            "wrong physical measurements",
        )
        delta = effects[role][order.base.price.ARMS.index("independent")]
        prices, stats[role] = competition(h, delta, price, partition[first:last], raw, adjusted)
        baseline = np.broadcast_to(h["logits"][PRESERVE], prices.shape).copy()
        baseline[ARMS.index("free")] = h["logits"][CONTROL]
        # Keep sparse changes only. Untouched values use the signed prices
        # themselves to avoid double-storing large control matrices.
        altered = ~np.isclose(prices, baseline, atol=1e-12, rtol=0)
        arrays[role + "_address"] = np.flatnonzero(altered)
        arrays[role + "_values"] = prices[altered]
        first = last
    require(first + 1 == len(rows["ptr"]), "lost owner rows")
    path = ROOT / "prices.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        report=report,
        stats=stats,
        load_s=ready - start,
        join_s=joins - ready,
        price_s=perf_counter() - joins,
    )


def load(pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "changed structural prior")
    _, original = order.load(ORDER)
    outputs = {}
    with np.load(checked(ROOT / "prices.npz", doc["sha"]), allow_pickle=False) as f:
        for role, h in zip(order.ROLES, panels(original), strict=True):
            require(
                doc["stats"][role]["owner"] == io.sha(h["owners"])
                and doc["stats"][role]["alias"] == io.sha(h["alias"]),
                "different price positions",
            )
            z = np.broadcast_to(h["logits"][PRESERVE], (len(ARMS), *h["slots"].shape)).copy()
            z[ARMS.index("free")] = h["logits"][CONTROL]
            z.reshape(-1)[f[role + "_address"]] = f[role + "_values"]
            outputs[role] = z
    return original, outputs


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k != "binding"})
    io.stamp(ROOT / "receipt.json", doc)
