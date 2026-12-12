"""Uniform unused physical references per search inventory, without label access."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import (
    observed_issue_release,
    observed_search,
    rel_issue,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    trajectory_ladder_raw_path as path,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_trajectory_null_20261212")
PLAN = ROOT / "plan"
POLICIES = ("products", "ladder")
REFERENCE = "597bfe39530ba0cdd1bca86ad269f2c12b217f3e7385e9909b1a1ef6a9f5a70b"
MENU = "38bd00bbf2a537e629e6b81c24bb9559fc058148a5ffadf2b247df9f2b2e9fcb"
K = 16
WIDTH = 128


def binding():
    return dict(
        schema="casmi.discovery.trajectory-null.v1",
        policies=list(POLICIES),
        k=K,
        width=WIDTH,
        payment=REFERENCE,
        menu=MENU,
        source=path.binding(MENU),
        producer=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def key(owner, element):
    return np.int64(owner) * (1 << 32) + element


def groups(m):
    """Group all valid positions by owner and inventory in the physical order."""
    row, col = np.nonzero(m.sid >= 0)
    k = key(row, m.groups[row, col])
    order = np.argsort(k, kind="stable")
    k, row, col = k[order], row[order], col[order]
    first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    widths = np.diff(np.r_[first, len(row)])
    return row, col, first, widths


def priorities(g, start, size, banned, width):
    """The same ordering on a formula in every owner and policy.

    Consume enough of its permutation to cover any possible retained subset.
    Generate directly over visible positions and translate the holes.
    """
    left, right = np.searchsorted(banned, [start, start + size])
    omitted = banned[left:right]
    n = int(size - len(omitted))
    rng = np.random.default_rng([0x4341534D, 0x492D5252, int(g)])
    selected = rng.choice(n, size=min(n, width + K), replace=False)
    # Moving from the compact to the physical axis, the jth gap lies before
    # every ordinal at least omitted[j] - start - j.
    shift = np.searchsorted(omitted - start - np.arange(len(omitted)), selected, side="right")
    return (start + selected + shift).astype(np.int32), n


def draw(m, panel, cache):
    require(len(panel.ids) == len(m.sid) and m.sid.shape == m.groups.shape, "menu alignment")
    row, col, first, widths = groups(m)
    q = row[first]
    group = m.groups[q, col[first]]
    routes = panel.routes
    ordered = key(routes.owner, routes.group)
    requested = key(q, group)
    pos = np.searchsorted(ordered, requested)
    require(
        np.all(np.diff(ordered) > 0)
        and np.all(pos < len(ordered))
        and np.array_equal(ordered[pos], requested)
        and routes.active[pos].all(),
        "different physical owner, group or availability",
    )
    n = routes.visible[pos]
    retained = m.sid[row, col]
    sample = np.full((len(pos), K), -1, np.int32)
    for j, g in enumerate(group):
        p = pos[j]
        if g not in cache:
            cache[g] = priorities(g, routes.start[p], routes.size[p], panel.banned, m.sid.shape[1])
        order, visible = cache[g]
        own = retained[first[j] : first[j] + widths[j]]
        require(visible == n[j] and visible >= len(own), "changed available count")
        keep = order[~np.isin(order, own)][:K]
        require(len(keep) == min(K, visible - len(own)), "incomplete reference")
        sample[j, : len(keep)] = keep
    active = sample >= 0
    require(
        not np.isin(sample[active], panel.banned).any()
        and np.all(
            ~active
            | (
                (sample >= routes.start[pos, None])
                & (sample < (routes.start[pos] + routes.size[pos])[:, None])
            )
        ),
        "reference outside physical availability",
    )
    return dict(owner=q.astype(np.int32), group=group, n=n.astype(np.int32), sample=sample)


def pack(pairs, controls, n, width=WIDTH):
    """Build new rectangular subqueries and address both controls and fresh scores."""
    paid = key(np.arange(n)[:, None], controls)
    known = paid[controls >= 0]
    use = np.flatnonzero(controls >= 0)
    distinct, index = np.unique(known, return_index=True)
    original = use[index]
    at = np.searchsorted(distinct, pairs)
    safe = np.minimum(at, len(distinct) - 1)
    reuse = (at < len(distinct)) & (distinct[safe] == pairs)
    needed = pairs[~reuse]
    owner = needed >> 32
    first = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1]]) if len(needed) else np.empty(0, np.int64)
    anchor = owner[first]
    sentinel = paid[anchor, (controls[anchor] >= 0).argmax(1)]
    require(np.isin(sentinel, known).all(), "missing control")
    # Each owner gets one extra priced control alongside its unknown slots.
    rows = np.r_[owner, anchor]
    order = np.argsort(rows, kind="stable")
    counts = np.bincount(rows, minlength=n)
    start = counts.cumsum() - counts
    batches = (counts + width - 1) // width
    rank = np.arange(len(rows)) - start[rows[order]]
    pack_id = (batches.cumsum() - batches)[rows[order]] + rank // width
    out = np.full((int(batches.sum()), width), -1, np.int32)
    q = np.repeat(np.arange(n, dtype=np.int32), batches)
    out[pack_id, rank % width] = (np.r_[needed, sentinel][order] & 0xFFFFFFFF).astype(np.int32)
    address = np.empty(len(rows), np.int32)
    address[order] = pack_id * width + rank % width
    route = np.empty(len(pairs), np.int32)
    route[~reuse] = address[: len(needed)]
    # Negative pointers reference exact previously signed scores.
    route[reuse] = ~original[at[reuse]]
    check = address[len(needed) :]
    copied = original[np.searchsorted(distinct, sentinel)]
    require(
        np.array_equal(key(q[:, None], out).ravel()[route[~reuse]], needed)
        and np.array_equal(paid.ravel()[~route[reuse]], pairs[reuse])
        and np.array_equal(key(q[:, None], out).ravel()[check], paid.ravel()[copied]),
        "wrong owner or changed measured address",
    )
    return dict(sid=out, q=q, route=route, check=check, copied=copied.astype(np.int32))


def controls(role, menus):
    old, _ = path.rank.controls(role)
    return np.hstack([menus["products"].sid, menus["ladder"].sid, old["full"].sid])


def plan(role, menus):
    panel = observed_search.load(role, observed_issue_release.PINS[role][0])
    cache = {}
    draws = {p: draw(menus[p], panel, cache) for p in POLICIES}
    k = {p: key(v["owner"][:, None], v["sample"]) for p, v in draws.items()}
    pairs = np.unique(np.concatenate([m[draws[p]["sample"] >= 0] for p, m in k.items()]))
    fresh = pack(pairs, controls(role, menus), len(panel.ids))
    stats = dict(
        owners=data.sha(panel.ids),
        n=len(panel.ids),
        pairs=len(pairs),
        unseen=int((fresh["route"] >= 0).sum()),
        checks=len(fresh["check"]),
        packs=len(fresh["q"]),
        structures=len(np.unique(fresh["sid"])) - 1,
        branches={},
    )
    for p, v in draws.items():
        live = v["sample"] >= 0
        slot = np.full(v["sample"].shape, -1, np.int32)
        slot[live] = np.searchsorted(pairs, k[p][live])
        require(np.array_equal(pairs[slot[live]], k[p][live]), "lost a reference")
        stats["branches"][p] = dict(
            groups=len(slot),
            draws=int(live.sum()),
            no_extra=int((~live.any(1)).sum()),
            exact=int((np.sum(live, 1) + groups(menus[p])[-1] == v["n"]).sum()),
        )
        v["slot"] = slot
        for name, value in v.items():
            fresh[p + "_" + name] = value
    return fresh, stats


def load(pin):
    report = json.loads(rel_issue._read(PLAN / "receipt.json", pin, 1 << 20))
    require(
        PLAN.resolve() == PLAN.absolute()
        and report["binding"] == binding()
        and tuple(report["roles"]) == tuple(path.rank.ROLES),
        "different null selection",
    )
    result = {}
    for role, stats in report["roles"].items():
        file = PLAN / (role + ".npz")
        require(not file.is_symlink() and data.digest(file) == stats["sha256"], "changed sample")
        with np.load(file, allow_pickle=False) as a:
            result[role] = dict(a)
    return result, report


def main():
    require(not PLAN.exists() and not PLAN.is_symlink(), "already selected")
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "plan"
        stage.mkdir()
        proof = binding()
        menus, meta = path.rank.read(MENU)
        reports = {}
        for role, menu in menus.items():
            table, stats = plan(role, menu)
            require(stats["owners"] == meta["reports"][role]["owners"], "other owner roster")
            target = stage / (role + ".npz")
            np.savez(target, **table)
            reports[role] = dict(stats, sha256=data.digest(target), size=target.stat().st_size)
            print(role, reports[role], flush=True)
        require(proof == binding(), "changed sampling policy")
        report = dict(binding=proof, roles=reports, process=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(PLAN)
    print("frozen", data.digest(PLAN / "receipt.json"), report["process"], report["scope"])


if __name__ == "__main__":
    main()
