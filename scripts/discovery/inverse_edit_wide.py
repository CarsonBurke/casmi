"""Recover the full authenticated calibrated FIT donor prefix before skeleton truncation."""

from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import inverse_edit_phase as phase
from scripts.discovery import novel_full_omit as omit
from scripts.discovery.refit_model_data import digest, require

g = phase.g
issue = phase.study.issue
s = issue.s
market = g.donors.offers
ROOT = Path("data/tmp/discovery_inverse_edit_wide_20261212")


def recipe():
    return dict(
        grade=phase.GRADE, inventory=market.binding("fit"), source=digest(__file__), authority=s.SCOPE
    )


def expand(table, prior, compact, grid, skel, auth, price):
    address, score, native = (price[k] for k in ("address", "score", "native"))
    group, sid, skeleton = market.law.locate(compact, grid.off, address, skel)
    deny, fields, stats = omit.omit(auth, table, sid, skeleton, group)
    rank, _, _ = market.law.ordered(score, skeleton, deny, address.shape[-1])
    u, j = np.nonzero(rank[0] >= 0)
    key = u.astype(np.int64) * int(grid.off[-1]) + sid[0, u, j]
    order = np.argsort(key)
    u, j = u[order], j[order]
    group = group[0, u, j]
    st, pos, back = market.law.expand(table["eq_off"], table["parent"], u, group)
    target = table["branch"][pos]
    shift = table["shift"][pos]
    evidence = prior.astype(np.float32)[target]
    identity = native[0, u, j]
    require(
        np.array_equal(identity + np.maximum.reduceat(evidence, st[:-1]), score[0, u, j]), "changed price"
    )
    require(not np.isin(sid[0, u, j], table["banned"]).any(), "excluded")
    require(
        np.array_equal(
            table["formula"][target], grid.formula[group[back]].astype(np.int16) + s.local_parent.DELTA[shift]
        ),
        "unphysical displacement",
    )
    live = identity[back] + evidence >= score[0, u[back], -1]
    local = back[live]
    require(np.logical_or.reduceat(live, st[:-1]).all(), "lost donor")
    return dict(
        ordinal=u[local].astype(np.int32),
        shift=shift[live].astype(np.int16),
        sid=sid[0, u, j][local],
        rank=rank[0, u, j][local],
        logical=address[0, u, j][local],
        native=identity[local],
        evidence=evidence[live],
        who=table["source"],
        **fields,
    ), stats


def roster():
    plan, compact, stage, book = market.merge()
    grid = s.observed_search.catalogue()
    skel = market.catalogue._read("skel")
    auth = omit.credentials()
    parts = []
    for name in ("profile", "fit"):
        p = plan[name]
        section = slice(p["start"], p["start"] + p["n"])
        _, table = market.grid.origin.load(market.grid.INPUTS[name], "fit", name)
        require(g.io.sha(table["owners"]) == p["owners"], "owner binding")
        price = {k: book[k][1:, section] for k in market.FIELDS}
        part, stats = expand(table, stage[name], compact, grid, skel, auth, price)
        part["ordinal"] += sum(len(x["who"]) for x in parts)
        print(name, len(part["sid"]), stats, flush=True)
        parts.append(part)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def joins(x, h):
    for k in ("who", "fold", "side"):
        require(np.array_equal(x[k], h[k]), "changed owner role")

    def code(owner, sid, shift):
        return (owner.astype(np.int64) * 100_000_000 + sid) * s.D + shift

    old = np.flatnonzero(h["rank"][:, 1] >= 0)
    known = code(h["owner"][old], h["sid"][old], h["shift"][old])
    order = np.argsort(known)
    known = known[order]
    old = old[order]
    link = np.full(len(x["sid"]), -1, np.int32)
    for start in range(0, len(link), 250000):
        seg = slice(start, start + 250000)
        keys = code(x["who"][x["ordinal"][seg]], x["sid"][seg], x["shift"][seg])
        ix = np.minimum(np.searchsorted(known, keys), len(known) - 1)
        link[seg] = np.where(known[ix] == keys, old[ix], -1)
    current = link >= 0
    ref = link[current]
    require(
        np.array_equal(x["rank"][current], h["rank"][ref, 1])
        and np.array_equal(x["native"][current], h["native"][ref])
        and np.array_equal(x["evidence"][current], h["evidence"][ref, 1])
        and np.array_equal(np.sort(ref[h["eligible"][ref, 1]]), np.flatnonzero(h["eligible"][:, 1])),
        "original prefix drift",
    )
    return link


def run():
    x = roster()
    _, h = market.load(s.OFFERS, role="fit")
    x["link"] = joins(x, h)
    old, _ = issue.source.axis()
    first = np.argsort(x["who"])
    require(np.array_equal(x["who"][first], old["first"]), "owner routing")
    inverse = np.empty_like(first, dtype=np.int32)
    inverse[first] = np.arange(len(first))
    fresh = x["link"] < 0
    logical = np.unique(x["logical"][fresh])
    missing = np.setdiff1d(logical, old["logical"], assume_unique=True)
    keys = np.unique(inverse[x["ordinal"][fresh]] * s.D + x["shift"][fresh])
    index = s.stream.source()
    windows = s.stream.windows(index, missing)
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "wide.npz"
    with path.open("xb") as f:
        np.savez(f, **x, missing=missing, keys=keys)
    path.chmod(0o444)
    return dict(
        binding=recipe(),
        rows=len(fresh),
        new=int(fresh.sum()),
        logical=len(logical),
        missing=len(missing),
        keys=len(keys),
        new_keys=len(np.setdiff1d(keys, old["keys"])),
        blocks=len(windows),
        compressed=sum(int(index.off[i + 1] - index.off[i]) for i, _, _ in windows),
        file=digest(path),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in report.items() if k != "binding"})
    print(s.shared.save(report, ROOT / "wide.json"))
