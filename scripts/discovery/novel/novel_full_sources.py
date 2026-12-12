"""Activate one signed, skeleton-distinct donor set per measured query and prior."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import novel_sources as law
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_full_market as market
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_full_sources_20261212")
PIN = "44fbb9702da518e1ae8c36b3d5558f908cdacfc9b522aa67ded068388d308d0a"
paired = market.paired
base = market.base
grid = base.grid
K = 512
ROLES = grid.ROLES
FIELDS = ("score", "address", "native")


def binding(role):
    require(role in ROLES, "unknown proposal population")
    omit = None
    if role == "fit":
        from scripts.discovery import novel_full_omit

        omit = novel_full_omit.binding()
    return dict(
        role=role,
        depth=K,
        arms=list(base.ARMS),
        nomination=market.binding(),
        inventory=PIN,
        reducer=io.digest(law.__file__),
        issuer=io.digest(__file__),
        skeleton=catalogue.PINS["skel"],
        reservation=omit,
        allow_promotion=False,
        oracle_inventory=False,
    )


def merge():
    doc, h = grid.load(base.context.LAYOUT)
    _, a = base.context.load(base.CONTEXT)
    plan = doc["reports"]
    expected = doc["estimates"]
    subset = (h["profile"], *paired.windows(h))
    price, book = market.load(PIN)
    require(np.array_equal(book["tiles"], subset[-1]), "wrong production windows")
    edges = price["padded"]
    for step, blocks in enumerate(subset[:2]):
        if step:
            info, sample = paired.load(market.PIN)
            edges += info["timing"]["checked"]
        else:
            info, sample = base.load(paired.PROFILE, True)
            edges += info["timing"]["padded"]
        require(
            info["routing"] == price["routing"] and np.array_equal(sample["tiles"], blocks), "changed control"
        )
        law.merge_in_place(*[book[k] for k in FIELDS], *[sample[k] for k in FIELDS])
        del sample
    joined = np.sort(np.concatenate(subset))
    require(
        edges == expected["padded"]
        and np.array_equal(joined, np.flatnonzero(h["counts"][:, 0]))
        and np.array_equal(book["address"] >= 0, np.isfinite(book["score"])),
        "incomplete union",
    )
    return plan, h["off"], a, book


def nominations(name, stage, raw, table, compact, price, labels, skel):
    require(
        price["address"].shape == price["native"].shape == price["score"].shape
        and price["score"].shape[:2] == (2, len(table["source"])),
        "unaligned parent axes",
    )
    g, slots, skeleton = law.locate(compact, raw.off, price["address"], skel)
    score, native = price["score"], price["native"]
    require(
        np.all(score[:, :, 1:] <= score[:, :, :-1]) and np.all(np.isfinite(native)), "wrong candidate order"
    )
    if labels is not None:
        from scripts.discovery import novel_full_omit

        deny, fields, report = novel_full_omit.omit(labels, table, slots, skeleton, g)
    else:
        deny, fields, report = np.zeros_like(slots, bool), {}, {}
    rank, cut, short = law.ordered(score, skeleton, deny, K)
    arm, u, j = np.nonzero(rank >= 0)
    sid = slots[arm, u, j]
    require(not np.isin(sid, table["banned"]).any() and not deny[arm, u, j].any(), "excluded donor")
    key = u * int(raw.off[-1]) + sid
    codes, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    require(
        np.array_equal(codes[inverse], key) and len(np.unique(arm * len(codes) + inverse)) == len(key),
        "duplicated origin",
    )
    ranks = np.full((len(codes), 2), -1, np.int16)
    ranks[inverse, arm] = rank[arm, u, j]
    values = native[arm, u, j]
    require(np.array_equal(values[first][inverse], values), "inconsistent Structure prices")
    groups = g[arm, u, j][first]
    start, pos, back = law.expand(table["eq_off"], table["parent"], u[first], groups)
    target = table["branch"][pos]
    shift = table["shift"][pos].astype(np.int16)
    evidence = np.column_stack((table["evidence"], stage.astype(np.float32)))[target]
    primary = np.maximum.reduceat(evidence, start[:-1], axis=0) + values[first, None]
    require(np.array_equal(primary[inverse, arm], score[arm, u, j]), "missing maximum-evidence shift")
    row = u[first][back]
    donors = sid[first][back]
    cost = values[first][back]
    placement = ranks[back]
    keep = (cost[:, None] + evidence >= cut[:, row].T) & (placement >= 0)
    require(
        np.array_equal(np.logical_or.reduceat(keep, start[:-1], axis=0), ranks >= 0)
        and np.array_equal(
            table["formula"][target],
            raw.formula[groups[back]].astype(np.int16) + grid.origin.kernel.DELTA[shift],
        ),
        "changed physical proposal",
    )
    if len(shift) > 1:
        order = np.lexsort((shift, back))
        require(np.all((np.diff(back[order]) != 0) | (np.diff(shift[order]) != 0)), "repeated displacement")
    payload = dict(
        owner=table["source"][row],
        sid=donors,
        group=groups[back],
        shift=shift,
        rank=placement,
        native=cost,
        evidence=evidence,
        eligible=keep,
        target=target,
        formula=table["formula"],
        who=table["source"],
        identities=table["owners"],
        width=table["width"][groups[back]],
        cut=cut.T,
        short=short.T,
        degree=np.bincount(table["branch"], minlength=len(table["formula"])).astype(np.int16),
        **fields,
    )
    report.update(
        name=name,
        who=len(table["source"]),
        n=len(row),
        origins=len(codes),
        distinct=int(len(np.unique(donors))),
        formula=len(table["formula"]),
        armed=(ranks >= 0).sum(0).tolist(),
        eligible=keep.sum(0).tolist(),
        union=int(keep.any(1).sum()),
        shortfall=short.sum(1).tolist(),
        active=(rank >= 0).any(2).sum(1).tolist(),
        shift_count=np.bincount(shift, minlength=grid.origin.D).tolist(),
    )
    return payload, report


def publish(role, plan, raw, compact, a, book, skel):
    start = perf_counter()
    if role == "fit":
        from scripts.discovery import novel_full_omit

        labels = novel_full_omit.credentials()
        stages = ("profile", "fit")
    else:
        labels = None
        stages = (role,)
    results = []
    reports = []
    total = 0
    for name in stages:
        s = plan[name]
        sl = slice(s["start"], s["start"] + s["n"])
        _, h = grid.origin.load(grid.INPUTS[name], role, name)
        require(io.sha(h["owners"]) == s["owners"], "owner binding mismatch")
        price = {k: book[k][:, sl] for k in FIELDS}
        part, report = nominations(name, a[name], raw, h, compact, price, labels, skel)
        del h
        part["target"] += total
        total += report["formula"]
        results.append(part)
        reports.append(report)
    path = ROOT / f"{role}.npz"
    with TemporaryDirectory(dir=ROOT) as tmp:
        candidate = Path(tmp) / path.name
        with candidate.open("xb") as stream:
            np.savez(stream, **{k: np.concatenate([r[k] for r in results]) for k in results[0]})
        require(not path.exists(), "already issued")
        candidate.rename(path)
    return dict(binding=binding(role), sha=io.digest(path), report=reports, seconds=perf_counter() - start)


def load(pin, role="fit"):
    receipt = read_receipt(ROOT / f"{role}.json", pin)
    require(receipt["binding"] == binding(role), "different donor policy")
    with np.load(checked(ROOT / f"{role}.npz", receipt["sha"]), allow_pickle=False) as f:
        return receipt, dict(f)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        started = perf_counter()
        plan, compact, a, book = merge()
        raw = grid.origin.prior.observed_search.catalogue()
        skel = catalogue._read("skel")
        print("merged", perf_counter() - started, flush=True)
        for role in ROLES:
            record = publish(role, plan, raw, compact, a, book, skel)
            record.update(scope=scope.report(), process=usage.process())
            print(
                role,
                [{k: v for k, v in r.items() if k != "shift_count"} for r in record["report"]],
                flush=True,
            )
            io.stamp(ROOT / f"{role}.json", record)
    print(scope.report(), usage.process())
