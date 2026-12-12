"""Retain measured precursor equations through fixed distinct-skeleton cutoffs on blind queries."""

from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from casmi.inverse import convergent as kernel
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_graphs as graph
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_convergence_20261212")
selection = graph.selection
law = graph.parent
WIDTH = 512
EXTRA = 256


def binding():
    return dict(
        parent=selection.PIN,
        previous=graph.PIN,
        source=selection.inputs.binding(),
        skeleton=catalogue.PINS["skel"],
        law=io.digest(kernel.__file__),
        operator=io.digest(__file__),
        budget=[WIDTH, EXTRA],
        allow_promotion=False,
        oracle_inventory=False,
    )


def pick(n, rows, prices, skel, flags):
    width = np.diff(rows["off"])[rows["parent"]]
    ptr = np.r_[0, width.cumsum()]
    owner = np.searchsorted(rows["owner"], np.arange(n + 1))
    require(len(prices) == ptr[-1], "price tape axis")
    addresses = rows["sid"]
    skeleton = skel[addresses]
    natural = (flags[addresses] & (isomers.COCONUT | isomers.LOTUS)) != 0
    counts = np.zeros(n, np.int32)
    result = []
    for i, (a, b) in enumerate(zip(owner[:-1], owner[1:], strict=True)):
        if a == b:
            continue
        offset = ptr[a]
        group = rows["parent"][a:b]
        idx = np.arange(ptr[b] - offset) + np.repeat(rows["off"][group] - ptr[a:b] + offset, width[a:b])
        evidence = np.repeat(rows["evidence"][a:b], width[a:b])
        price = prices[offset : ptr[b]]
        selected, breakpoint = kernel.choose(price + evidence, skeleton[idx], natural[idx], WIDTH, EXTRA)
        route = np.searchsorted(ptr[1:], offset + selected, side="right")
        code = kernel.physical(addresses[idx[selected]], rows["shift"][route], len(law.SHIFT))
        tier = np.arange(len(code)) >= breakpoint
        counts[i] = len(code)
        result.append((code, price[selected], evidence[selected], tier))
    return counts, tuple(np.concatenate(v) for v in zip(*result, strict=True))


def run():
    start = perf_counter()
    meta, inputs, prices = selection.prices.load(selection.PIN)
    prior, previous = selection.load(graph.PIN)
    require(meta["roles"] == prior["roles"], "changed narrow control")
    _, flags = selection.inputs.public()
    skel = catalogue._read("skel")
    ready = perf_counter()
    first = 0
    sizes = []
    all_choices = []
    for role in selection.inputs.supply.ROLES:
        doc = meta["roles"][role]
        last = first + doc["cost"]
        counts, choices = pick(doc["n"], inputs[role], prices[first:last], skel, flags)
        sizes.append(counts)
        all_choices.append(choices)
        first = last
        print(role, "chosen", counts.sum(), "active", (counts > 0).sum(), perf_counter() - ready, flush=True)
    key, score, evidence, tier = (np.concatenate(v) for v in zip(*all_choices, strict=True))
    sizes = np.concatenate(sizes)
    codes, eq = np.unique(key, return_inverse=True)
    sid, shift = np.divmod(codes, len(law.SHIFT))
    old = previous["block"][:-1]
    order = kernel.physical(previous["sid"][old], previous["shift"][old], len(law.SHIFT))
    reused = kernel.reuse(codes, order)
    request = np.repeat(np.arange(len(sizes)), sizes)
    full = request * len(codes) + eq
    require(
        len(np.unique(full)) == len(full) == len(key)
        and (skel[sid] > 0).all()
        and len(sizes) == sum(x["n"] for x in meta["roles"].values()),
        "duplicate request or unverified graph",
    )
    table = dict(
        ptr=np.r_[0, sizes.cumsum()],
        eq=eq.ravel().astype(np.int32),
        score=score,
        evidence=evidence,
        tier=tier,
        sid=sid.astype(np.int32),
        shift=shift.astype(np.int16),
        reused=reused,
        skeleton=skel[sid],
    )
    path = ROOT / "requests.npz"
    with path.open("xb") as f:
        np.savez(f, **table)
    return dict(
        binding=binding(),
        roles=meta["roles"],
        sha=io.digest(path),
        n=len(sizes),
        active=int((sizes > 0).sum()),
        chosen=len(key),
        additional=int(tier.sum()),
        equations=len(codes),
        parents=len(np.unique(sid)),
        reused=int((reused >= 0).sum()),
        size=np.percentile(sizes, [0, 50, 95, 99, 100]).tolist(),
        load_s=ready - start,
        choose_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "requests.json", pin)
    require(doc["binding"] == binding(), "wrong selection contract")
    with np.load(checked(ROOT / "requests.npz", doc["sha"]), allow_pickle=False) as f:
        rows = dict(f)
    require(
        len(rows["eq"]) == doc["chosen"] == rows["ptr"][-1] and len(rows["sid"]) == doc["equations"],
        "unknown equation order",
    )
    return doc, rows


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k not in ("roles", "binding")})
    io.stamp(ROOT / "requests.json", result)
