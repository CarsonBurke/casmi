"""Prove composition-level proposal closure before changing the live inverse state."""

from __future__ import annotations

from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_portable_assets as assets
from scripts.discovery import analog_memory_portable_plan as op
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_writer_query as query
from scripts.discovery.observed_bundle import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = assets.ROOT
ASSET = "a5b92d04c7edc38a910f7e21e265df4e1e240b51201f282f33c1c803880c83fd"
OLD = "bd5662881cfb41b5f3a676e6e08dcaa24355b3e2e6c8f6835045cc0b90c3dfcf"
QUERY = "da2975b24beb9bee024639ddee2461e3ff37469aaf4940a932c74dd338c6d07e"
operator = assets.operator
search = op.search


def binding():
    return dict(
        vocab=ASSET,
        query=QUERY,
        original=OLD,
        code=io.digest(__file__),
        modules={
            m.__name__: io.digest(m.__file__)
            for m in (op, op.bank, op.completion_raw, search, search.completion_search)
        },
        roles=list(query.DEV),
        may_submit=False,
    )


def verify():
    start = perf_counter()
    exposures = [operator.supply.raw(k) for k in query.DEV]
    _, proof = query.load(QUERY)
    require(
        all(
            io.sha(x.ids) == proof["reports"][role]["owners"]
            for x, role in zip(exposures, query.DEV, strict=True)
        ),
        "different raw owner order",
    )
    lex = op.bank.fragments(assets.ASSET, ASSET)
    grid = operator.supply.observed_search.catalogue()
    menu, report = operator.load(OLD)
    ready = perf_counter()
    p = op.plan(lex, grid, exposures)
    print("sparse", p.ptr[-1], len(p.matches), float(p.ptr[-1] / (p.begin[-1] * len(lex.source))), flush=True)
    require(
        all(np.array_equal(getattr(p, k), menu[k]) for k in ("owner", "route", "group", "groups", "budget")),
        "different completion cone",
    )
    planned = perf_counter()
    # Authenticate every composition count and local route support using old actions, no outcomes.
    size = 0
    zeros = np.zeros(len(lex.source), np.float32)
    for j, u in enumerate(p.request):
        options = p.matches[slice(*p.start[u : u + 2])]
        z, n = search.completion_search.partition(
            options, lex.ptr, lex.order, lex.source, lex.freq, zeros, lex.n_sources
        )
        require(z == n == menu["counts"][j], "missing feasible equation")
        size += n
    require(size == report["actions"], "wrong action support")
    counted = perf_counter()
    # Retired dense cap scratch is not a source of inference evidence. Include tied
    # log frequencies and a wide dynamic range with deterministic physical order.
    caps = np.stack([np.log(lex.freq), np.sin(np.arange(len(lex.freq))) * 13.0]).astype(np.float32)
    sample = np.unique(
        np.r_[np.linspace(0, len(p.owner) - 1, 240, dtype=int), np.argsort(menu["counts"])[-16:]]
    )
    original = (lex.formula, lex.ptr, lex.order)
    expected = operator.graphs.wide.pairs(original, grid.formula[p.group[sample]].astype(np.int32))
    shadow = np.full(len(lex.source), np.nan, np.float32)
    eqs = 0
    for j, rows in zip(sample, expected, strict=True):
        r = p.request[j]
        owner = p.owner[j]
        options = p.matches[slice(*p.start[r : r + 2])]
        matches = np.asarray(rows, np.int64).reshape(-1, 2)
        require(np.array_equal(options, matches), "different composition pair order")
        adr = p.addresses[slice(*p.ptr[owner : owner + 2])]
        shadow[adr] = caps[owner % 2, adr]
        actual = search.prefix(lex, options, shadow, p.budget[j])
        shadow[adr] = np.nan
        base = operator.private(
            (matches, lex.ptr, lex.order, lex.source, lex.freq), caps[owner % 2], p.budget[j], lex.n_sources
        )
        require(
            all(np.array_equal(x, y) for x, y in zip(actual, base, strict=True)),
            "different selected pair or prior",
        )
        eqs += len(actual[0])
    target = ROOT / "plan.npz"
    with target.open("xb") as f:
        np.savez(f, **vars(p))
    return dict(
        binding=binding(),
        sha=io.digest(target),
        planned=len(p.owner),
        actions=int(size),
        sample=len(sample),
        measured=eqs,
        checked=len(p.groups),
        addresses=len(p.addresses),
        matches=len(p.matches),
        init_s=ready - start,
        plan_s=planned - ready,
        count_s=counted - planned,
        check_s=perf_counter() - counted,
    )


def load(pin):
    doc = read_receipt(ROOT / "plan.json", pin)
    require(doc["binding"] == binding(), "changed completion planner")
    with np.load(checked(ROOT / "plan.npz", doc["sha"]), allow_pickle=False) as x:
        return SimpleNamespace(**dict(x)), doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = verify()
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc)
    io.stamp(ROOT / "plan.json", doc)
