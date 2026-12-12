"""Freeze parent/delta choices and measured donor contacts before writing any graph."""

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_routes as analog
from scripts.discovery import analog_memory_sites_release as spectral
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_price as prices
from scripts.discovery import observed_search
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "c9cf510b31e87ec2e91ad634110919838a1f82bc80c1471a5b928280d5c21745"
ROOT = prices.ROOT
inputs = prices.bank.issue
parent = inputs.parent
BEAM = 16
EXTRA = 8


def binding():
    return dict(
        parents=PIN,
        law=inputs.binding(),
        spectrum=spectral.PINS,
        shifts=io.digest(analog.__file__),
        operator=io.digest(analog.kernel.__file__),
        controls=io.digest(prices.__file__),
        producer=io.digest(__file__),
        budget=[BEAM, EXTRA],
        allow_promotion=False,
        oracle_inventory=False,
    )


def top(values, candidates, k):
    """Select an exact prefix, with the existing physical order breaking score ties."""
    if len(candidates) > k:
        sub = values[candidates]
        edge = np.partition(sub, -k)[-k]
        candidates = candidates[sub >= edge]
    return candidates[np.argsort(-values[candidates], kind="stable")[:k]]


def choices(raw, table, score, flags):
    """K global equations and K more constrained to a natural-product parent."""
    off = table["off"]
    groups = table["parent"]
    width = np.diff(off)[groups]
    ptr = np.r_[0, width.cumsum()]
    owner = np.searchsorted(table["owner"], np.arange(len(raw) + 1))
    out = []
    for a, b in zip(owner[:-1], owner[1:], strict=True):
        if a == b:
            continue
        measure = np.repeat(table["evidence"][a:b], width[a:b])
        value = score[ptr[a] : ptr[b]] + measure
        # Native addresses are kept even if a parent admits multiple different equations.
        sl = np.arange(len(value))
        position = sl + np.repeat(off[groups[a:b]] - ptr[a:b] + ptr[a], width[a:b])
        primary = top(value, sl, BEAM)
        eligible = (flags[table["sid"][position]] & (isomers.COCONUT | isomers.LOTUS)) != 0
        eligible[primary] = False
        extra = top(value, np.flatnonzero(eligible), EXTRA)
        take = np.r_[primary, extra]
        out.append((position[take], ptr[a] + take, np.arange(len(take))))
    pos, loc, rank = (np.concatenate(z) for z in zip(*out, strict=True))
    request = np.searchsorted(ptr[1:], loc, side="right")
    require(
        len(score) == int(ptr[-1])
        and np.array_equal(pos, off[groups[request]] + loc - ptr[request])
        and not np.isin(table["sid"][pos], raw.banned).any(),
        "invalid selected parent",
    )
    return request, table["sid"][pos], rank, score[loc]


def select(role, base, anchor_base, raw, grid, table, price, flags):
    req, sid, rank, value = choices(raw, table, price, flags)
    group = table["groups"][table["parent"][req]]
    move = table["shift"][req]
    formula = grid.formula[group].astype(np.int16) + parent.DELTA[move]
    anchors = analog.anchors.load(role)
    options = analog.edits(anchors, raw)
    a, c = options.owner, options.column
    shift = parent.INDEX.ravel()[options.rule]
    # A mass displacement can have several legal rules. Materialize its graph family once.
    _, k = np.unique((a * anchors.sid.shape[1] + c) * len(parent.SHIFT) + shift, return_index=True)
    a, c = a[k], c[k]
    require(
        np.array_equal(anchors.formula[a, c] + parent.DELTA[shift[k]], options.formula[k]),
        "inconsistent spectral displacement",
    )
    rows = dict(
        owner=np.r_[base + table["owner"][req], base + a].astype(np.int32),
        sid=np.r_[sid, anchors.sid[a, c]].astype(np.int32),
        shift=np.r_[move, shift[k]].astype(np.int16),
        rank=np.r_[rank, np.full(len(k), -1)].astype(np.int16),
        parent=np.r_[value, np.zeros(len(k))].astype(np.float32),
        evidence=np.r_[table["evidence"][req], options.evidence[k]].astype(np.float32),
        anchor=np.r_[np.full(len(req), -1), anchor_base + np.arange(len(k))].astype(np.int32),
        formula=np.vstack([formula, options.formula[k]]).astype(np.int16),
    )
    anchors_out = dict(
        site=anchors.site[a, c].astype(np.float32),
        confidence=anchors.support[a, c].astype(np.float32),
        atoms=anchors.na[a, c].astype(np.int16),
    )
    require(
        not np.isin(rows["sid"], raw.banned).any()
        and (rows["sid"] >= 0).all()
        and (rows["formula"] >= 0).all()
        and np.isfinite(rows["parent"]).all()
        and np.isfinite(rows["evidence"]).all(),
        "forbidden parent, formula or evidence",
    )
    return rows, anchors_out


def run():
    before = perf_counter()
    doc, data, tape = prices.load(PIN)
    grid = observed_search.catalogue()
    _, flags = inputs.public()
    ready = perf_counter()
    selected = []
    anchors = []
    start = base = anchor_base = 0
    for role in inputs.supply.ROLES:
        meta = doc["roles"][role]
        end = start + meta["cost"]
        raw = inputs.supply.raw(role)
        require(io.sha(raw.ids) == meta["roster"] and raw.sha256 == meta["raw"], "wrong query roster")
        rows, aux = select(role, base, anchor_base, raw, grid, data[role], tape[start:end], flags)
        selected.append(rows)
        anchors.append(aux)
        start, base, anchor_base = end, base + meta["n"], anchor_base + len(aux["site"])
    rows = {k: np.concatenate([v[k] for v in selected]) for k in selected[0]}
    extra = {k: np.concatenate([v[k] for v in anchors]) for k in anchors[0]}
    # Sort one time by (graph, edit shift). Atom order alignment belongs to that graph.
    order = np.lexsort((rows["owner"], rows["shift"], rows["sid"]))
    kept = {k: value[order] for k, value in rows.items()}
    changes = (np.diff(kept["sid"]) != 0) | (np.diff(kept["shift"]) != 0)
    block = np.r_[0, np.flatnonzero(changes) + 1, len(order)]
    require(
        np.array_equal(np.repeat(kept["formula"][block[:-1]], np.diff(block), 0), kept["formula"]),
        "one edit has two formulas",
    )
    path = ROOT / "choices.npz"
    with path.open("xb") as f:
        np.savez(f, **kept, **extra, block=block)
    return dict(
        binding=binding(),
        n=base,
        parents=len(np.unique(kept["sid"])),
        equations=len(block) - 1,
        paths=len(order),
        anchors=anchor_base,
        active=len(np.unique(rows["owner"])),
        roles=doc["roles"],
        sha=io.digest(path),
        load_s=ready - before,
        choose_s=perf_counter() - ready,
    )


def load(pin):
    doc = read_receipt(ROOT / "choices.json", pin)
    require(doc["binding"] == binding(), "changed parent selection")
    with np.load(checked(ROOT / "choices.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("roles", "binding")})
    io.stamp(ROOT / "choices.json", doc)
