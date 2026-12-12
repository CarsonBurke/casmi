"""Issue a locked competition over every retained FIT donor, target, and child."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.e2s import isomers
from casmi.inverse import composition_vote as vote
from scripts.discovery import observed_search_condition_prices as pricing
from scripts.discovery import rel_completion_branch_partition as branch
from scripts.discovery import rel_completion_branch_schedule as schedule
from scripts.discovery.refit_model_data import digest, require, sha

TARGET = "254750f7dbe985081fb6695474af6039597ba177bfbf1af5aa181a3265557247"
PLACEMENT = "1f0f35599680c594cc71cbf389b081be775c8c783867b2540fbfd1e74161d25a"
ROOT = pricing.inputs.law.ROOT
DEPTH = 128
WITHIN = 8
STAGES = ("sample", "remaining")
STRIDE = 32
GEOMETRY = ("original", "conditional", "free")


def binding():
    return dict(
        schema="casmi.discovery.charge.votes.v1",
        product=TARGET,
        target=pricing.binding(),
        measurement=PLACEMENT,
        branch=branch.binding(),
        physical=schedule.binding(),
        questions=schedule.PRODUCTS,
        identity=schedule.IDENTITY,
        arms=list(vote.LAWS),
        volume=list(vote.PRIOR),
        layers=list(vote.OBJECTS),
        geometry=list(GEOMETRY),
        stage=list(STAGES),
        step=STRIDE,
        depth=DEPTH,
        within=WITHIN,
        code=digest(__file__),
        law=digest(vote.__file__),
        allow_promotion=False,
    )


def offsets(who, owner):
    inv = np.full(int(who.max()) + 1, -1, np.int32)
    inv[who] = np.arange(len(who), dtype=np.int32)
    ordinals = inv[owner]
    require(not (ordinals < 0).any() and np.all(np.diff(ordinals) >= 0), "owner order changed")
    return np.r_[0, np.bincount(ordinals, minlength=len(who)).cumsum()]


def load():
    x = pricing.load(TARGET)
    data = pricing.inputs
    _, h = data.offers.load(data.SOURCE)
    data.validate(h, x)
    keys = isomers.formula_keys(x["formula"])
    shifts = vote.adjustment(x["terms"], x["cost"])
    off = offsets(x["who"], x["owner"])
    donors = offsets(x["who"], h["owner"])
    t = schedule.identity.release.load(schedule.PRODUCTS)
    _, ids = schedule.identity.load(schedule.IDENTITY)
    require(
        t.source_pin == data.SOURCE
        and np.array_equal(ids["digest"][ids["index"]], t.digest)
        and np.array_equal(t.owner, h["owner"][t.row])
        and np.array_equal(t.sid, h["sid"][t.row])
        and np.array_equal(t.shift, h["shift"][t.row]),
        "changed physical parent",
    )
    retained = {k: ids[k] for k in ("index", "digest")}
    questions = offsets(x["who"], t.owner)
    del ids
    _, ptr, z = branch.load(PLACEMENT)
    require(np.array_equal(np.diff(ptr), t.length) and ptr[0] == 0, "changed placement observations")
    inputs = dict(
        who=x["who"],
        offsets=off,
        donors=donors,
        keys=keys,
        terms=shifts,
        target=h["target"],
        native=h["native"].astype(np.float64),
        key=h["sid"].astype(np.uint64) * 128 + h["shift"].astype(np.uint64),
        questions=questions,
        offer=t.row,
        starts=t.start,
        lengths=t.length,
        ptr=ptr,
        logp=z[:, branch.ARMS.index("paired")],
        **retained,
    )
    return inputs


def select(who, stage):
    require(stage in STAGES, "unknown issue")
    mask = np.arange(len(who)) % STRIDE == 0
    return np.flatnonzero(mask if stage == "sample" else ~mask)


def output(x, rows):
    n = len(rows)
    dims = (len(vote.OBJECTS), len(vote.PRIOR), len(vote.LAWS), DEPTH)
    slots = np.repeat(rows, np.diff(x["offsets"])[rows])
    parents = np.repeat(rows, np.diff(x["donors"])[rows])

    def addresses(count, k):
        ends = x[k][rows + 1]
        widths = np.diff(x[k])[rows]
        return (np.arange(len(count)) + np.repeat(ends - widths.cumsum(), widths)).astype(np.int32)

    return dict(
        source=rows.astype(np.int32),
        who=x["who"][rows],
        positions=addresses(slots, "offsets"),
        sponsors=addresses(parents, "donors"),
        selected=np.full((n, *dims), -1, np.int32),
        within=np.full((len(slots), len(vote.OBJECTS), WITHIN), -1, np.int32),
        targets=np.full((n, len(GEOMETRY), len(vote.LAWS), DEPTH), -1, np.int32),
        active=np.zeros(len(parents), bool),
    )


def proposals(x, i):
    left, right = x["offsets"][i : i + 2]
    a, b = x["donors"][i : i + 2]
    first, last = x["questions"][i : i + 2]
    q = slice(first, last)
    size = x["lengths"][q]
    j = x["ptr"][first : last + 1]
    prices = x["logp"][j[0] : j[-1]]
    occurrence = np.arange(len(prices)) + np.repeat(x["starts"][q] - j[:-1], size) + j[0]
    ids = x["index"][occurrence]
    return vote.allocate(
        x["target"][a:b] - left, x["native"][a:b], x["offer"][q] - a, ids, prices, size, right - left
    )


def store(x, rows, y, verify):
    counts = np.zeros(6, np.int64)
    residual = 0.0
    placement_s = order_s = 0.0
    pos = donor = 0
    for j, i in enumerate(rows):
        left, right = x["offsets"][i : i + 2]
        a, b = x["donors"][i : i + 2]
        n, m = right - left, b - a
        t0 = perf_counter()
        decision = proposals(x, i)
        t1 = perf_counter()
        parent = decision.parent
        y["active"][donor + parent.address] = True
        local = np.arange(n)
        present = np.unique(parent.target)
        u = x["terms"][left:right]
        target_tie = x["keys"][left:right]
        for layer, active in enumerate((local, present, present)):
            scores = u if layer < 2 else u + decision.normalizer[:, None]
            for k, price in enumerate(scores.T):
                group = active[np.lexsort((target_tie[active], -price[active]))[:DEPTH]]
                y["targets"][j, layer, k, : len(group)] = group + left
        for mode, key in enumerate(vote.OBJECTS):
            choice = getattr(decision, key)
            if key == "parent":
                choice.address += a
                tie = x["key"][choice.address]
            else:
                tie = x["digest"][choice.address]
            ordered, leaders = vote.rank(
                choice, tie, u, decision.normalizer, depth=DEPTH, within=WITHIN, verify=verify
            )
            y["selected"][j, mode] = ordered
            y["within"][pos : pos + n, mode] = leaders
        counts += np.array(
            [n, m, len(parent.target), len(decision.paired.target), decision.copies, decision.converged]
        )
        residual = max(residual, decision.residual)
        pos += n
        donor += m
        placement_s += t1 - t0
        order_s += perf_counter() - t1
    require(pos == len(y["positions"]) and donor == len(y["active"]), "incomplete issue")
    return dict(counts=counts.tolist(), residual=residual, allocation=placement_s, ordering=order_s)


def run(scope, stage):
    before = binding()
    path = ROOT / stage
    require(stage in STAGES and not path.exists(), "different stage or output")
    start = perf_counter()
    x = load()
    rows = select(x["who"], stage)
    y = output(x, rows)
    print("inputs", len(rows), len(x["index"]), len(x["logp"]), usage.process(), flush=True)
    prep = perf_counter() - start
    stats = store(x, rows, y, stage == "sample")
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)
        file = folder / "choices.npz"
        np.savez(file, **y)
        require(before == binding(), "changed sponsor release")
        doc = dict(
            stage=stage,
            binding=before,
            digest=digest(file),
            owners=sha(x["who"]),
            setup_s=prep,
            audit=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        (folder / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        folder.rename(path)
    print(digest(path / "receipt.json"), stats, doc["setup_s"], doc["usage"], doc["scope"])


def read(pin, stage):
    require(stage in STAGES, "unsupported selection")
    rec = ROOT / stage / "receipt.json"
    require(digest(rec) == pin, "wrong vote receipt")
    doc = json.loads(rec.read_bytes())
    blob = rec.parent / "choices.npz"
    require(
        doc["binding"] == binding() and doc["stage"] == stage and digest(blob) == doc["digest"],
        "changed decision contract",
    )
    with np.load(blob, allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    with usage.Scope() as scope:
        run(scope, parser.parse_args().stage)
