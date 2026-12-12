"""Score one deployment-width C/W roster from signed evidence, before reading outcomes."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import analog_memory_writer as writer
from scripts.discovery import analog_memory_presence_isolate as prior
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_search_condition as chemistry
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

SOURCE = "36e1c834c03df1a39798459f2635979b3f572284c733a44cfa43d0cbc212d89b"
ROOT = prior.ROOT
READER = "like"
SELECT = prior.ARMS.index(READER)
source = prior.issued.source
PREFIX = (16, 32, 64, 128)
FREE = ("db", "c", "w", "cw", "raw", "free", "paths", "missing", "external")
CHARGE = ("analytic", "signed", "both")
PRICED = ("db", "raw", "paths")
ARMS = (
    "chw",
    *FREE,
    *(f"{name}{k}" for k in PREFIX[:-1] for name in ("raw", "paths")),
    *(f"{cost}_{name}" for cost in CHARGE for name in PRICED),
)


def binding():
    return dict(
        acquired=SOURCE,
        registered=prior.binding(),
        reader=READER,
        arms=list(ARMS),
        code=io.digest(__file__),
        sources={
            m.__name__: io.digest(m.__file__)
            for m in (writer, chemistry, chemistry.code, chemistry.code.rank)
        },
        promotion=False,
    )


def precursor(role, x):
    table = source.universal.load(role)
    law = chemistry.load(role, x.owners)
    require(np.array_equal(table.ids, x.owners), "wrong measured owner")
    authority = read_receipt(source.wbase.projection.ROOT / "inputs.json", source.layout.SOURCES["w"][1])
    known = authority["known"]
    extra = np.load(
        checked(source.wbase.projection.ROOT / "extension.npy", authority["extension"]), allow_pickle=False
    )
    key, position = np.unique(x.index, return_index=True)
    position = position[key > 0]
    n = len(x.increment)
    require(np.array_equal(key[key > 0], np.arange(1, n)), "incomplete formula map")
    owner = position // x.index.shape[1]
    group = x.group.ravel()[position]
    listed = group < known
    formula = np.empty((len(group), 16), np.int32)
    formula[listed] = table.grid.formula[group[listed]]
    formula[~listed] = extra[group[~listed] - known]
    z = table.lookup(owner, formula)
    require(
        np.array_equal(x.increment[1:], z.compact + np.log1p(z.count.astype(float))) and z.covered.all(),
        "different precursor authority",
    )
    good = formula[:, 0] > 0
    cost = np.zeros(len(formula))
    cost[good] = law.project(owner[good], formula[good])
    require(np.isfinite(cost).all(), "missing analytic correction")
    return np.stack((np.r_[0.0, cost], np.r_[0.0, z.compact])), dict(
        exposures=len(group),
        unsupported=int((~law.observed[owner]).sum()),
        carbonless=int((~good).sum()),
        low=float(cost.min()),
        high=float(cost.max()),
    )


def select(x, k):
    """Original private order. Truncating C or W does not supply its competitors that budget."""
    order = np.r_[0:k, 256 : 256 + k]
    reached = np.bincount(x.index[:, :128].ravel(), minlength=len(x.increment)) > 0
    reached[0] = False
    measured = reached[x.index[:, 384 : 384 + k]]
    generation = writer.Writer(
        x.prior,
        x.db[SELECT],
        x.before[:, order],
        x.delta[SELECT][:, order],
        x.alias[:, order],
        x.gain[:, :k],
        measured,
    )
    return generation, np.r_[0:128, order + 128]


def prices(x, prior_scores, costs):
    # Existing H baseline is a separate control, never an input to the two-route posterior.
    old = prior.issued.prepare(x)
    all_three = next(y for name, y in old.price(x.db[SELECT], x.delta[SELECT]) if name == "raw")
    require(io.sha(all_three) == prior_scores[0][READER]["raw"]["scores"], "unmatched three-route control")
    yield "chw", all_three

    def restore(values, order):
        out = np.full(x.index.shape, -np.inf)
        out[:, order] = values
        return out

    full, take = select(x, 128)
    for mode in FREE:
        z = restore(full.prices(mode), take)
        if mode in ("db", "c", "w", "cw"):
            require(io.sha(z) == prior_scores[0][READER][mode]["scores"], "different complete " + mode)
        yield mode, z
    for k in PREFIX[:-1]:
        plan, ordered = select(x, k)
        for name in ("raw", "paths"):
            yield f"{name}{k}", restore(plan.prices(name), ordered)
    for name, u in zip(CHARGE, (*costs, costs.sum(0)), strict=True):
        change = u[x.index[:, take]]
        for mode in PRICED:
            yield name + "_" + mode, restore(full.prices(mode, change), take)


def issue():
    started = perf_counter()
    reports = {}
    modifiers = {}
    for role, x, prior_scores in prior.load(SOURCE):
        begin = perf_counter()
        costs, report = precursor(role, x)
        modifiers[role] = costs
        t = perf_counter()
        data = {}
        for name, price in prices(x, prior_scores, costs):
            require(not np.isnan(price).any() and not np.isposinf(price).any(), "invalid emitted price")
            data[name] = prior.issued.active(price)
        require(tuple(data) == ARMS, "incomplete projection")
        reports[role] = dict(
            scores=data, owner=io.sha(x.owners), cost_s=t - begin, projection_s=perf_counter() - t, **report
        )
        print(
            role, reports[role]["projection_s"], report, {k: y["first"] for k, y in data.items()}, flush=True
        )
    path = ROOT / "writer.npz"
    with path.open("xb") as f:
        np.savez(f, **modifiers)
    return dict(binding=binding(), reports=reports, sha=io.digest(path), elapsed=perf_counter() - started)


def load(pin):
    doc = read_receipt(ROOT / "writer.json", pin)
    require(doc["binding"] == binding(), "unverified policy")
    with np.load(checked(ROOT / "writer.npz", doc["sha"]), allow_pickle=False) as f:
        for role, x, prior_scores in prior.load(SOURCE):
            report = doc["reports"][role]
            require(io.sha(x.owners) == report["owner"], "changed owner axis")
            yield role, x, (prior_scores, f[role], report["scores"])


def read(x, locked):
    earlier, fields, checks = locked
    for name, z in prices(x, earlier, fields):
        require(io.sha(z) == checks[name]["scores"], "unverified price")
        yield name, z


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print(doc["elapsed"], doc["process"])
    io.stamp(ROOT / "writer.json", doc)
