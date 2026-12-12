"""Judge induced whole-source absence and genuinely unindexed compositions separately."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi import chem, usage
from scripts.discovery import novel_fit_unlisted as fit_labels
from scripts.discovery import observed_search_absent as issue
from scripts.discovery import observed_search_grade as historical
from scripts.discovery import prospective_judge, rel_bank_issue, round_grade
from scripts.discovery import refit_model_data as data
from scripts.discovery import selection_prior_grade as released
from scripts.discovery.refit_model_data import require

PINS = {
    "profile": "31c97e8d61a929d0070d05108368a227ebc7b1392a4d0fd76d7f6bb1aa255639",
    "fit": "c5aebd6df29f7c6fdb11bc267632ceb3da51f04e8237518a37df8650fe0b415c",
    "history": "5a4b84e476b24e487440bd382154c7373c4c40a707338ce9c013fa1d251bcfc4",
    "prospective": "ae82e0b8611045c994203ca350e9da46e3ae823d1f4450dda546e444be8fccdb",
}
MODEL = issue.model
K = (1, 8, 32, 128)
CONTRASTS = ((1, 0), (2, 0), (3, 0), (3, 2), (3, 1))


@dataclass
class Targets:
    source: np.ndarray
    formula: np.ndarray
    family: np.ndarray
    masks: dict
    contacts: tuple | None


def fit():
    _, x = fit_labels.load(issue.archive.PIN)
    y = fit_labels.fit.fit_routes_target.load(fit_labels.fit.ranks.TARGET)
    owners, vectors = rel_bank_issue._fit_formula()
    rows = x["source"]
    require(
        np.array_equal(issue.archive.sample(), rows)
        and np.array_equal(issue.archive.fit.routes.owners(), owners)
        and np.array_equal(y.folds, issue.fit.cf.assignments()),
        "changed FIT labels",
    )
    matched = x["matched"]
    indexed = y.indexed[rows]
    supported = x["full"][:, 0] > 0
    masks = dict(
        all=np.ones(len(rows), bool),
        unindexed=~indexed,
        synthetic=indexed,
        matched=np.isin(rows, matched[:, 0]),
        correct_parent=supported,
        unindexed_correct=~indexed & supported,
        synthetic_correct=indexed & supported,
        matched_correct=np.isin(rows, matched[:, 0]) & supported,
    )
    require(int(indexed.sum()) == 1539 and int((~indexed).sum()) == 1790, "changed case design")
    contacts = x["contacts"][:, 0]
    local = np.searchsorted(rows, contacts)
    require(np.array_equal(rows[local], contacts), "unlinked parent witness")
    return Targets(rows, vectors[rows], y.family[rows], masks, (local, x["shift"]))


def exposed(role, labels, grid):
    obs = issue.prior.observation
    raw = obs.obs.load(role, obs.chemistry.PINS[role])
    known = labels["known"]
    n = len(raw.ids)
    v = np.zeros((n, 16), np.int32)
    ok = known >= 0
    v[ok] = grid.formula[known[ok]]
    if role == "prospective":
        table = prospective_judge.attach(raw.ids, prospective_judge.PIN)
        require(np.array_equal(table["family"].to_numpy(), labels["family"]), "changed upstream roster")
        names = table["formula"].to_list()
    else:
        source = historical.source
        table = pl.read_parquet(source.checked(source.OWNERS, source.OWNER_SHA)).filter(
            pl.col("cell") != "extra"
        )
        named = {source.opaque(r["uid"]): r["formula"] for r in table.iter_rows(named=True)}
        require(set(named) == set(raw.ids), "changed historical roster")
        names = [named[k] for k in raw.ids]
    for i in np.flatnonzero(~ok):
        counts = chem.parse_formula(names[i])
        if counts.keys() <= chem.ELEMENT_INDEX.keys():
            v[i] = chem.formula_vector(counts)
    cells = {k.removeprefix("cell_"): a for k, a in labels.items() if k.startswith("cell_")}
    masks = {
        k: cells[k]
        for k in ("all", "np", "enveda", "c3", "v13_C1C2", "unindexed", "tims", "train_and_v13_clear")
        if k in cells
    }
    masks.update(
        absent_group=~ok,
        indexed_group=ok,
        novel_absent=cells["unindexed"] & ~ok,
        novel_known=cells["unindexed"] & ok,
        tims_absent=cells["tims"] & ~ok,
    )
    return Targets(np.arange(n), v, labels["family"], masks, None)


def positions(raw, offsets, formula, wanted):
    """Only exact target equality, irrespective of hash or physical parent identity."""
    where = np.full(len(wanted), -1, np.int64)
    for region in issue.windows(offsets):
        begin = offsets[region.start]
        end = offsets[region.stop]
        proposal = MODEL.decode(raw[begin:end], formula)
        i = np.repeat(np.arange(region.start, region.stop), np.diff(offsets)[region])
        active = np.flatnonzero((wanted[i] == proposal).all(1))
        require(len(active) == len(np.unique(i[active])), "duplicate target composition")
        where[i[active]] = active + begin
    return where


def viable(v, x, vocab):
    """Exact raw count-vector feasibility under the same declared and alternate centers."""
    valid = (v[:, 0] > 0) & (v >= 0).all(1)
    mass = v.astype(float) @ chem.ELEMENT_MASSES
    root = np.zeros(len(v), bool)
    owner = np.repeat(np.arange(len(v)), x.counts)
    for key in np.unique(x.adduct):
        i = np.flatnonzero(x.adduct == key)
        q = owner[i]
        mz = x.mz[i]
        for ch in MODEL.law.search.channels(vocab[key]):
            ion = chem.parse_adduct(ch.adduct)
            center = ion.neutral_mass(mz) - ch.shift / ion.n_mol
            legal = ch.allowed(v[q]) & (np.abs(mass[q] - center) <= np.maximum(0.004, 20e-6 * center) + 1e-10)
            root[q[legal]] = True
    return valid, root & valid


def outcomes(raw, table, positions, scope):
    """Recover absolute scores and normalized probabilities only for represented targets."""
    n = len(positions)
    supported = positions >= 0
    number = table["counts"][positions.clip(min=0), scope]
    active = supported & (number > 0)
    ix = np.arange(n)
    local = positions - table["off"][:-1]
    rankings = table["positions"][ix, scope]
    reached = (rankings == local[:, None, None]) & active[:, None, None]
    rank = np.where(reached.any(2), reached.argmax(2) + 1, 0)
    hit = positions[active]
    cost = raw["score"][hit].astype(float)
    signed = cost + table["delta"][hit]
    priors = np.log(number[active].astype(float))
    terms = np.column_stack((cost, signed, cost + priors, signed + priors))
    loss = np.zeros(rank.shape)
    loss[active] = table["normalizer"][ix, scope][active] - terms
    p = table["confidence"][ix, scope]
    require((loss >= -1e-10).all() and not rank[~active].any(), "invalid cost or coverage")
    return dict(active=active, rank=rank, loss=loss, confidence=p, live=table["live"][ix, scope])


def legal_parents(target, raw, slots, omitted):
    """Only the answer ledger knows which legal parent equations also reach a true graph."""
    owner, shift = target.contacts
    shift = shift.astype(np.int64)
    masks = raw["masks"][slots[owner].clip(min=0), shift // 64]
    recognized = ((masks >> (shift % 64).astype(np.uint64)) & np.uint64(1)) > 0
    recognized &= slots[owner] >= 0
    original = target.formula[owner] - MODEL.law.DELTA[shift]
    keep = MODEL.buckets(original) != omitted[owner] - 1
    n = len(target.source)

    def count(valid):
        return np.bincount(owner[valid], minlength=n) > 0

    any_parent = count(np.ones(len(owner), bool))
    require(np.array_equal(any_parent, target.masks["correct_parent"]), "changed graph witness")
    return count(recognized), count(recognized & keep)


def inspect(name, entries, target, grid):
    source = target.source
    x = issue.prior.observation.load(issue.prior.CONTEXT, name)
    m = MODEL.select(x, source)
    valid, root = viable(target.formula, m, issue.prior.observation.inverse_live.adducts())
    omitted = MODEL.buckets(target.formula) + 1
    full = np.zeros(len(source), np.int32)
    seen = np.zeros(len(source), bool)
    outcomes_by_scope = {"complete": {}, "omitted": {}}
    order = ("profile", "fit") if name == "fit" else (name,)
    for stage in order:
        table, raw, width = entries[stage]
        i = np.searchsorted(source, table["source"])
        require(not seen[i].any() and np.array_equal(source[i], table["source"]), "changed decision order")
        seen[i] = True
        slots = positions(raw, table["off"], grid.formula, target.formula[i])
        require(root[i][slots >= 0].all(), "unphysical composition")
        if name == "fit":
            owner, shift = target.contacts
            rows = np.full(len(source), -1, np.int32)
            rows[i] = np.arange(len(i))
            take = rows[owner] >= 0
            local = Targets(
                source[i],
                target.formula[i],
                target.family[i],
                {"correct_parent": target.masks["correct_parent"][i]},
                (rows[owner[take]], shift[take]),
            )
            contacts = legal_parents(local, raw, slots, omitted[i])
        for s, (key, scope) in enumerate((("complete", full[i]), ("omitted", omitted[i]))):
            output = outcomes(raw, table, slots, scope)
            if name == "fit":
                output["correct_parent"] = contacts[s]
                require(not (contacts[s] & ~output["active"]).any(), "reachable parent dropped")
            for field, value in output.items():
                if field not in outcomes_by_scope[key]:
                    outcomes_by_scope[key][field] = np.empty((len(source), *value.shape[1:]), value.dtype)
                outcomes_by_scope[key][field][i] = value
    require(seen.all(), "missing measurement")
    target.masks.update(one_pair=m.counts == 1, multi_pair=m.counts >= 2)
    initial = outcomes_by_scope["complete"]["active"]
    causes = dict(
        unrepresentable=~valid,
        no_measurement=valid & (m.counts == 0),
        outside=valid & (m.counts > 0) & ~root,
        no_parent=root & ~initial,
    )
    return outcomes_by_scope, causes


def summary(mask, outcomes, causes):
    complete = outcomes["complete"]["active"]
    cells = {}
    for label, x in outcomes.items():
        active = x["active"] & mask
        r = x["rank"][mask]
        n = int(mask.sum())
        lost = {k: int((m & mask).sum()) for k, m in causes.items()}
        lost["source_deleted"] = int((complete & mask & ~x["active"]).sum())
        require(sum(lost.values()) + int(active.sum()) == n, "loss partition")
        arms = {}
        for j, k in enumerate(MODEL.ARMS):
            ranks = r[:, j]
            values = {f"at{depth}": int(((ranks > 0) & (ranks <= depth)).sum()) for depth in K}
            values.update(
                nll=float(x["loss"][active, j].mean()) if active.any() else None,
                confidence=float(x["confidence"][mask, j].mean()),
                reciprocal128=float(np.where(ranks > 0, 1 / ranks.clip(min=1), 0).mean()),
            )
            if "correct_parent" in x:
                parent = x["correct_parent"][mask]
                values.update(
                    graph_possible=int(parent.sum()), graph_retained=int((parent & (ranks > 0)).sum())
                )
            arms[k] = values
        cells[label] = dict(
            n=n, active=int(active.sum()), median=float(np.median(x["live"][mask])), losses=lost, arms=arms
        )
    return cells


def intervals(family, mask, out):
    rank = out["rank"][mask]
    hit = np.stack([(rank > 0) & (rank <= k) for k in K], axis=2).astype(float)
    changes = np.stack([hit[:, a] - hit[:, b] for a, b in CONTRASTS], axis=1)
    ci, sim = round_grade.intervals(family[mask], changes, draws=8192)
    return {
        MODEL.ARMS[a] + " - " + MODEL.ARMS[b]: {
            f"at{k}": dict(
                delta=float(changes[:, i, j].mean()), ci95=ci[i, j].tolist(), sim95=sim[i, j].tolist()
            )
            for j, k in enumerate(K)
        }
        for i, (a, b) in enumerate(CONTRASTS)
    }


def run():
    entries = {k: issue.load(pin, k) for k, pin in PINS.items()}
    grid = issue.prior.observation.obs.catalogue()
    signed = released.grade_keys()
    result = {}
    for role in issue.PLANS:
        target = fit() if role == "fit" else exposed(role, signed[role][0], grid)
        out, causes = inspect(role, entries, target, grid)
        cells = {k: summary(m, out, causes) for k, m in target.masks.items() if m.any()}
        evidence = {
            k: {name: intervals(target.family, m, x) for name, x in out.items()}
            for k, m in target.masks.items()
            if k in ("all", "unindexed", "np", "enveda", "novel_absent", "synthetic")
            and m.sum() >= 20
            and np.unique(target.family[m]).size >= 2
        }
        result[role] = dict(cells=cells, effects=evidence, family=data.sha(target.family))
        print(role, cells["all"]["complete"], flush=True)
    return dict(
        results=result,
        pins=PINS,
        code=data.digest(__file__),
        witness=issue.archive.PIN,
        labels=released.JUDGE,
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
        doc.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(data.digest(path), doc["usage"], doc["scope"])
