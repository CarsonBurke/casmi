"""Decompose whole-slate physical transfer into single-scan and pooling effects.

Use the signed V34 model with the measured instrument and the original Direct
slots. Neither the candidate census nor the incumbent order is reissued.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import Scope, process
from scripts.posterior import selection
from scripts.v33 import issue_physical
from scripts.v34 import (
    slate_inputs,
    slate_judge_reference,
    slate_model,
    slate_model_issue,
    slate_physics,
    slate_physics_domains,
)
from scripts.v34 import (
    slate_judge as judge,
)
from scripts.v34 import (
    slate_judge_tapes as inputs,
)

REPORT = Path("data/tmp/v35_scan_order_20261211/report.json")
GRADE = "a9fda4e9e0a427fe41f3eca1106e00b34359aae451f0fc8073501b3fb8a10eeb"
ARMS = ("raw", "conditional")
KINDS = ("single", "exact", "near_only", "distinct", "unknown", "cross_channel")
SCORES = ("U_raw", "U_conditional", "M_raw", "M_conditional")
EFFECTS = ("single_gain", "interaction", "pool_raw", "pool_conditional", "pooled_gain")
COLUMNS = SCORES + EFFECTS


def predictions(meta, d):
    """Authenticate the per-acquisition readout against every released slot before grading."""
    path, sha = inputs.FROZEN["model_domains"]
    support = np.diff(d["slot_off"]) > 0
    require(support.all(), "incomplete published slate")
    model, pooled = inputs.read_scores(path / "receipt.json", sha, meta["slots"], support)
    inputs._model(d, model, pooled["raw"], corrected=True)
    for source in (slate_model, issue_physical):
        checked(Path(source.__file__), model["sources"][Path(source.__file__).name])

    def array(name):
        return np.load(checked(path / name, model["files"][name]), allow_pickle=False, mmap_mode="r")

    issuer = issue_physical.PhysicalIssuer.load(slate_model_issue.CALIBRATION)
    values = slate_model.readout(issuer, array("forward.npy"), array("basis.npy"))
    for k, v in values.items():
        scores = slate_model.aggregate(v, d["slot_off"], d["slot_instance"])
        np.testing.assert_allclose(scores, pooled[k], rtol=0, atol=1e-11)
    return model, np.column_stack([values[k] for k in ARMS]), np.column_stack([pooled[k] for k in ARMS])


def spectra(model):
    """Use corrected instrument codes and signed acquisition metadata only."""
    domains = slate_physics.receipt(slate_physics_domains.ROOT, model["physics"])
    root = slate_inputs.TRANSFER
    files = slate_physics.receipt(root, slate_inputs.TRANSFER_SHA)["files"]

    def array(field):
        name = f"spectra/{field}.npy"
        return np.load(checked(root / name, files[name]), allow_pickle=False)

    channel = np.column_stack((domains["domain_id"], array("adduct_id"), array("charge")))
    strength = fragment_share(array("off"), array("mz"), array("w"), array("precursor_mz"))
    return channel, array("ce"), strength


def fragment_share(off, mz, weight, precursor):
    """The packed weights are normalized square-root intensities."""
    scan = np.repeat(np.arange(len(precursor)), np.diff(off))
    fragment = (mz > 1) & (mz < precursor[scan] - 1.5)
    intensity = np.square(weight, dtype=float)
    total = np.bincount(scan, intensity, minlength=len(precursor))
    require((total > 0).all(), "missing retained intensity")
    return np.bincount(scan, intensity * fragment) / total


def scan_pairs(owner, n):
    groups = np.split(np.argsort(owner, kind="stable"), np.bincount(owner, minlength=n).cumsum()[:-1])
    require(len(groups) == n and all(map(len, groups)), "missing scan owner")
    return np.asarray([p for g in groups for p in combinations(g, 2)], dtype=int).reshape(-1, 2).T


def conditions(owner, n, channel, energy, strength, empty, left, right):
    """Classify a stepped scan by its full positive level set, preserving unknowns."""
    ce = np.zeros_like(energy)
    for i, row in enumerate(energy):
        levels = np.unique(row[np.isfinite(row) & (row > 0)])
        ce[i, : len(levels)] = levels
    count = (ce > 0).sum(1)
    lo, hi = count[left], count[right]
    cross = np.any(channel[left] != channel[right], axis=1)
    gap = np.max(np.abs(ce[left] - ce[right]), axis=1)
    # An owner's class is the highest priority pair across every two-scan subset.
    kind = np.select([cross, (lo == 0) | (hi == 0), (lo != hi) | (gap > 1), gap > 0], [5, 4, 3, 2], 1)
    category = np.zeros(n, dtype=int)
    np.maximum.at(category, owner[left], kind)
    groups = {name: category == i for i, name in enumerate(KINDS)}
    pairs = {name: kind == i for i, name in enumerate(KINDS) if i}
    stepped = np.bincount(owner[count > 1], minlength=n) > 0
    groups.update(
        multiple=category > 0,
        near=groups["exact"] | groups["near_only"],
        stepped_single=groups["single"] & stepped,
        scalar_distinct=groups["distinct"] & ~stepped,
        stepped_distinct=groups["distinct"] & stepped,
        any_empty=np.bincount(owner[empty], minlength=n) > 0,
    )
    pairs.update(
        all=np.ones(len(left), dtype=bool),
        near=pairs["exact"] | pairs["near_only"],
        scalar_distinct=pairs["distinct"] & (lo == 1) & (hi == 1),
        stepped_distinct=pairs["distinct"] & ((lo > 1) | (hi > 1)),
        any_empty=empty[left] | empty[right],
    )
    matched = np.abs(strength[left] - strength[right]) <= 0.10
    for k in ("near", "exact", "near_only", "distinct", "scalar_distinct", "stepped_distinct"):
        pairs[k + "_matched"] = pairs[k] & matched
    stats = dict(
        scans=len(owner),
        owners=n,
        pairs=len(left),
        missing_ce=int((count == 0).sum()),
        stepped=int((count > 1).sum()),
        empty=int(empty.sum()),
    )
    return groups, pairs, stats


@dataclass(frozen=True)
class View:
    """A list of repeated owner slates in the original within-owner slot order."""

    start: np.ndarray
    group: np.ndarray
    slot: np.ndarray

    @classmethod
    def build(cls, d, owners):
        size = np.diff(np.r_[d["start"], len(d["owner"])])[owners]
        start = size.cumsum() - size
        group = np.repeat(np.arange(len(size)), size)
        slot = d["start"][owners[group]] + np.arange(len(group)) - start[group]
        return cls(start, group, slot)

    def instances(self, d):
        # One entry per scan × Direct slot. The physical grid can alias drawings.
        ids = d["slot_instance"]
        slots = np.repeat(np.arange(len(d["owner"])), np.diff(d["slot_off"]))
        order = np.lexsort((slots, d["scan_ids"][ids]))
        idx = ids[order]
        require(
            np.array_equal(slots[order], self.slot)
            and np.array_equal(d["scan_ids"][idx], self.group)
            and np.array_equal(d["rows"][idx], d["mol_rows"][self.slot]),
            "changed acquisition or slot order",
        )
        return idx

    def rr(self, c, eligible, formula, values):
        ix = self.slot
        slots = judge.Slots.build(
            c.score[ix], self.group, c.key[ix], eligible[ix], None if formula is None else formula[ix]
        )
        truth = c.truth[ix]
        return np.column_stack(
            [np.nan_to_num(grouped_rr(self.start, truth, slots.apply(v))) for v in values.T]
        )


def acquisition_views(d, values, left, right):
    scan = View.build(d, d["scan_owner"])
    single = values[scan.instances(d)]
    pair = View.build(d, d["scan_owner"][left])
    offset = np.arange(len(pair.slot)) - pair.start[pair.group]
    a = scan.start[left[pair.group]] + offset
    b = scan.start[right[pair.group]] + offset
    require(
        np.array_equal(scan.slot[a], pair.slot) and np.array_equal(scan.slot[b], pair.slot),
        "unmatched two-scan comparison",
    )
    return scan, single, pair, (single[a] + single[b]) * 0.5


def owner_average(values, owner, n):
    """Return means and a separate support mask. Never count missing pairs as owner losses."""
    sums = np.zeros((n, values.shape[1]))
    np.add.at(sums, owner, values)
    size = np.bincount(owner, minlength=n)
    return sums / np.maximum(1, size[:, None]), size > 0


def decompose(uniform, pooled):
    """Each input has one row per observation, raw then conditional."""
    raw, conditional = (pooled - uniform).T
    single = uniform[:, 1] - uniform[:, 0]
    gain = pooled[:, 1] - pooled[:, 0]
    interaction = conditional - raw
    np.testing.assert_allclose(single + interaction, gain, rtol=0, atol=1e-14)
    return np.column_stack((uniform, pooled, single, interaction, raw, conditional, gain))


def labeled(x):
    return dict(zip(COLUMNS, x.tolist(), strict=True))


class FamilyBlocks:
    """One paired resampling of the original 581 families for all owner contrasts."""

    def __init__(self, family, draws=8192):
        unique, self.group = np.unique(family, return_inverse=True)
        n = len(unique)
        rng = np.random.default_rng(20261211)
        self.counts = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
        self.exact = {}

    def means(self, values, mask):
        block = selection._group_sums(self.group, {"cell": mask}, values)["cell"]
        present = block[:, -1] > 0
        return selection._mean(self.counts[:, present] @ block[present])

    @staticmethod
    def intervals(draws):
        return labeled(np.quantile(draws, [0.025, 0.975], axis=0).T)

    def cell(self, values, mask, weights=None):
        families = len(np.unique(self.group[mask]))
        result = dict(owners=int(mask.sum()), families=families)
        if weights is not None:
            result["contribution"] = labeled(weights[mask] @ values[mask])
            result["weight"] = float(weights[mask].sum())
        if mask.any():
            result["mean"] = labeled(values[mask].mean(0))
        if families >= judge.SMALL:
            result["ci95"] = self.intervals(self.means(values, mask))
        return result

    def add(self, name, values, c):
        dx = selection._mix(*(self.means(values, c.cells[k]) for k in ("v13_C1C2", "c3")))
        self.exact[name] = (c.weight @ values, dx)

    def mixed(self):
        # Simultaneous band over G, H, the two pooling effects and pooled
        # gain for each of four exposure scopes and two slot policies.
        first = len(SCORES)
        error = np.hstack([(draw - point)[:, first:] for point, draw in self.exact.values()])
        se = error.std(axis=0, ddof=1)
        se[se < 1e-14] = 0
        error[:, se == 0] = 0
        np.divide(error, se, out=error, where=se > 0)
        critical = float(np.quantile(np.max(np.abs(error), axis=1), 0.95))
        result = {}
        for i, (name, (point, draw)) in enumerate(self.exact.items()):
            half = critical * se.reshape(-1, len(EFFECTS))[i]
            v = point[first:]
            band = np.column_stack([v - half, v + half])
            result[name] = dict(
                mean=labeled(point),
                ci95=self.intervals(draw),
                simultaneous95=dict(zip(EFFECTS, band.tolist(), strict=True)),
            )
        return result, dict(
            draws=len(self.counts), families=self.counts.shape[1], contrasts=len(se), critical=critical
        )


def pair_results(blocks, owner, single_rr, pair_rr, left, right, masks, n):
    uniform = 0.5 * (single_rr[left] + single_rr[right])
    values = decompose(uniform, pair_rr)
    cells = {}
    outcomes = {}
    for name, use in masks.items():
        avg, active = owner_average(values[use], owner[left[use]], n)
        cells[name] = dict(pairs=int(use.sum()), **blocks.cell(avg, active))
        outcomes[name] = avg, active
    for suffix in ("", "_matched"):
        a, ma = outcomes["distinct" + suffix]
        b, mb = outcomes["near" + suffix]
        cells["distinct_minus_near" + suffix] = blocks.cell(a - b, ma & mb)
    return cells


def verify_mixed(result):
    old = json.loads(checked(judge.ROOT / "domains.json", GRADE).read_bytes())
    for name, scores in result.items():
        prefix = name + "/model_domains/"
        for arm in ARMS:
            control = old["summary"][prefix + arm]["mixed"]
            np.testing.assert_allclose(scores["mean"]["M_" + arm], control, atol=1e-12, rtol=0)
        diff = prefix + "conditional - " + prefix + "raw"
        target = old["paired"]["contrasts"][diff]["exact"]["ci95"]
        np.testing.assert_allclose(scores["ci95"]["pooled_gain"], target, atol=1e-12, rtol=0)


def run():
    meta, d = inputs.projection(inputs.PROJECTION)
    model, values, pooled = predictions(meta, d)
    n, owner = len(d["start"]), d["scan_owner"]
    left, right = scan_pairs(owner, n)
    scan, single, pair, other = acquisition_views(d, values, left, right)
    all_slots = View.build(d, np.arange(n))
    empty = np.bincount(d["scan_ids"], np.diff(d["off"])) == 0
    groups, pair_masks, stats = conditions(owner, n, *spectra(model), empty, left, right)
    require(stats["empty"] == 18, "unexpected empty scan count")

    # Open the answers only after all three score vectors and dose masks are fixed.
    masks = inputs.ancestry(inputs.ANCESTRY)
    c = slate_judge_reference.reference()
    inputs.check_projection(c, meta, d)
    gates, cells, coverage = judge.supports(c, d, masks)
    for k in ("strict/complete", "instrument/timstof", "v13_C1C2", "c3"):
        groups[k] = cells[k]
    blocks = FamilyBlocks(c.family)
    owners, pairs = {}, {}
    for scope, eligible in gates.items():
        for policy, formula in (("all", None), ("same_formula", d["formula_id"])):
            name = scope + "/" + policy
            single_rr = scan.rr(c, eligible, formula, single)
            uniform, active = owner_average(single_rr, owner, n)
            require(active.all(), "lost acquisition support")
            mean = all_slots.rr(c, eligible, formula, pooled)
            np.testing.assert_array_equal(mean[groups["single"]], uniform[groups["single"]])
            effects = decompose(uniform, mean)
            blocks.add(name, effects, c)
            if policy == "all" and scope in ("technical", "strict"):
                owners[scope] = {k: blocks.cell(effects, mask, c.weight) for k, mask in groups.items()}
                checks = np.vstack([c.weight[groups[k]] @ effects[groups[k]] for k in KINDS])
                np.testing.assert_allclose(checks.sum(0), c.weight @ effects, atol=1e-12, rtol=0)
                pair_rr = pair.rr(c, eligible, formula, other)
                pairs[scope] = pair_results(blocks, owner, single_rr, pair_rr, left, right, pair_masks, n)
    mixed, bootstrap = blocks.mixed()
    verify_mixed(mixed)
    return dict(
        schema="casmi.v35.scan-order.v1",
        allow_promotion=False,
        scope="Development Direct slots, original offers and order. All acquisitions including empty scans.",
        statistic="U averages single-scan RR. M ranks mean logits. Mixed weights .85 member, .15 masked.",
        effects="single_gain = U_conditional - U_raw. pooled_gain = M_conditional - M_raw. "
        "pool = M - U. interaction = pool_conditional - pool_raw.",
        diagnostic="Unweighted subgroup means, pairs averaged within owner. Contributions use full mix weights. "
        "95% paired family intervals from 20 families. Simultaneous intervals only on mixed effects.",
        matching="Same corrected domain, adduct and charge. Exact and near known energies within 1 eV "
        "per level. Matched fragment share gap <= .10. Absolute ion current unavailable.",
        projection=inputs.PROJECTION,
        ancestry=inputs.ANCESTRY,
        slots=meta["slots"],
        transfer=meta["transfer"],
        model=inputs.FROZEN["model_domains"][1],
        physics=model["physics"],
        calibration=model["calibration"],
        pooled_control=GRADE,
        prior=inputs.PRIOR,
        atlas=slate_judge_reference.ATLAS,
        code={
            Path(p).name: slate_inputs.sha(p)
            for p in (
                __file__,
                judge.__file__,
                inputs.__file__,
                slate_judge_reference.__file__,
                selection.__file__,
            )
        },
        stats=stats,
        coverage=coverage,
        bootstrap=bootstrap,
        mixed=mixed,
        owners=owners,
        pairs=pairs,
    )


def main():
    require(not REPORT.exists(), "already graded")
    with Scope() as scope:
        result = run()
    result.update(usage=process(), resources=scope.report())
    REPORT.parent.mkdir(exist_ok=True)
    with REPORT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(REPORT, slate_inputs.sha(REPORT), result["stats"], result["usage"])
    for scope in ("technical", "strict"):
        print(scope, result["mixed"][scope + "/all"])


if __name__ == "__main__":
    main()
