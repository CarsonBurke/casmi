"""Aggregate post-grade chemistry failures, keeping out-of-inventory outcomes visible."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from casmi import chem, usage
from casmi.inverse import observed_search as search
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_assess as report
from scripts.discovery import observed_search_chemistry as chemistry
from scripts.discovery import observed_search_data as data
from scripts.discovery import observed_search_inventory as inventory
from scripts.discovery import observed_search_rank as orders
from scripts.discovery import observed_search_release as model
from scripts.discovery import observed_transfer_grade as metric
from scripts.discovery import round_grade
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_composition_anatomy_20261212")
CREDITS = {
    "history": "1f751f675a99a4049afdcffdd54bca28d3495239077c96ced45ab23dca6936b0",
    "prospective": "79e353c11b13bab760ed9a31a19edcc4a68b0bf0852ce15f37dfe168fa6a4171",
}
E = chem.ELEMENT_INDEX


def leaders(r):
    n = len(r.unknown)
    best = np.zeros(n)
    np.maximum.at(best, r.owner, r.probability)
    indices = np.flatnonzero(r.active & (r.probability == best[r.owner]))
    slots = np.full(n, -1, np.int64)
    first = indices[np.r_[True, np.diff(r.owner[indices]) != 0]] if len(indices) else indices
    slots[r.owner[first]] = first
    require(np.array_equal(slots < 0, r.unknown), "inconsistent support")
    return slots, best


def positions(r, group):
    slots = np.full(len(group), -1, np.int64)
    keep = np.flatnonzero((r.group == group[r.owner]) & r.active)
    slots[r.owner[keep]] = keep
    return slots


def quantiles(x):
    return np.quantile(x, [0.1, 0.5, 0.9]).tolist() if len(x) else []


def gap(menu):
    valid = (menu.sid >= 0) & (menu.groups != menu.groups[:, :1])
    other = np.max(menu.scores, axis=1, initial=-np.inf, where=valid)
    return np.where(menu.sid[:, 0] >= 0, menu.scores[:, 0] - other, np.nan)


def chemistry_channels(batch, grid, group):
    """Compare ideal declarations and mass-preferred assignment on complete raw data."""
    q, key, observed = search.measurements(batch)
    require(len(group) == len(batch.owners), "missing parental measurements")
    size = len(group)
    result = {k: np.full(size, np.inf) for k in ("declared", "charged", "best")}
    best = np.full(size, -np.inf)
    assignment = np.full(size, -1, np.int32)
    for a in np.unique(key):
        pick = np.flatnonzero((key == a) & (group[q] >= 0))
        owners, mz = q[pick], observed[pick]
        f = grid.formula[group[owners]].astype(np.int32)
        mass = grid.mass[group[owners]]
        declared = batch._vocab[a]
        for j, ch in enumerate(search.channels(declared)):
            ion = chem.parse_adduct(ch.adduct)
            valid = ch.allowed(f) & ((ion.n_mol * f + chem.formula_vector(dict(ion.delta))) >= 0).all(1)
            center = ion.neutral_mass(mz) - ch.shift / ion.n_mol
            predicted = ion.ion_mz(mass) + ch.shift / abs(ion.charge)
            neutral_ppm = np.where(valid, 1e6 * abs(center - mass) / np.maximum(center, 1.0), np.inf)
            charged_ppm = np.where(valid, 1e6 * abs(mz - predicted) / np.maximum(predicted, 1.0), np.inf)
            if j == 0:
                np.minimum.at(result["declared"], owners, neutral_ppm)
                np.minimum.at(result["charged"], owners, charged_ppm)
            np.minimum.at(result["best"], owners, neutral_ppm)
            score = np.where(valid, ch.log_prior + search.isotope.log_p_ppm(mz, predicted), -np.inf)
            code = 0 if j == 0 else 2 if ch.required else 1
            np.maximum.at(best, owners, score)
            use = valid & (score == best[owners])
            assignment[owners[use]] = code
    return dict(**result, assignment=assignment)


def atom_diff(lead, truth):
    """An additional species need not be a strict superset of atom counts."""
    delta = lead.astype(np.int32) - truth.astype(np.int32)
    heavy = delta.sum(1) - delta[:, E["H"]]
    gains = (lead > 0) & (truth == 0)
    losses = (lead == 0) & (truth > 0)
    states = np.log1p(lead.astype(float)).sum(1) - np.log1p(truth.astype(float)).sum(1)
    return {
        "extra_species": gains.any(1),
        "lost_species": losses.any(1),
        "strict_set": gains.any(1) & ~losses.any(1),
        "strict_counts": (delta >= 0).all(1) & (delta > 0).any(1),
        "fewer_species": losses.sum(1) > gains.sum(1),
        "more_species": gains.sum(1) > losses.sum(1),
        "more_atoms": delta.sum(1) > 0,
        "more_heavy": heavy > 0,
        "denser": states > 1e-10,
        "log_lattice": states,
        "oxygen": delta[:, E["O"]],
        "nitrogen": delta[:, E["N"]],
        "carbon": delta[:, E["C"]],
        "hydrogen": delta[:, E["H"]],
        "sulfur": delta[:, E["S"]],
        "halogen": delta[:, E["F"] : E["I"] + 1].sum(1),
        "heavy": heavy,
    }


def element_table(lead, truth):
    result = {}
    for j, element in enumerate(chem.ELEMENTS):
        a, b = lead[:, j], truth[:, j]
        if max(a.max(initial=0), b.max(initial=0)):
            result[element] = dict(
                gain=int((a > b).sum()),
                loss=int((a < b).sum()),
                added=int(((a > 0) & (b == 0)).sum()),
                dropped=int(((a == 0) & (b > 0)).sum()),
                mean=float((a.astype(float) - b).mean()),
            )
    return result


def assign_summary(columns, keep):
    out = {}
    for key in ("charged", "declared", "best"):
        x = columns[key][keep]
        usable = np.isfinite(x)
        out[key] = dict(
            defined=int(usable.sum()),
            ppm=quantiles(x[usable]),
            within={str(limit): int((x <= limit).sum()) for limit in (1, 5, 10, 20, 50, 100, 500, 2000)},
        )
    x = columns["assignment"][keep]
    out["mode"] = {key: int((x == j).sum()) for j, key in enumerate(("declared", "swapped", "isotope"))}
    return out


def compare(choice, case, known, true_routes, panel, grid, family, products, values, batch):
    """Condition the null on wrong active candidates and the same measured owner."""
    r = panel.routes
    use = case & (choice >= 0) & (known >= 0)
    if not use.any():
        return {"n": 0}
    chosen = choice[use]
    truth = grid.formula[known[use]].astype(np.int32)
    lead = grid.formula[r.group[chosen]].astype(np.int32)
    group = np.where(choice >= 0, r.group[choice], -1)
    effect = atom_diff(lead, truth)
    wrong = np.flatnonzero(use[r.owner] & (r.group != known[r.owner]) & r.active)
    q = r.owner[wrong]
    weight = r.probability[wrong]
    norm = np.bincount(q, weights=weight, minlength=len(use))
    require((norm[use] > 0).all(), "chosen wrong formula has zero prior mass")
    w = weight / norm[q]
    null = atom_diff(grid.formula[r.group[wrong]], grid.formula[known[q]])
    contrasts = {}
    differences = []
    for name, x in effect.items():
        expectation = np.bincount(q, weights=w * null[name], minlength=len(use))[use]
        delta = x - expectation
        differences.append(delta)
        contrasts[name] = dict(
            observed=float(x.mean()), native_wrong=float(expectation.mean()), delta=float(delta.mean())
        )
    if len(np.unique(family[use])) >= 20:
        diff = np.column_stack(differences)
        ci, sim = round_grade.intervals(family[use], diff[:, :, None], draws=8192)
        for j, k in enumerate(effect):
            contrasts[k].update(ci95=ci[j, 0].tolist(), simultaneous95=sim[j, 0].tolist())
    signed = {}
    valid = true_routes[use] >= 0
    if valid.any():
        index = true_routes[use][valid]
        pred = chosen[valid]
        for name, x in (
            ("log_count", np.log(np.maximum(1, r.visible))),
            ("mass", r.evidence),
            ("product", products),
            *((name, values[:, j]) for j, name in enumerate(model.model.FEATURES)),
        ):
            gap = x[pred] - x[index]
            signed[name] = dict(mean=float(gap.mean()), positive=int((gap > 0).sum()), q=quantiles(gap))
    patterns = Counter(
        " ".join(f"{element}{count:+d}" for element, count in zip(chem.ELEMENTS, row, strict=True) if count)
        for row in lead - truth
    )
    return dict(
        n=int(use.sum()),
        compared=int(valid.sum()),
        effects=contrasts,
        elements=element_table(lead, truth),
        patterns=patterns.most_common(12),
        score_delta=signed,
        assignment=assign_summary(chemistry_channels(batch, grid, group), use),
    )


def cells(raw, context, panel, routes, product_routes, p, decisions):
    switch = decisions["full"].sid[:, 0] != decisions["products"].sid[:, 0]
    q = np.diff(routes.offsets)
    valid = ~routes.unknown
    native, p_native = leaders(routes)
    winner, post = leaders(product_routes)
    g = gap(decisions["full"])
    candidate = valid & (native != winner)
    near = np.isfinite(g)
    return dict(
        n=len(valid),
        observations=int(panel.counts.sum()),
        masses=quantiles(context[valid, 9]),
        peaks_per_scan=quantiles(context[valid, 2] / context[valid, 0]),
        branch_count=quantiles(q[valid]),
        representative_count=quantiles(
            np.bincount(routes.owner, weights=routes.visible, minlength=len(q))[valid]
        ),
        single=int((panel.precursors == 1).sum()),
        multiple=int((panel.precursors > 1).sum()),
        positive=int((context[:, 3] == 1).sum()),
        negative=int((valid & (context[:, 3] == 0)).sum()),
        mixed=int(((context[:, 3] > 0) & (context[:, 3] < 1)).sum()),
        sodium=int((context[:, 6] > 0).sum()),
        prior_conf=quantiles(p_native[valid]),
        product_conf=quantiles(post[valid]),
        root_switch=int(candidate.sum()),
        structure_switch=int(switch.sum()),
        no_rival_root_in_128=int((valid & ~near).sum()),
        strongest_competing_formula_gap=quantiles(g[near]),
        structural_and_product_disagree=int(
            (valid & (decisions["full"].groups[:, 0] != routes.group[winner])).sum()
        ),
        product_opposition=quantiles(p[winner[candidate]] - p[native[candidate]]),
        switch_by_margin=[
            dict(
                upper=upper if np.isfinite(upper) else "inf",
                n=int((valid & (g >= lower) & (g < upper)).sum()),
                switched=int((valid & (g >= lower) & (g < upper) & switch).sum()),
            )
            for lower, upper in zip((0, 1, 2, 4, 8), (1, 2, 4, 8, np.inf), strict=True)
        ],
        outside_128_switch=int((valid & ~near & switch).sum()),
        charge_exceptions=int((np.diff(raw.owner_offsets) > panel.counts).sum()),
    )


def grade(role, decisions, panel, grid, raw, x, products, product_routes):
    bank, layout, _, menus = rank.open_all(role, *judge.closure()[role])
    labels = judge.labels(bank, layout, menus)
    require(np.array_equal(bank.ids, panel.ids), "different grade owners")
    credit = {
        name: metric.outcome(m, metric.target_slots(m, labels), m.scores) for name, m in decisions.items()
    }
    path = chemistry.ROOT / (role + "-grade.json")
    require(digest(path) == CREDITS[role], "different earlier truth release")
    previous = json.loads(path.read_bytes())["measurements"]["monomer"]["details"]["all"]
    for name, stats in credit.items():
        require(abs(stats["rr"].mean() - previous["structures"][name]["rr"]) < 1e-12, "grade changed")
    r = panel.routes
    known = labels.known
    correct = positions(r, known)
    native, _ = leaders(r)
    product, _ = leaders(product_routes)
    structural = positions(r, decisions["products"].groups[:, 0])
    require(np.array_equal(structural < 0, r.unknown), "wrong structural support")
    active = correct >= 0
    p = active & (product == correct)
    base = active & (native == correct)
    same = active & (structural == correct)
    offered = labels.cells["offered"]
    missed = (known >= 0) & ~active
    channel = chemistry_channels(raw, grid, known)
    groups = {
        "native_wrong": (native, active & ~base),
        "products_wrong": (product, active & ~p),
        "both_wrong": (product, active & ~p & ~base),
        "spoiled": (product, base & ~p),
        "restored": (native, p & ~base),
        "structural_wrong_root": (structural, offered & active & ~same),
        "head_right_structural_wrong": (structural, p & offered & ~same),
        "products_miss": (product, missed),
    }
    examples = {
        name: compare(
            choice, use, known, correct, panel, grid, labels.family, products, x.features.values, raw
        )
        for name, (choice, use) in groups.items()
    }
    context = x.features.context
    masks = report.collect_masks(role, labels, panel)
    masks.update(
        requires_new_formula=known < 0,
        missed_known=missed,
        missed_with_observation=missed & (panel.counts > 0),
        single_precursor=panel.precursors == 1,
        multi_precursor=panel.precursors > 1,
        only_positive=context[:, 3] == 1,
        only_negative=(panel.counts > 0) & (context[:, 3] == 0),
        both_polarities=(context[:, 3] > 0) & (context[:, 3] < 1),
        sodium=context[:, 6] > 0,
        nonproton=(context[:, 4] + context[:, 5] == 0) & (panel.counts > 0),
        products_wrong=active & ~p,
        changed_owner=decisions["full"].sid[:, 0] != decisions["products"].sid[:, 0],
    )
    actual = credit["products"]
    closed = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        n = int(mask.sum())
        closed[name] = dict(
            n=n,
            no_physical=int((mask & r.unknown).sum()),
            outside_index=int((mask & (known < 0)).sum()),
            reachable=int((mask & active).sum()),
            native_top1=int((mask & base).sum()),
            products_top1=int((mask & p).sum()),
            structural_top1=int((mask & same).sum()),
            offered=int((mask & offered).sum()),
            offered_incorrect_root=int((mask & offered & ~same).sum()),
            offered_correct_root_incorrect_structure=int(
                (mask & offered & same & (actual["rank"] != 1)).sum()
            ),
            offered_rr_loss=float((offered[mask].astype(float) - actual["rr"][mask]).sum()),
            dropped_before_128=int((offered & ~actual["match"] & mask).sum()),
            retained_within_rr_loss=float(
                (actual["match"][mask].astype(float) - actual["within"][mask]).sum()
            ),
            within_rr_loss=float((offered[mask].astype(float) - actual["within"][mask]).sum()),
            outside_rr_loss=float((actual["within"][mask] - actual["rr"][mask]).sum()),
            rr=float(actual["rr"][mask].mean()),
            assignment=assign_summary(channel, mask),
        )
    return dict(errors=examples, cells=closed)


def main(role):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{role}.json"
    require(role in chemistry.PINS and not path.exists(), "unknown or already analyzed")
    with usage.Scope() as scope:
        all_orders, proof = orders.load(report.PIN)
        panel = chemistry.load(role, "monomer", inventory.PIN)
        extended, batch = chemistry.load(role, "all", inventory.PIN, batch=True)
        require(
            (extended.counts > 0).all() and np.array_equal(extended.ids, panel.ids), "incomplete acquisition"
        )
        x = next(data.raw(role))[1]
        require(
            sha(panel.ids) == proof["roles"][role]["owners"] and np.array_equal(x.group, panel.routes.group),
            "different search axis",
        )
        grid = obs.catalogue()
        inc = model.adjustments(role, panel.routes)["products"]
        q = model.update(panel.routes, inc)
        report_data = dict(
            role=role,
            orders=report.PIN,
            script=digest(__file__),
            pressure=cells(batch, x.features.context, panel, panel.routes, q, inc, all_orders[role]),
            allow_promotion=False,
        )
        if role in CREDITS:
            report_data["audit"] = grade(role, all_orders[role], panel, grid, batch, x, inc, q)
        report_data.update(usage=usage.process(), scope=scope.report())
        with path.open("x") as f:
            json.dump(report_data, f, allow_nan=False, indent=2)
        print(role, digest(path), report_data["pressure"], report_data["usage"], report_data["scope"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=tuple(chemistry.PINS))
    main(p.parse_args().role)
