"""Post-grade upper bounds for composition reach on the two exposed ledgers only."""

from __future__ import annotations

import json

import numpy as np

from casmi import chem, usage
from casmi.e2s import isomers
from scripts.discovery import observed_search_absent_grade as grade
from scripts.discovery import observed_search_absent_lookup as issued
from scripts.discovery import observed_search_inventory as inventory
from scripts.discovery.refit_model_data import digest, require

PIN = "228a1307387a08484c78d63c9fea2fc7e7df8a11f013eff09b8f4f310ddf8f1d"
DELTA = grade.MODEL.law.DELTA
ODD = np.array([e in {"H", "N", "P", "F", "Cl", "Br", "I", "B", "Na", "K", "As"} for e in chem.ELEMENTS])


def feasible(v):
    return (v[:, 0] > 0) & (v >= 0).all(1)


def predecessors(target, delta=DELTA):
    """Enumerate one-step and strictly new two-step reverse elemental addresses.

    Exclude any path through a negative intermediate, the target itself, and
    direct neighbors. A single surviving order is sufficient for potential reach.
    """
    one = target[None, :] - delta
    one = one[feasible(one)]
    two = (one[:, None, :] - delta[None, :, :]).reshape(-1, len(target))
    two = two[feasible(two)]
    chain = np.vstack((target[None, :], one, two))
    first = np.unique(chain, axis=0, return_index=True)[1]
    return one, chain[first[first > len(one)]]


def direct(formulas, width):
    keys = grade.historical.catalog._read("formula_key")
    axis = grade.historical.catalog._read("formula_group")

    def locate(v):
        keys_v = isomers.formula_keys(v)
        x = np.searchsorted(keys, keys_v).clip(max=len(keys) - 1)
        found = axis[x[keys[x] == keys_v]]
        require(np.array_equal(formulas[found], v[keys[x] == keys_v]), "composition key collision")
        return found, found[width[found] > 0]

    return locate


def bound(target, mask, locate, grid):
    n = len(target)
    matches = np.zeros((n, 5), np.int64)
    omission = grade.MODEL.buckets(target)
    for i in np.flatnonzero(mask):
        one, two = predecessors(target[i])
        total, physical = locate(one)
        require(len(physical) == 0, "one-step discrepancy")
        distinct, new = locate(two)
        retained = grade.MODEL.buckets(grid.formula[new]) != omission[i]
        # A different count vector can be a protonation convention mismatch.
        # This is an opportunity count, never an accepted molecular identity.
        other = np.vstack((target[i], target[i]))
        other[:, 1] += np.array([-1, 1])
        reverse = (other[:, None] - DELTA[None]).reshape(-1, len(target[i]))
        _, hydrogen = locate(reverse[feasible(reverse)])
        matches[i] = len(total), len(distinct), len(new), retained.sum(), len(hydrogen)
    return matches.T


def alternative_roots(role, v, valid):
    """Recover the exact signed broad observations, including unsupported-only queries."""
    all_rows, batch = inventory.arms.load(role, "all", inventory.PIN, batch=True)
    q, ad, mz = inventory.arms.search.measurements(batch)
    q = np.flatnonzero(all_rows.counts > 0)[q]
    mass = v @ chem.ELEMENT_MASSES
    valid_roots = np.zeros((4, len(v)), bool)
    known = set(grade.issue.prior.observation.inverse_live.adducts())
    for key in np.unique(ad):
        i = np.flatnonzero(ad == key)
        owners = q[i]
        name = batch._vocab[key]
        carrier = chem.parse_adduct(name)
        for ch in grade.MODEL.law.search.channels(name):
            ion = chem.parse_adduct(ch.adduct)
            center = ion.neutral_mass(mz[i]) - ch.shift / ion.n_mol
            ok = valid[owners] & ch.allowed(v[owners])
            error = np.abs(mass[owners] - center)
            active = ok & (error <= np.maximum(0.004, center * 20e-6) + 1e-10)
            if name in known:
                valid_roots[0, owners[active]] = True
            if name in known or carrier.n_mol == 2:
                valid_roots[1, owners[active]] = True
            valid_roots[2, owners[active]] = True
            wide = ok & (error <= np.maximum(0.004, center * 100e-6) + 1e-10)
            valid_roots[3, owners[wide]] = True
    return valid_roots


def read(role, target, grid, previous):
    table, raw, width = grade.issue.load(grade.PINS[role], role)
    require(np.array_equal(table["source"], target.source), "lost axis alignment")
    v = target.formula
    x = grade.issue.prior.observation
    obs = x.load(grade.issue.prior.CONTEXT, role)
    valid, root = grade.viable(v, obs, x.inverse_live.adducts())
    ref, dimer, broad, wide = alternative_roots(role, v, valid)
    require(np.array_equal(ref, root), "changed root support")
    slots = grade.positions(raw, table["off"], grid.formula, v)
    one = slots >= 0
    require(root[one].all(), "unexpected admissibility")
    parentless = root & ~one
    reverse = direct(grid.formula, width)
    inactive, raw2, new, retained, other_h = bound(v, parentless, reverse, grid)
    mass = v @ chem.ELEMENT_MASSES
    halogen = v[:, 6:10].sum(1) > 0
    odd = v[:, ODD].sum(1) % 2 == 1
    exotic = v[:, 10:].sum(1) > 0
    masks = dict(
        one=one,
        parentless=parentless,
        unrepresentable=~valid,
        missing=valid & (obs.counts == 0),
        exterior=valid & ~root & (obs.counts > 0),
        dimer=dimer & ~root,
        other_carrier=broad & ~dimer,
        wide=wide & ~broad,
        outside=valid & ~wide,
        two=new > 0,
        two_retained=retained > 0,
        blocked1=inactive > 0,
        blocked2=(raw2 > 0) & (new == 0),
        hydrogen_neighbor=other_h > 0,
        unsupported=parentless & (new == 0),
        heavy=mass > 550,
        over_max=mass > grid.mass.max(),
        odd=odd,
        CHO=(v[:, 2] == 0) & (v[:, 4:].sum(1) == 0) & valid,
        CHNO=(v[:, 4:].sum(1) == 0) & valid,
        CHNOPS=~halogen & ~exotic & valid,
        halogen=halogen,
        exotic=exotic,
    )
    result = {}
    for key in ("all", "novel_absent", "unindexed", "tims", "novel_known"):
        if key not in target.masks or not target.masks[key].any():
            continue
        eligible = target.masks[key]
        prev = previous[key]["complete"]
        losses = dict(
            unrepresentable=~valid,
            no_measurement=masks["missing"],
            outside=masks["exterior"],
            no_parent=parentless,
        )
        counts = {k: int((eligible & loss).sum()) for k, loss in losses.items()}
        require(counts == {k: prev["losses"][k] for k in counts}, "changed 40217 losses")
        for group in (None, "parentless", "unsupported"):
            select = eligible if group is None else eligible & masks[group]
            if select.any():
                row = {k: int(select[field].sum()) for k, field in masks.items()}
                cov = select & valid
                result[key + ("_" + group if group else "")] = dict(
                    n=int(select.sum()),
                    **row,
                    two_total=int(new[select].sum()),
                    new_max=int(new[select].max()),
                    mass=np.round(np.quantile(mass[cov], [0, 0.25, 0.5, 0.75, 1]), 1).tolist()
                    if cov.any()
                    else None,
                    elements={e: int((v[select, j] > 0).sum()) for j, e in enumerate(chem.ELEMENTS)},
                )
    return result


def audit():
    path = grade.issue.ROOT / "grade.json"
    require(digest(path) == PIN, "different exposed results")
    require(np.all(DELTA[:, ODD].sum(1) % 2 == 0), "one-step charge parity differs")
    prior = json.loads(path.read_bytes())
    grid = grade.issue.prior.observation.obs.catalogue()
    signed = grade.released.grade_keys()
    out = {}
    for name in issued.ROLES:
        target = grade.exposed(name, signed[name][0], grid)
        out[name] = read(name, target, grid, prior["results"][name]["cells"])
        print(name, out[name]["novel_absent"], flush=True)
    return dict(results=out, postgrade=PIN, carrier=inventory.PIN, code=digest(__file__))


if __name__ == "__main__":
    with usage.Scope() as scope:
        results = audit()
        results.update(scope=scope.report(), usage=usage.process())
    path = issued.ROOT / "reach.json"
    with path.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print(digest(path), results["usage"], results["scope"])
