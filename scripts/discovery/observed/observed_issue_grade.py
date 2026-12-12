"""Grade frozen owner axes and rankings. No answer access at inference."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

from casmi import chem, metric, usage
from casmi.compile_cache import grant
from casmi.e2s.isomers import formula_keys
from casmi.eval.replay import roster
from casmi.structure.digests import skeletons
from scripts.discovery import observed_issue as issue
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade, system_grade
from scripts.discovery.refit_model_data import require
from scripts.v33 import masked_policy

RAW_KEY = "d9d07a5bb8f6f3d26c253647f7ab7405618e12509df278008e81fbf2d8568741"
GRADE = ("history", "prospective")
PAIRS = tuple(combinations(("evidence", "conditional", "native", "within"), 2))
DATA = Path("data")


@dataclass(frozen=True, slots=True, eq=False)
class Labels:
    family: np.ndarray
    cells: dict
    truth_key: np.ndarray
    known: np.ndarray
    indexed: np.ndarray
    visible: np.ndarray
    offered: tuple
    positions: tuple
    groups: tuple
    states: dict


def inventory(smiles, truth, banned):
    """Search the entire key space after issuance, including other charge states."""
    path = catalogue.ISO / "ik14.npy"
    require(catalogue.sha(path) == RAW_KEY, "changed identity index")
    for name, sha in rank.KEY_TABLES.items():
        require(catalogue.sha(catalogue.ISO / f"{name}.npy") == sha, "changed collision table")
    direct = masked_policy.hits(catalogue._read("ik14"), set(truth))
    wanted = skeletons(smiles, workers=grant(), extend=False)
    near = masked_policy.skeleton_candidates(catalogue._read("skel"), wanted)
    rows = np.union1d(near, direct)
    words = rank.witnesses(rows)
    exact = np.isin(words, truth)
    off = catalogue._read("group_off")
    group = np.searchsorted(off, rows, side="right") - 1
    rep = rows < off[group] + catalogue._read("group_rep")[group]
    allow = rep & ~np.isin(rows, banned)
    seen = set(words[exact])
    require(seen == set(words[exact & rep]), "unrepresented canonical key")
    visible = defaultdict(list)
    for key, r, g in zip(words[allow & exact], rows[allow & exact], group[allow & exact], strict=True):
        visible[key].append((int(r), int(g)))
    return (
        np.isin(truth, list(seen)),
        [visible[k] for k in truth],
        dict(
            literal=len(direct),
            certificate=len(near),
            union=len(rows),
            direct_only=len(np.setdiff1d(direct, near)),
            target_rows=int(exact.sum()),
            representatives=int((exact & rep).sum()),
            visible=int((exact & allow).sum()),
        ),
    )


def addresses(bank, layout, visible):
    """Recover score addresses through the issued inventory only. Never supply a missing inventory."""
    offering = []
    positions = []
    groups = []
    for i, targets in enumerate(visible):
        seen = []
        pos = []
        found = []
        start, end = layout.route_off[i : i + 2]
        grid = bank.search.routes.group[layout.routes[start:end]]
        for sid, g in targets:
            at = np.searchsorted(grid, g)
            if at == len(grid) or grid[at] != g:
                continue
            j = start + at
            a, b = layout.starts[j], layout.ends[j]
            slot = a + np.searchsorted(bank.sid[a:b], sid)
            require(slot < b and bank.sid[slot] == sid, "an admitted key vanished")
            seen.append(sid)
            pos.append(layout.slot[j] + slot - a)
            found.append(g)
        require(len(set(found)) == len(found), "two representatives of one key in one inventory")
        offering.append(np.array(seen, np.int32))
        positions.append(np.array(pos, np.int64))
        groups.append(np.array(found, np.int32))
    return tuple(offering), tuple(positions), tuple(groups)


def history(projection):
    from scripts.discovery import inverse_live_crossings as contacts
    from scripts.discovery import observed_search_grade
    from scripts.posterior import domains

    pop = masked_policy.population(DATA).sort("uid")
    panel, masks = roster(DATA)
    exact = masks["v13_C1C2"] | masks["c3"]
    frame, qids = domains._design(DATA, panel, masks)
    family = frame[qids]["family"].to_numpy()
    require(
        pop["uid"].equals(panel["uid"].filter(exact))
        and len(np.unique(family)) == 581
        and set(pop["id"]) == set(projection.ids)
        and len(pop) == len(projection.ids) == 845,
        "wrong historical axis",
    )
    outside = contacts.untouched(pop, family)
    lookup = {k: i for i, k in enumerate(pop["id"])}
    order = np.array([lookup[k] for k in projection.ids])
    known, source = observed_search_grade.targets(projection)
    truth = pop[order]
    require(np.array_equal(truth["masked_c3"].to_numpy(), source["masked"]), "wrong mask role")
    cells = {k: v[exact][order] for k, v in masks.items()}
    cells.update(source)
    cells["outside"] = outside[order]
    return family[order], cells, truth["truth_key"].to_list(), truth["smiles"].to_list(), known


def formula_group(names):
    """Represent compositions absent from the physical index, including unsupported elements, as -1."""
    rows = []
    for name in names:
        counts = chem.parse_formula(name)
        rows.append(chem.formula_vector(counts if counts.keys() <= chem.ELEMENT_INDEX.keys() else {}))
    v = np.stack(rows)
    key = catalogue._read("formula_key")
    groups = catalogue._read("formula_group")
    ix = np.minimum(np.searchsorted(key, formula_keys(v)), len(key) - 1)
    g = groups[ix].astype(np.int64)
    return np.where((catalogue._read("group_formula")[g] == v).all(1), g, -1)


def prospective(projection):
    from scripts.discovery import prospective_custody as custody
    from scripts.discovery import prospective_judge, prospective_masks

    pop = prospective_judge.attach(projection.ids, prospective_judge.PIN)
    extra = prospective_masks.masks(projection.ids, prospective_judge.PIN)
    source = pop["source"].to_numpy()
    truth = pop["metric_key"].to_list()
    store = pl.read_parquet(
        custody.bound(custody.STRUCTURES, custody.PINS[custody.STRUCTURES]), columns=["mol_id", "smiles"]
    )
    rows = pop.join(store, on="mol_id", how="left", validate="1:1", maintain_order="left")
    require(rows["smiles"].null_count() == 0 and len(rows) == 1438, "missing development structure")
    known = formula_group(pop["formula"])
    cells = {k: source == k for k in custody.NAMES}
    cells.update(extra)
    cells["all"] = np.ones(len(pop), bool)
    cells["tims"] = np.array([k.startswith("enveda") for k in source])
    cells["multi"] = pop["n_scans"].to_numpy() > 1
    cells["single"] = ~cells["multi"]
    return pop["family"].to_numpy(), cells, truth, rows["smiles"].to_list(), known


def closure():
    """Refuse to attach any witness without the full set of precommitted rankings."""
    from scripts.discovery.observed_issue_release import PINS

    require(tuple(PINS) == issue.ROLES, "missing signed roles")
    for role, (_, tape, menu) in PINS.items():
        for sub, name, pin in (("issue", "scores.json", tape), ("menu", "receipt.json", menu)):
            require(data.digest(issue.ROOT / role / sub / name) == pin, "changed release")
    return PINS


def labels(bank, layout, menus):
    pins = closure()
    role = bank.search.binding["role"]
    require(
        role in GRADE
        and tuple(menus) == rank.POLICIES
        and bank.search.sha256 == pins[role][0]
        and all(
            v.role == role and v.sha256 == pins[role][2] and np.array_equal(v.ids, bank.ids)
            for v in menus.values()
        ),
        "untrusted ordered receipt",
    )
    family, cells, names, smiles, known = (history if role == "history" else prospective)(bank.search)
    truth = masked_policy.as_keys(names)
    require(
        len(truth) == len(np.unique(truth)) == len(bank.ids) and np.all(truth != b""), "non-unique target"
    )
    indexed, visible, states = inventory(smiles, truth, bank.search.banned)
    offered, positions, groups = addresses(bank, layout, visible)
    present = np.array(list(map(bool, visible)))
    if role == "history":
        require(not present[cells["c3"]].any(), "a masked answer survived the global removal")
    routes = bank.search.routes
    exact = (routes.group == known[routes.owner]) & bank.selected
    gated = np.bincount(routes.owner[exact], minlength=len(truth)) > 0
    cells.update(
        offered=np.array([len(x) > 0 for x in offered]),
        no_observation=bank.search.observed == 0,
        no_menu=np.diff(layout.offsets) == 0,
        known_admitted=gated,
    )
    return Labels(family, cells, truth, known, indexed, present, offered, positions, groups, states)


def reciprocal(scores, position):
    """Canonical comparison with actual serialized reciprocal rank as a secondary read."""
    above, tied = metric.place(scores, scores[position])
    better = int(above.sum())
    equal = int(tied.sum()) - 1
    ordered = 1 + int((scores > scores[position]).sum()) + int((scores[:position] == scores[position]).sum())
    expected = float(metric.expected_rr(np.array([better]), np.array([equal]))[0])
    return expected, ordered, better, equal


def compute(layout, z, menus, target):
    """Attribute each answered owner's displacement to competitors outside its admitted formula."""
    n = len(target.family)
    rr = {k: np.zeros(n) for k in (*rank.POLICIES, "within")}
    deterministic = {k: np.zeros(n, np.int64) for k in rr}
    alias_only = np.zeros(n, bool)
    known_rr = np.zeros(n)
    tie = np.zeros((n, len(rank.POLICIES)), bool)
    for i, answers in enumerate(target.offered):
        if not len(answers):
            continue
        begin, end = layout.route_off[i : i + 2]
        best = 0.0
        for position, group in zip(target.positions[i], target.groups[i], strict=True):
            j = begin + np.searchsorted(layout.slot[begin:end], position, side="right") - 1
            a, b = layout.slot[j : j + 2]
            reward, place, _, _ = reciprocal(z[0, a:b], position - a)
            if group == target.known[i]:
                known_rr[i] = reward
            if reward > best or not deterministic["within"][i]:
                best = reward
                deterministic["within"][i] = place
        rr["within"][i] = best
        alias_only[i] = target.known[i] not in target.groups[i]
        for j, (key, menu) in enumerate(menus.items()):
            found = np.flatnonzero(np.isin(menu.sid[i], answers))
            require(len(found) <= 1, "duplicate key in a signed order")
            if not len(found):
                continue
            pos = found[0]
            scores = menu.scores[i, menu.valid[i]]
            reward, place, better, equal = reciprocal(scores, pos)
            require(place == pos + 1, "address disagrees with ordered result")
            # The 128 prefix must contain the entire tie if it can earn any credit.
            if better < metric.MAX_RANK and better + equal + 1 == len(scores):
                require(
                    layout.offsets[i + 1] - layout.offsets[i] <= len(scores), "tie crosses issued boundary"
                )
            rr[key][i] = reward
            deterministic[key][i] = place
            tie[i, j] = equal > 0 and better < metric.MAX_RANK
    return rr, deterministic, known_rr, alias_only, tie


def breakdown(target, rr, det, known_rr, alias_only, tie, keep):
    def count(x):
        return int((x & keep).sum())

    offered = target.cells["offered"]
    intact = det["within"]
    result = dict(
        owners=int(keep.sum()),
        no_observation=count(target.cells["no_observation"]),
        no_menu=count(target.cells["no_menu"]),
        known_admitted=count(target.cells["known_admitted"]),
        not_indexed=count(~target.indexed),
        masked=count(target.indexed & ~target.visible),
        physical_search_miss=count(target.visible & ~offered),
        offered=count(offered),
        alternate_only=count(alias_only),
        known_rr=float(known_rr[keep].mean()),
        multi_alias=count(np.array([len(x) > 1 for x in target.offered])),
        orders={},
    )
    require(
        sum(result[k] for k in ("not_indexed", "masked", "physical_search_miss", "offered"))
        == result["owners"],
        "incomplete accounting",
    )
    for j, (key, pos) in enumerate(det.items()):
        paid = (pos >= 1) & (pos <= metric.MAX_RANK)
        exact = np.divide(1.0, pos, out=np.zeros_like(rr[key]), where=paid)
        result["orders"][key] = dict(
            expected_rr=float(rr[key][keep].mean()),
            ordered_rr=float(exact[keep].mean()),
            first=count(pos == 1),
            paid=count(paid),
            retained=count((pos > 0) & (pos <= rank.DEPTH)),
            pruned=count(offered & ((pos == 0) | (pos > rank.DEPTH))),
            outside25=count((pos > metric.MAX_RANK) & (pos <= rank.DEPTH)),
            lost_first=count((intact == 1) & (pos != 1)),
            lost_paid=count((intact > 0) & (intact <= metric.MAX_RANK) & ~paid),
            lost_credit=float((rr["within"] - rr[key])[keep].mean()),
            paid_ties=count(tie[:, j]) if j < tie.shape[1] else None,
        )
    return result


def assessment(role, target, work):
    rr, det, known, alias, tie = work
    cells = target.cells
    family = target.family
    details = {k: breakdown(target, rr, det, known, alias, tie, v) for k, v in cells.items() if v.any()}

    def historical(keep):
        masks = {k: v[keep] for k, v in cells.items() if (v & keep).any()}
        return system_grade.intervals(family[keep], masks, {k: v[keep] for k, v in rr.items()}, PAIRS)

    def direct(keep):
        delta = np.column_stack([rr[x] - rr[y] for x, y in PAIRS])[keep]
        point, band = round_grade.intervals(family[keep], delta[:, :, None], draws=8192)
        return {
            f"{x} - {y}": dict(
                delta=float(delta[:, j].mean()), ci95=point[j, 0].tolist(), simultaneous95=band[j, 0].tolist()
            )
            for j, (x, y) in enumerate(PAIRS)
        }

    if role == "history":
        result = dict(full=historical(cells["all"]), no_known_contact_family=historical(cells["outside"]))
    else:
        result = dict(contrasts={k: direct(v) for k, v in cells.items() if v.sum() >= 20})
    return dict(result, details=details, addresses=target.states)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=GRADE)
    role = p.parse_args().role
    root = issue.ROOT / role
    output = root / "grade.json"
    require(not output.exists() and not output.is_symlink(), "grade already issued")
    with usage.Scope() as scope:
        pins = closure()
        bank, layout, z, menus = rank.open_all(role, *pins[role])
        target = labels(bank, layout, menus)
        work = compute(layout, z, menus, target)
        result = assessment(role, target, work)
        doc = dict(
            schema="casmi.discovery.observed-grade.v1",
            role=role,
            pins=pins,
            issuer=data.digest(__file__),
            owner_axis=data.sha(bank.ids),
            families=data.sha(target.family),
            truth=data.sha(target.truth_key),
            allow_promotion=False,
            report=result,
            usage=usage.process(),
            scope=scope.report(),
        )
        rendered = json.dumps(doc, allow_nan=False, indent=2) + "\n"
        with output.open("x") as handle:
            handle.write(rendered)
        print("Grade", data.digest(output), flush=True)
        print(json.dumps(result["details"]["all"]), flush=True)
        if role == "history":
            print("Historical mixture", result["full"]["scores"]["exact"])
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
