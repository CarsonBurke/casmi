"""Conditional, after-lock decomposition of failed selections. Never emits candidate-level values."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from scipy import sparse

from casmi import receipt, usage
from casmi.chem import MetricKeys
from casmi.compile_cache import grant
from scripts.discovery.assembly_union_judge import closure
from scripts.discovery.complement_grammar import ROOT
from scripts.discovery.complement_judge import PROOF, Finder, verify
from scripts.discovery.complement_run import RESULT
from scripts.discovery.complement_search import Ends, Groups, bridge, connectors, ranges
from scripts.discovery.cross_source_index import SITES
from scripts.discovery.cross_source_judge import policy
from scripts.discovery.cross_source_mixed import Mixed
from scripts.discovery.cross_source_mixed_judge import projection
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.cross_source_search import internal_evidence, ion_axis
from scripts.discovery.far_panel_replay import RELEASE, bound, grade_rows, inputs, load
from scripts.discovery.far_proposer import N_BIN, SIGNAL, centroids, donor_cosines
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import drawings, require, sha
from scripts.discovery.far_proposer_judge import lock
from scripts.discovery.far_proposer_run import DEST
from scripts.discovery.far_proposer_stress import eligible, project_signal

GRADE = "197f8bacd477ee14813c30abe7e2ba9d1e90da0e28c5b527667022225b15c542"
EPS = 1e-8


@njit(cache=True)
def count(triples, energy, ge, gm, go, gx, gb, me, mm, mo, mx, mb, link_mass, score, exact, selected):
    """Count only atomically distinct derivations. Skip whole classes which cannot beat the witness."""
    higher, same, within, ties = 0, 0, 0, 0
    for r in range(len(energy)):
        if energy[r] < score - EPS:
            continue
        g, k, m = triples[r]
        exact_match = abs(gm[g] + link_mass[k] + mm[m] - exact) < 1e-7
        for a in range(go[g], go[g + 1]):
            upper = energy[r] + (ge[gx[a]] - gb[g])
            if upper < score - EPS:
                continue
            for b in range(mo[m], mo[m + 1]):
                diff = upper + (me[mx[b]] - mb[m]) - score
                if diff > EPS:
                    higher += 1
                    same += int(exact_match)
                    within += int(selected == r)
                elif abs(diff) <= EPS and selected == r:
                    ties += 1
    return higher, same, within, ties


def invert(group):
    ids = np.empty(len(group.order), np.int64)
    ids[group.order] = np.repeat(np.arange(len(group.rep)), np.diff(group.offset))
    return ids


def energies(spec, ends, measured, centres, scans, sim):
    x, y = ion_axis(scans)
    donors = np.maximum.reduceat(sim[spec.owners], spec.off)
    evidence = np.concatenate(
        [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in spec.policy.sites]
    )
    mg = measured.rank(spec.prior + 5 * np.sqrt(spec.mass / np.median(centres)) * donors)
    gg = ends.gen.rank(evidence - spec.penalty)
    intervals, n = ranges(ends.front, measured.mass, centres)
    groups, scores = bridge(
        intervals, n, centres, x, y, *ends.meta, measured.mass, measured.code, mg.best, gg.best
    )
    return groups, scores, gg, mg


def measure(spec, ends, mgroup, inverse, scans, similarity, parts, stored):
    centres = centroids(scans)
    groups, score, g, m = energies(spec, ends, mgroup, centres, scans, similarity)
    require(len(groups) == stored["families"] and score.max() == stored["extended_scores"][0], "score drift")
    gmap, mmap = inverse
    lm = ends.links["mass"].to_numpy()
    candidates = []
    for a, k, b in sorted(parts):
        ga, mb = gmap[a], mmap[b]
        (r,) = np.flatnonzero((groups[:, 0] == ga) & (groups[:, 1] == k) & (groups[:, 2] == mb))
        actual = score[r] + (g.energy[a] - g.best[ga]) + (m.energy[b] - m.best[mb])
        candidates.append((actual, r, g.group.mass[ga] + lm[k] + m.group.mass[mb]))
    val, r, mass = max(candidates)
    upper = max(score[x[1]] for x in candidates)

    def axes(z):
        return z.energy, z.group.mass, z.group.offset, z.group.order, z.best

    higher, same, within, ties = count(groups, score, *axes(g), *axes(m), lm, val, mass, r)
    boundary = stored["extended_scores"][-1]
    require(ties >= 1 and upper + EPS >= val and same <= higher, "inconsistent count")
    return {
        "witnesses": len(parts),
        "families_ahead": int((score > upper + EPS).sum()),
        "families_ahead_of_truth": int((score > val + EPS).sum()),
        "true_class_clears_25": int(upper > boundary + EPS),
        "truth_clears_25": int(val > boundary + EPS),
        "loss_to_own_class": float(upper - val),
        "loss_to_cut": float(boundary - val),
        "routes_ahead": higher,
        "same_mass_ahead": same,
        "within_best_route": within,
        "ties": ties,
    }


def winners(finder, panel, groups, flags, which):
    probes = []
    names = {}
    for q, graph in enumerate(drawings(panel["smiles"])):
        _, parts = finder.possible(graph, flags[which[q]], centroids(groups[q]))
        for (key, txt), triple in zip(finder.examples(parts), sorted(parts), strict=True):
            ix, _ = names.setdefault(key, (len(names), txt))
            probes.append((q, triple, ix))
    keys = MetricKeys().keys([s for _, s in names.values()], workers=grant())
    target = panel["truth_key"].to_numpy().astype("S14")
    routes = {}
    for q, route, ix in probes:
        if keys[ix] and keys[ix] == target[q]:
            routes.setdefault(q, []).append(route)
    require(len(routes) == 118, "lost legal witnesses")
    return routes


def margins(masks, panel, groups):
    fit = expanded()
    _, tables = policy()
    links = connectors(ROOT)
    ends = Ends(tables, links)
    with np.load(SITES) as archive:
        sites = {k: archive[k] for k in archive}
    flags, which = projection(*fit, masks)
    valid = winners(Finder(fit[0], tables, links), panel, groups, flags, which)
    locked = pl.read_parquet(RESULT / "matched-query.parquet")
    with np.load(DEST / SIGNAL[0]) as z:
        owner = z["owner"]
        matrix = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(owner), 4 * N_BIN))
    views = json.loads((RESULT / "issue.json").read_bytes())["outputs"]["matched"]["views"]
    out = {}
    for i, keep in enumerate(np.unique(masks, axis=0)):
        questions = [q for q in valid if which[q] == i]
        if not questions:
            continue
        table = subset(*fit, keep)
        remap = np.cumsum(flags[i] > 0) - 1
        require(table["drawing"].equals(fit[0]["drawing"].filter(pl.Series(flags[i] > 0))), "index mismatch")
        spec = Mixed(tables, sites, table)
        measured = Groups(spec.mass, spec.atom)
        inverse = (invert(ends.gen), invert(measured))
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            z = Path(tmp) / "spectra.npz"
            project_signal(matrix, owner, keep, z)
            require(sha(z) == views[i]["signal"], "wrong signal")
            sim = donor_cosines(pl.concat([groups[q] for q in questions]), z)
        for q, cosine in zip(questions, sim, strict=True):
            routes = [(j, k, remap[a]) for j, k, a in valid[q]]
            out[q] = measure(
                spec, ends, measured, inverse, groups[q], cosine, routes, locked.row(q, named=True)
            )
    return out


def summary(rows):
    info = {"n": len(rows)}
    if not rows:
        return info
    for field in rows[0]:
        x = np.asarray([r[field] for r in rows])
        info[field] = {
            "q25_median_q75": np.quantile(x, [0.25, 0.5, 0.75]).tolist(),
            "positive": int((x > EPS).sum()),
            "ge25": int((x >= 25).sum()),
        }
    return info


def run():
    scope = usage.Scope()
    require(sha(ROOT / "grade.json") == GRADE, "unchecked release")
    offers = verify()["matched"]
    lock()
    meta = bound(RELEASE)
    _, panel, _ = inputs(meta["population"])
    raw = load("query/test.parquet")
    groups = raw.partition_by("molecule_id", maintain_order=True)
    masks, _ = eligible(panel["opaque"], load("fit/owners.parquet")["molecule_id"])
    prior, independent, direct = closure(raw, panel)
    existing = prior | independent | direct
    natural = panel["naturally_absent"].to_numpy()
    require(existing.sum() == 173 and (existing & natural).sum() == 42, "assembly support drift")
    merged = grade_rows(offers["query_smiles"], panel) > 0
    extended = grade_rows(offers["query_extended"], panel) > 0
    entries = margins(masks["matched"], panel, groups)
    legal = np.isin(np.arange(len(panel)), list(entries))
    require(not np.any(extended & ~legal), "unaccounted successful route")
    result = {}
    for name, sel in {"all": np.ones(len(panel), bool), "natural": natural, "others": ~natural}.items():
        outside = sel & ~existing & legal
        novelty = {
            "new_keys": int(outside.sum()),
            "new_issued": int((outside & merged).sum()),
            "new_separate": int((outside & extended).sum()),
            "new_union": int((sel & (existing | legal)).sum()),
        }
        print(name, novelty)
        report = {}
        for label, mask in {
            "added": ~direct,
            "shared": direct,
            "new_union": ~existing,
            "added_missed": ~direct & ~extended,
            "issued": extended,
        }.items():
            rows = [v for q, v in entries.items() if sel[q] and mask[q]]
            report[label] = summary(rows)
            if label == "added":
                print(name, label, report[label])
        result[name] = {"beyond": novelty, "margins": report}
    doc = {
        "proof": PROOF,
        "grade": GRADE,
        "code": sha(Path(__file__)),
        "result": result,
        "usage": scope.report(),
        "process": usage.process(),
    }
    path = ROOT / "margin.json"
    require(not path.exists(), "already filled")
    receipt.write(path, doc)
    print(sha(path), doc["usage"], doc["process"])


if __name__ == "__main__":
    run()
