"""Post-lock class decision, structure decision and paid slots on the same eligible spectra."""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES
from scripts.discovery.complement_grammar import ROOT as INDEX
from scripts.discovery.complement_judge import Finder
from scripts.discovery.complement_learn import offsets, terms
from scripts.discovery.complement_learn_fit import formula
from scripts.discovery.complement_learn_issue import corrected
from scripts.discovery.complement_learn_judge import NAMES, frozen, verify_mask
from scripts.discovery.complement_learn_run import ROOT, models
from scripts.discovery.complement_learn_transfer import SIGNED, rank, report
from scripts.discovery.complement_learn_witness import Label
from scripts.discovery.complement_margin import invert, winners
from scripts.discovery.complement_search import Ends, Groups, composed, connectors, ordered_triples, ranges
from scripts.discovery.cross_source_index import SITES
from scripts.discovery.cross_source_judge import policy
from scripts.discovery.cross_source_mixed import Mixed
from scripts.discovery.cross_source_mixed_judge import projection
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.cross_source_search import internal_evidence, ion_axis
from scripts.discovery.far_panel_replay import RELEASE, bound, grade_rows, inputs, load
from scripts.discovery.far_proposer import N_BIN, SIGNAL, centroids, donor_cosines, windows
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import drawings, require, sha
from scripts.discovery.far_proposer_judge import lock
from scripts.discovery.far_proposer_run import DEST
from scripts.discovery.far_proposer_stress import eligible, project_signal


def classes(spec, ends, g, m, triples, energy, gid, mid, record):
    used = set()
    groups = set()
    for score, a, k, b in ordered_triples(triples, energy, g, m):
        key = composed(spec.primitives[a], ends.drawn[k], spec.drawing[b])
        if key in used:
            continue
        require(abs(record[len(used)] - score) < 1e-8, "wrong archived energy")
        used.add(key)
        groups.add((gid[a], k, mid[b]))
        if len(used) == 25:
            break
    require(len(used) == len(record), "archived shape")
    return len(groups)


def actual(spec, ends, g, m, triples, score, gid, mid, record, correct):
    group = np.zeros(len(triples), bool)
    selected = []
    for a, k, b in correct:
        rows = (triples[:, 0] == gid[a]) & (triples[:, 1] == k) & (triples[:, 2] == mid[b])
        (i,) = np.flatnonzero(rows)
        group[i] = True
        selected.append(score[:, i] + (g.energy[a] - g.best[gid[a]]) + (m.energy[b] - m.best[mid[b]]))
    val = np.max(selected, axis=0)
    high = score[:, group].max(axis=1)
    saved = [record[n + "_scores"] for n in NAMES]
    nclasses = np.array(
        [classes(spec, ends, g, m, triples, e, gid, mid, w) for e, w in zip(score, saved, strict=True)]
    )
    cut = np.array([x[-1] if len(x) == 25 else -np.inf for x in saved])
    class_r = rank(score, group, np.ones(len(triples), bool))
    return class_r, nclasses, high >= cut - 1e-8, val >= cut - 1e-8, high - val


def analysis(entries, issued, who):
    output = {}
    for name, mask in who.items():
        subset = {q: v for q, v in entries.items() if mask[q]}
        r, distinct, top, energy, drop = map(np.stack, zip(*subset.values(), strict=True))
        stats = report([{"class": item} for item in r])["class"]
        stats.update(
            {
                "n": len(subset),
                "distinct": np.median(distinct, axis=0).tolist(),
                "distinct_mean": distinct.mean(axis=0).tolist(),
                "clearing_best_class": top.sum(axis=0).tolist(),
                "clearing_best_product": energy.sum(axis=0).tolist(),
                "loss_to_sibling": (drop > 1e-7).sum(axis=0).tolist(),
                "paid": (issued[:, mask] > 0).sum(axis=1).tolist(),
            }
        )
        output[name] = stats
    return output


def main():
    scope = usage.Scope()
    require(sha(ROOT / "grade.json") == SIGNED, "changed read")
    lock()
    offers, proof = frozen()
    frame = offers["matched"]["query"]
    meta = bound(RELEASE)
    _, panel, _ = inputs(meta["population"])
    scans = load("query/test.parquet").partition_by("molecule_id", maintain_order=True)
    roles, _ = eligible(panel["opaque"], load("fit/owners.parquet")["molecule_id"])
    verify_mask(roles, proof)
    weights = models(roles)
    answers = np.asarray(
        [grade_rows(frame.select("molecule_id", pl.col(n).alias("smiles")), panel) for n in NAMES]
    )
    masks = roles["matched"]
    fit = expanded()
    _, tables = policy()
    links = connectors(INDEX)
    label = Label(tables, links)
    ends = Ends(tables, links)
    t = terms(ends, tables)
    gid = invert(ends.gen)
    flags, which = projection(*fit, masks)
    correct = winners(Finder(fit[0], tables, links), panel, scans, flags, which)
    with np.load(SITES) as z:
        sites = {k: z[k] for k in z}
    with np.load(DEST / SIGNAL[0]) as z:
        owner = z["owner"]
        matrix = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(owner), 4 * N_BIN))
    broad = {}
    for q, graph in enumerate(drawings(panel["smiles"])):
        total = float(formula(graph[0][:, 0], graph[0][:, 2]) @ ELEMENT_MASSES)
        centre = centroids(scans[q])
        if not (abs(total - centre) <= windows(centre)).any():
            continue
        wins = defaultdict(set)
        for a, k, z in label.cuts(graph):
            wins[z].add(int(gid[a] * len(t.lm) + k))
        if wins:
            broad[q] = (total, wins)
    records = []
    checked = set()
    exact = {}
    for i, mask in enumerate(np.unique(masks, axis=0)):
        batch = sorted(q for q in set(broad) | set(correct) if which[q] == i)
        if not batch:
            continue
        table = subset(*fit, mask)
        map_row = np.cumsum(flags[i] > 0) - 1
        spec = Mixed(tables, sites, table)
        mg = Groups(spec.mass, spec.atom)
        mid = invert(mg)
        model = offsets(t, weights[mask.tobytes()])
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "bank.npz"
            project_signal(matrix, owner, mask, path)
            cos = donor_cosines(pl.concat([scans[q] for q in batch]), path)
        for q, sim in zip(batch, cos, strict=True):
            raw = scans[q]
            centre = centroids(raw)
            x, y = ion_axis(raw)
            internal = np.concatenate(
                [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in spec.policy.sites]
            )
            g = ends.gen.rank(internal - spec.penalty)
            m = mg.rank(
                spec.prior
                + 5 * np.sqrt(spec.mass / np.median(centre)) * np.maximum.reduceat(sim[spec.owners], spec.off)
            )
            blocks, n = ranges(ends.front, mg.mass, centre)
            triples, scores = corrected(
                blocks,
                n,
                centre,
                x,
                y,
                ends.front,
                ends.g,
                ends.k,
                t,
                mg.mass,
                mg.code,
                m.best,
                g.best,
                model,
            )
            saved = frame.row(q, named=True)
            require(len(triples) == saved["families"], "search changed")
            if q in broad:
                total, wins = broad[q]
                a, k, b = triples.T
                right = abs(t.mass[a] + t.lm[k] + mg.mass[b] - total) < 1e-7
                for z, targets in wins.items():
                    hit = right & (mg.code[b] == z) & np.isin(a * len(t.lm) + k, list(targets))
                    if not hit.any():
                        continue
                    records.append({"class": rank(scores, hit, np.ones(len(triples), bool))})
                    checked.add(q)
            if q in correct:
                possible = [(a, k, map_row[b]) for a, k, b in correct[q]]
                exact[q] = actual(spec, ends, g, m, triples, scores, gid, mid, saved, possible)
    natural = panel["naturally_absent"].to_numpy()
    outcome = analysis(
        exact, answers, {"all": np.ones(len(panel), bool), "natural": natural, "other": ~natural}
    )
    summary = {
        "raw": len(broad),
        "raw_partitions": sum(len(x) for _, x in broad.values()),
        "covered": len(checked),
        "training_criterion": report(records),
        "canon": outcome,
    }
    path = ROOT / "scope.json"
    require(not path.exists(), "fresh output")
    receipt.write(
        path,
        {
            "grade": SIGNED,
            "code": sha(Path(__file__)),
            "result": summary,
            "usage": scope.report(),
            "process": usage.process(),
        },
    )
    print(sha(path), summary, usage.process())


if __name__ == "__main__":
    main()
