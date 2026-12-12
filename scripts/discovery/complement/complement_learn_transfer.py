"""Which compact-training contrast transfers to deployment? No challenge spectra or answers."""

from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from casmi import receipt, usage
from casmi.chem import ELEMENT_MASSES
from scripts.discovery.complement_grammar import ROOT as GRAMMAR
from scripts.discovery.complement_learn import FEATURES, encode, feature_rows, offsets, terms
from scripts.discovery.complement_learn_fit import formula, labels, legal, packets, sample
from scripts.discovery.complement_learn_issue import corrected
from scripts.discovery.complement_learn_run import FIT, ROOT, models
from scripts.discovery.complement_search import Ends, Groups, connectors, ranges
from scripts.discovery.cross_source_index import SITES
from scripts.discovery.cross_source_judge import policy
from scripts.discovery.cross_source_mixed import Mixed
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.cross_source_search import internal_evidence, ion_axis
from scripts.discovery.far_proposer import N_BIN, SIGNAL, centroids, donor_cosines
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import drawings, require, sha
from scripts.discovery.far_proposer_judge import lock
from scripts.discovery.far_proposer_run import DEST
from scripts.discovery.far_proposer_stress import SOURCE, eligible, project_signal
from scripts.discovery.parent_rank_witness import cohorts

SIGNED = "946423a44b19e0468d3608b631a83b511bd2782ae4aa7610fc0d93de334bf942"


def rank(scores, pos, keep):
    require(pos.any() and np.all(keep[pos]), "bad witness axis")
    best = scores[:, pos].max(axis=1)
    return np.r_[keep.sum(), 1 + (scores[:, keep] > best[:, None] + 1e-8).sum(axis=1)]


def synthetic(t, ends, front, molecule, z, targets, x, y, gen, weights):
    total = float(molecule @ ELEMENT_MASSES)
    bins = (
        np.searchsorted(x, np.arange(int(x[-1]) + 1, dtype=np.float64)) if len(x) else np.empty(0, np.int64)
    )
    rows = legal(z, molecule, front, t.last, ends.k)
    left, k = ends.g[rows], ends.k[rows]
    correct = np.isin(left * len(t.lm) + k, list(targets))
    require(correct.sum() == len(targets), "missing synthetic class")
    features, base = feature_rows(t, left, k, z, total, x, y, bins, gen)
    scores = np.vstack(
        (base, base + weights[:, :FEATURES] @ features.T + weights[:, encode(t, left, k)].sum(axis=2))
    )
    ids, _ = sample(base, correct)
    return rank(scores[:, ids], correct[ids], np.ones(len(ids), bool)), rank(
        scores, correct, np.ones(len(base), bool)
    )


def projected(t, ends, spec, mgroup, molecule, scans, cosine, wins, weights):
    x, y = ion_axis(scans)
    centres = centroids(scans)
    donor = np.maximum.reduceat(cosine[spec.owners], spec.off)
    prior = spec.prior + 5 * np.sqrt(spec.mass / np.median(centres)) * donor
    mb = mgroup.rank(prior).best
    inside = np.concatenate(
        [internal_evidence(grid, x, y, w, loc, off) for grid, w, loc, off in spec.policy.sites]
    )
    gen = ends.gen.rank(inside - spec.penalty).best
    selected, n = ranges(ends.front, mgroup.mass, centres)
    triples, score = corrected(
        selected,
        n,
        centres,
        x,
        y,
        ends.front,
        ends.g,
        ends.k,
        t,
        mgroup.mass,
        mgroup.code,
        np.zeros_like(mb),
        gen,
        offsets(t, weights),
    )
    g, k, m = triples.T
    code = g * len(t.lm) + k
    exact = np.abs(mgroup.mass[m] + t.mass[g] + t.lm[k] - molecule @ ELEMENT_MASSES) < 1e-7
    eligible_all = np.ones(len(code), bool)
    for z, targets in wins.items():
        matched = exact & (mgroup.code[m] == z)
        hit = matched & np.isin(code, list(targets))
        support = set(map(int, code[hit]))
        if not support:
            continue
        yield (
            z,
            support,
            gen,
            x,
            y,
            {
                "measured_exact": rank(score, hit, matched),
                "measured_window": rank(score, hit, eligible_all),
                "final_class": rank(score + mb[m][None, :], hit, eligible_all),
            },
        )


def report(records):
    out = {}
    for key in records[0]:
        x = np.array([v[key] for v in records])
        r = x[:, 1:]
        rewards = np.where(r <= 25, 1 / r, 0.0)
        out[key] = {
            "n": len(x),
            "median_choices": float(np.median(x[:, 0])),
            "median_rank": np.median(r, axis=0).tolist(),
            "hit": (r <= 25).sum(axis=0).tolist(),
            "mrr": rewards.mean(axis=0).tolist(),
            "full_wins": int((rewards[:, 2] > rewards[:, 0]).sum()),
            "full_losses": int((rewards[:, 2] < rewards[:, 0]).sum()),
        }
    return out


def main():
    scope = usage.Scope()
    require(sha(ROOT / "grade.json") == SIGNED, "unknown policy")
    lock()
    owners, scans, idx, disjoint, train, _ = cohorts()
    ids = pl.read_parquet(SOURCE / "domains.parquet", columns=["molecule_id"])["molecule_id"].head(739)
    deployed, _ = eligible(ids, owners["molecule_id"])
    model = models(deployed)
    masks = sorted(
        np.unique(np.vstack(list(deployed.values())), axis=0), key=lambda m: -int((m & train).sum())
    )
    inventory = expanded()
    _, tables = policy()
    ends = Ends(tables, connectors(GRAMMAR))
    t = terms(ends, tables)
    gid, front = packets(ends, tables)
    axes = defaultdict(lambda: defaultdict(set))
    for q, i, k, z in labels():
        if not train[q]:
            axes[q][z].add(int(gid[i] * len(t.lm) + k))
    assignment = defaultdict(list)
    for q in axes:
        for i, m in enumerate(masks):
            if not np.any(m & train & ~disjoint[idx[q]]):
                assignment[i].append(q)
                break
    counts = {
        "owners": len(axes),
        "partitions": sum(map(len, axes.values())),
        "source_covered": sum(map(len, assignment.values())),
        "covered_partitions": sum(len(axes[q]) for selected in assignment.values() for q in selected),
    }
    print(counts, flush=True)
    with np.load(SITES) as z:
        sites = {k: z[k] for k in z}
    with np.load(DEST / SIGNAL[0]) as z:
        owner = z["owner"]
        matrix = sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=(len(owner), 4 * N_BIN))
    groups = scans.partition_by("molecule_id", maintain_order=True)
    common = []
    exact = []
    for i, selected in assignment.items():
        allowed = masks[i] & train
        require(all(not (allowed & ~disjoint[idx[q]]).any() for q in selected), "unremoved acquisition")
        require(not allowed[selected].any(), "control contamination")
        table = subset(*inventory, allowed)
        spec = Mixed(tables, sites, table)
        mg = Groups(spec.mass, spec.atom)
        weights = model[masks[i].tobytes()]
        with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
            path = Path(scratch) / "projected.npz"
            project_signal(matrix, owner, allowed, path)
            sim = donor_cosines(pl.concat([groups[q] for q in selected]), path)
        graphs = drawings(owners["smiles"].gather(selected))
        for q, graph, s in zip(selected, graphs, sim, strict=True):
            composition = formula(graph[0][:, 0], graph[0][:, 2])
            for z, support, gen, x, y, entry in projected(
                t, ends, spec, mg, composition, groups[q], s, axes[q], weights
            ):
                entry["sample"], entry["exhaustive"] = synthetic(
                    t, ends, front, composition, z, support, x, y, gen, weights
                )
                common.append(entry)
                exact.append(q)
    require(common, "no compatible control")
    counts["retained_owners"] = len(set(exact))
    counts["retained_partitions"] = len(exact)
    stats = report(common)
    print(counts, stats, flush=True)
    path = ROOT / "transfer.json"
    require(not path.exists(), "fresh output")
    doc = {
        "fit": FIT,
        "grade": SIGNED,
        "code": sha(Path(__file__)),
        "summary": stats,
        "support": counts,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(path, doc)
    print(sha(path), doc["usage"], doc["process"])


if __name__ == "__main__":
    main()
