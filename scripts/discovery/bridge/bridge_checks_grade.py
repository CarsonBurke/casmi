"""Judge the frozen bridge controls and audit structural support without fitting or rescoring."""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import product as combinations
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import MetricKeys
from scripts.discovery import bridge_checks, bridge_checks_issue
from scripts.discovery.bridge_checks import first_rank, merged_groups, paired, structural_distance, summaries
from scripts.discovery.bridge_checks_issue import OUT, POLICIES
from scripts.discovery.far_panel import ROOT
from scripts.discovery.far_panel_replay import RELEASE, bound, load
from scripts.discovery.far_proposer import INDEX_SHA, centroids, product
from scripts.discovery.far_proposer_grammar import BASE, cuts, drawings, load_index, require, sha
from scripts.discovery.far_proposer_judge import ISSUED
from scripts.discovery.lineage import cached_bits

CONTROL = "6c53f5a69b567d0274e34b87407825a5d134db2c1a4963c0efd116ebd17c91ee"
REPORT = "bcb043e8d9d66a16de2b38a6427e9e1c7bb9112665b66865cc8eece124406534"


def read_bound(path, digest):
    require(sha(path) == digest, "unbound input")
    return json.loads(path.read_bytes())


def protected(panel, donors):
    """Verify the split by actual owner, identity, original spectrum, scaffold and fingerprint."""
    for key in ("family_id", "skeleton", "owner_id", "truth_key", "opaque"):
        require(set(panel[key]).isdisjoint(donors[key]), f"cross-role {key}")
    for key in ("closure", "scan_ids"):
        require(
            set(panel[key].explode(empty_as_null=False)).isdisjoint(donors[key].explode(empty_as_null=False)),
            f"cross-role {key}",
        )
    require((set(panel["scaffold"]) - {""}).isdisjoint(donors["scaffold"]), "shared scaffold")
    require(all(v["complete"].all() and v["approved"].all() for v in (panel, donors)), "ineligible")
    bits = cached_bits(pl.concat((panel["smiles"], donors["smiles"])))
    return structural_distance(bits[: len(panel)], bits[len(panel) :])


def roles():
    release = bound(RELEASE)
    info = read_bound(ROOT / "population.json", release["population"])
    path = ROOT / "population.parquet"
    require(receipt.file_digest(path) == info["population"], "population drift")
    source = pl.read_parquet(path)
    panel = source.filter("selected").sort("opaque")
    targets, fit = load("judge/targets.parquet"), load("fit/owners.parquet")
    require(len(panel) == panel["opaque"].n_unique() == panel["truth_key"].n_unique() == 739, "roster")
    for key in ("opaque", "truth_key", "regime", "naturally_absent"):
        require(targets[key].equals(panel[key]), f"target order {key}")
    donors = source.filter(pl.col("opaque").is_in(fit["molecule_id"].implode())).sort("opaque")
    require(donors["opaque"].equals(fit["molecule_id"]), "donor order")
    require(all(donors[key].equals(fit[key]) for key in ("smiles", "truth_key")), "donor identities")
    raw = load("query/test.parquet")
    require(panel["opaque"].equals(raw["molecule_id"].unique(maintain_order=True)), "scan order")
    return panel, targets["family"].to_numpy(), raw, protected(panel, donors)


def trace(panel, raw, table, heavy):
    """Reconstruct the full feasible witness set before matching the saved rankings.

    Look for reuse regardless of mass on either side of a cut. Structural tokens include
    atom elements and rooting, and ignore bond orders, hydrogens and charge.
    """
    by_side = defaultdict(list)
    minimum = {}
    owners = table["owners"].to_list()
    for i, key in enumerate(table["skeleton"]):
        by_side[key].append(i)
        minimum[key] = min(minimum.get(key, np.inf), min(heavy[k] for k in owners[i]))
    mass = table["mass"].to_numpy()
    parts = table["drawing"].to_list()
    repeated = []
    local, skeletal, gated = np.zeros((3, len(panel)), bool)
    proofs = []
    groups = raw.partition_by("molecule_id", maintain_order=True)
    for i, (mol, scans) in enumerate(zip(drawings(panel["smiles"]), groups, strict=True)):
        require(mol is not None, "unknown answer graph")
        tokens = set()
        pairs = set()
        size = len(mol[0])
        for cut in cuts(mol, judge=True):
            left, right = (side[1].tobytes() for side, _ in cut)
            for side, _ in cut:
                length, token = int(side[1][0]), side[1].tobytes()
                if length >= 4 and 2 * length >= size:
                    tokens.add(token)
                if size - length <= 2 and minimum.get(token, np.inf) - length <= 2:
                    local[i] = True
            for a, b in combinations(by_side.get(left, ()), by_side.get(right, ())):
                pairs.add((min(a, b), max(a, b)))
        repeated.append(tokens)
        skeletal[i] = bool(pairs)
        centres = centroids(scans)
        for a, b in sorted(pairs):
            # Independent direct error test, checked against the original witness totals.
            if (np.abs(centres - (mass[a] + mass[b])) <= np.maximum(0.005, 15e-6 * centres)).any():
                gated[i] = True
                proofs.append((i, a, b, product(parts[a], parts[b])))
    keys = MetricKeys().keys([row[-1] for row in proofs], require_cached=True)
    target = panel["truth_key"].to_numpy().astype("S14")
    require(np.all(np.char.str_len(target) == 14), "invalid identity")
    winning = [set() for _ in range(len(panel))]
    same_donor = np.zeros(len(panel), bool)
    for (i, a, b, _), key in zip(proofs, keys, strict=True):
        if key == target[i]:
            winning[i].add(a * len(parts) + b)
            if not set(owners[a]).isdisjoint(owners[b]):
                same_donor[i] = True
    return winning, repeated, local, same_donor, skeletal, gated, len(proofs)


def summarize(panel, family, closest, trace_data, routes, reference):
    winning, repeated, local, same, skeleton, mass, proofs = trace_data
    require(proofs == reference["mass_witnesses"], "mass discrepancy")
    require(sum(map(len, winning)) == reference["exact_witnesses"], "canonical discrepancy")
    canonical = np.asarray(list(map(bool, winning)))
    natural = panel["naturally_absent"].to_numpy()
    hidden = (panel["regime"] == "C3").to_numpy()
    require(np.all(~natural | hidden), "invalid role")
    ranks = {k: first_rank(v, winning) for k, v in routes.items()}
    require(np.all(~canonical | mass) and np.all(~mass | skeleton), "stage nesting")
    family_plus = merged_groups(family, repeated)
    results = {}
    for name, mask in {
        "all": np.ones(len(panel), bool),
        "natural": natural,
        "deleted": hidden & ~natural,
        "controls": ~hidden,
    }.items():
        rows = summaries(ranks, mask)
        for key in ("query", "placebo"):
            old = reference["graded"][key][name]
            require(rows["n"] == old["n"] and rows[key]["hits"] == old["hit"], "hit discrepancy")
            require(abs(rows[key]["rr"] - old["mrr25"]) < 1e-12, "RR discrepancy")
        for stage, sel in (("skeleton", skeleton), ("mass", mass), ("canonical", canonical)):
            require(int((mask & sel).sum()) == reference["coverage"][name][stage], "support discrepancy")
        rows["losses"] = {
            "structural": int(np.sum(mask & ~skeleton)),
            "mass": int(np.sum(mask & skeleton & ~mass)),
            "key": int(np.sum(mask & mass & ~canonical)),
            "rank": int(np.sum(mask & canonical & (ranks["query"] == 0))),
        }
        require(sum(rows["losses"].values()) + rows["query"]["hits"] == rows["n"], "unexplained loss")
        rows["subsets"] = {
            key: summaries(ranks, mask & sel)
            for key, sel in {
                "canonical": canonical,
                "local": local,
                "no_local": ~local,
                "same_donor_possible": same,
                "t_below_050": closest < 0.5,
                "t_below_050_no_local": (closest < 0.5) & ~local,
            }.items()
        }
        for key, groups in (("families", family), ("joined", family_plus)):
            paired_rows = paired(ranks["query"][mask], ranks["placebo"][mask], groups[mask])
            if key == "families":
                for metric in ("hit", "rr"):
                    paired_rows[metric]["p_adjusted"] = min(1.0, 8 * paired_rows[metric]["p"])
            rows[key] = paired_rows
        results[name] = rows
    return results


def main():
    scope = usage.Scope()
    meta = read_bound(OUT / "issue.json", CONTROL)
    require((meta["issued"], meta["release"], meta["index"]) == (ISSUED, RELEASE, INDEX_SHA), "arm drift")
    require(sha(Path(bridge_checks_issue.__file__)) == meta["source"], "issuer drift")
    require(sha(OUT / "routes.npz") == meta["routes"], "route drift")
    with np.load(OUT / "routes.npz") as arrays:
        routes = {k: arrays[k] for k in POLICIES}
        heavy = arrays["heavy"]
    reference = read_bound(BASE / "grade.json", REPORT)
    require(reference["issuer"] == ISSUED, "wrong grade")
    panel, family, raw, closest = roles()
    audit = trace(panel, raw, load_index(BASE, INDEX_SHA), heavy)
    result = summarize(panel, family, closest, audit, routes, reference)
    doc = {
        "control": CONTROL,
        "grade": REPORT,
        "code": [sha(Path(__file__)), sha(Path(bridge_checks.__file__))],
        "largest_t": float(closest.max()),
        "rows": result,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(OUT / "report.json", doc)
    print(sha(OUT / "report.json"), doc["largest_t"], doc["process"], doc["usage"])
    for name, row in result.items():
        print(name, *(row[key] for key in POLICIES), row["losses"], row["families"]["rr"])


if __name__ == "__main__":
    main()
