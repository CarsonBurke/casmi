"""Fresh matched M0 versus M0+M1 chimeras with identity-before-budget admission.

Generation/admission never receives truth. Reach labels enter only publication.
All raw products receive uniform metric IDs; old IK/metric overlaps and duplicate
identities are removed before deterministic 299 admission. Each admitted model
representative retains actual seed/cut/core/substituent/donor route provenance.
"""

from __future__ import annotations

import argparse
import bisect
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import platform
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger, rdBase

from casmi.chem import hill, metric_key, mol_formula_and_mass, parse_formula
from casmi.generate.repair import _limit_heap
from casmi.structure.skeleton import skeleton_digest
from casmi.studies.chimera_candidates import prepare_tasks
from casmi.studies.chimera_reach import (
    ROOT,
    SHORT,
    VOCAB,
    Substituent,
    capped_submol,
    combine,
    counts,
    cuts,
    vocabulary,
)
from casmi.studies.chimera_reach import (
    prepare as prepare_reach,
)
from casmi.studies.chimera_readout import atomic_json, atomic_parquet, bind, digest, verify

OUT = ROOT / "data/tmp/refactor_20261107/chimera_one_site"
POLICIES = {"m0_299": ("M0",), "m01_299": ("M0", "M1")}
KS = (5, 10, 20)
PROTOCOL = {
    "version": "fresh-one-site-metric-before-budget-v1", "budget": 299, "top_k": list(KS),
    "mechanisms": {"M0": "existing substituted anchor", "M1": "one adjacent aromatic-bond neighbor with H"},
    "mass_ppm": 10., "formulas": "top two candidate-predicted formulas; never truth",
    "local_pool": "frozen top20 generation; source-local top50 A3/top20 v12 plus top8 analogs sim>=.35",
    "identity": "uniform metric_key for every raw SMILES; old IK/metric overlap removed before budget",
    "representative": "sort(min allowed seed rank,SMILES); greedy unique IK and metric key",
    "admission": "sort(min allowed seed rank,IK,SMILES); first299; K5/10 are frozen top20 prefixes",
    "provenance": "all enumerated one-site routes; separate from model features",
}
ROUTE_SCHEMA = {
    "qid": pl.UInt32, "scope": pl.String, "smiles": pl.String, "route_id": pl.String,
    "mechanism": pl.String, "seed_rank": pl.UInt32, "seed_ik14": pl.String,
    "seed_smiles_ik14": pl.String, "seed_smiles": pl.String,
    "seed_mass": pl.Float64, "core_smiles": pl.String, "core_mass": pl.Float64,
    "core_parent_atoms": pl.List(pl.UInt32), "removed_parent_atoms": pl.List(pl.UInt32),
    "cut_root_parent": pl.UInt32, "cut_anchor_parent": pl.UInt32, "attachment_parent": pl.UInt32,
    "attachment_core": pl.UInt32, "removed_group_smiles": pl.String, "group_id": pl.String,
    "new_group_smiles": pl.String, "new_group_delta_mass": pl.Float64,
    "removed_group_delta_mass": pl.Float64, "product_mass_shift": pl.Float64,
    "product_mapped_smiles": pl.String,
}
GROUP_SCHEMA = {"qid": pl.UInt32, "scope": pl.String, "group_id": pl.String, "smiles": pl.String,
                "delta_mass": pl.Float64, "local": pl.Boolean, "common": pl.Boolean, "donors_json": pl.String}
CORE_SCHEMA = {"qid": pl.UInt32, "ik14": pl.String, "smiles": pl.String,
               "formula": pl.String, "mono": pl.Float64, "query_mass": pl.Float64}
PRODUCT_SCHEMA = {"qid": pl.UInt32, "scope": pl.String, "smiles": pl.String,
                  "formula": pl.String, "mono": pl.Float64, "ik14": pl.String,
                  "M0": pl.UInt32, "M1": pl.UInt32, "metric_key": pl.String, "eligible_new": pl.Boolean}


def stable(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def group_key(smiles):
    if not smiles:
        return "hydrogen"
    rw = Chem.RWMol(Chem.MolFromSmiles(smiles))
    dummy = rw.AddAtom(Chem.Atom(0))
    rw.AddBond(0, dummy, Chem.BondType.SINGLE)
    return Chem.MolToSmiles(rw, isomericSmiles=False)


@lru_cache(maxsize=65536)
def official(smiles):
    key = metric_key(smiles)
    if key is None:
        raise ValueError(f"uniform metric canonicalization failed: {smiles}")
    return key


@lru_cache(maxsize=65536)
def skeleton(smiles):
    return skeleton_digest(smiles) or None  # 0: no skeleton


def groups_with_donors(local):
    groups = vocabulary([d["smiles"] for d in local])
    providers = {group_key(""): [{"source": "vocabulary", "label": "H"}]}
    for s in VOCAB:
        g = Substituent.from_mol(Chem.MolFromSmiles(s))
        providers.setdefault(group_key(g.smiles), []).append({"source": "vocabulary", "smiles": s})
    for donor in local:
        mol = Chem.MolFromSmiles(donor["smiles"])
        if mol is None:
            continue
        for cut in cuts(mol):
            try:
                fragment, mapping = capped_submol(mol, set(cut.atoms), (cut.root,))
                g = Substituent.from_mol(fragment, mapping[cut.root], local=True)
            except (ValueError, RuntimeError):
                continue
            record = donor | {"cut_root": cut.root, "cut_anchor": cut.anchor, "atoms": sorted(cut.atoms)}
            providers.setdefault(group_key(g.smiles), []).append(record)
    table = []
    for g in groups:
        key = group_key(g.smiles)
        donors = {stable(p): p for p in providers.get(key, [])}
        table.append({"group_id": stable(key), "smiles": g.smiles, "delta_mass": g.mass,
                      "local": g.local, "common": g.common,
                      "donors_json": json.dumps([donors[k] for k in sorted(donors)], separators=(",", ":"))})
    return groups, table


def generate(task):
    """Only one-cut cores and single mass lookup; no two-site pair table."""
    groups, group_rows = groups_with_donors(task["local"])
    index = sorted((g.mass, i) for i, g in enumerate(groups))
    masses = [m for m, _ in index]
    tolerance = task["mass"] * 1e-5
    products, routes = {}, []
    formula_set = set(task["formulas"])
    attempts = 0
    for rank, seed in enumerate(task["seeds"], 1):
        mol = Chem.MolFromSmiles(seed)
        if mol is None:
            continue
        seed_mass = mol_formula_and_mass(mol)[1]
        seed_smiles_ik = Chem.MolToInchiKey(mol)[:14]
        seed_ik = task.get("seed_ik14", [])[rank - 1] if task.get("seed_ik14") else seed_smiles_ik
        for cut in cuts(mol):
            keep = set(range(mol.GetNumAtoms())) - cut.atoms
            try:
                core, mapping = capped_submol(mol, keep, (cut.anchor,))
                removed, removed_map = capped_submol(mol, set(cut.atoms), (cut.root,))
                removed_group = Substituent.from_mol(removed, removed_map[cut.root]).smiles
            except (ValueError, RuntimeError):
                continue
            anchor = mapping[cut.anchor]
            sites = [(anchor, "M0")]
            a = core.GetAtomWithIdx(anchor)
            if a.GetIsAromatic():
                sites.extend((n.GetIdx(), "M1") for n in a.GetNeighbors()
                             if core.GetBondBetweenAtoms(anchor, n.GetIdx()).GetIsAromatic() and n.GetTotalNumHs() > 0)
            base = counts(core)
            core_mass = mol_formula_and_mass(core)[1]
            target = task["mass"] - core_mass
            lo, hi = bisect.bisect_left(masses, target - tolerance), bisect.bisect_right(masses, target + tolerance)
            inverse = {new: old for old, new in mapping.items()}
            for site, mechanism in sites:
                for _, i in index[lo:hi]:
                    g = groups[i]
                    predicted = base.copy()
                    predicted.update(dict(g.delta))
                    if any(v < 0 for v in predicted.values()) or hill(predicted) not in formula_set:
                        continue
                    attempts += 1
                    product = combine(core, (site,), (g,))
                    if product is None:
                        continue
                    formula, mono = mol_formula_and_mass(product)
                    if hill(parse_formula(formula)) not in formula_set or abs(mono - task["mass"]) > tolerance:
                        continue
                    smiles = Chem.MolToSmiles(product, isomericSmiles=False)
                    row = products.setdefault(smiles, {"smiles": smiles, "formula": formula, "mono": mono,
                                                      "ik14": Chem.MolToInchiKey(product)[:14], "M0": None, "M1": None})
                    row[mechanism] = min(row[mechanism] or rank, rank)
                    marked_core = Chem.Mol(core)
                    marked_core.GetAtomWithIdx(site).SetAtomMapNum(1)
                    mapped = Chem.Mol(product)
                    for atom in mapped.GetAtoms():
                        j = atom.GetIdx()
                        atom.SetAtomMapNum(inverse[j] + 1 if j < core.GetNumAtoms() else 10000 + j - core.GetNumAtoms())
                    route = {"smiles": smiles, "mechanism": mechanism, "seed_rank": rank, "seed_ik14": seed_ik,
                        "seed_smiles_ik14": seed_smiles_ik,
                        "seed_smiles": seed, "seed_mass": seed_mass,
                        "core_smiles": Chem.MolToSmiles(marked_core, isomericSmiles=False), "core_mass": core_mass,
                        "core_parent_atoms": sorted(keep), "removed_parent_atoms": sorted(cut.atoms),
                        "cut_root_parent": cut.root, "cut_anchor_parent": cut.anchor,
                        "attachment_parent": inverse[site], "attachment_core": site,
                        "removed_group_smiles": removed_group, "group_id": group_rows[i]["group_id"],
                        "new_group_smiles": g.smiles, "new_group_delta_mass": g.mass,
                        "removed_group_delta_mass": seed_mass - core_mass, "product_mass_shift": mono - seed_mass,
                        "product_mapped_smiles": Chem.MolToSmiles(mapped, isomericSmiles=False)}
                    route["route_id"] = stable(route)
                    routes.append(route)
    for row in products.values():
        row["metric_key"] = official(row["smiles"])
        if len(row["ik14"]) != 14:
            raise ValueError(f"raw generated structure lacks an IK14: {row['smiles']}")
    routes = list({r["route_id"]: r for r in routes}.values())
    return list(products.values()), routes, group_rows, {"mass_matches": attempts, "groups": len(groups)}


def old_identity_filter(products, old):
    """Label-free necessary-condition prefilter before exact old metric keys."""
    old_ik = {r["ik14"] for r in old}
    use = [r for r in products if r["ik14"] not in old_ik]
    wanted = {(hill(parse_formula(r["formula"])), skeleton(r["smiles"])) for r in use}
    wanted_formulas = {f for f, _ in wanted}
    old_keys = set()
    for row in old:
        formula = hill(parse_formula(row["formula"]))
        if formula in wanted_formulas and (formula, skeleton(row["smiles"])) in wanted:
            old_keys.add(official(row["smiles"]))
    kept = [r for r in use if r["metric_key"] not in old_keys]
    return kept, {"old_ik_removed": len(products) - len(use), "old_metric_removed": len(use) - len(kept),
                  "old_metric_keys_compared": len(old_keys)}


def admit(products, mechanisms, k, budget=299):
    rows = []
    for row in products:
        ranks = [row[m] for m in mechanisms if row[m] is not None and row[m] <= k]
        if ranks:
            rows.append(row | {"seed_rank": min(ranks)})
    # The representative rule precedes both identity exclusions and budget.
    rows.sort(key=lambda r: (r["seed_rank"], r["smiles"]))
    seen_ik, seen_metric, unique_rows = set(), set(), []
    ik_collisions = metric_duplicates = 0
    for row in rows:
        if row["ik14"] in seen_ik:
            ik_collisions += 1
            continue
        seen_ik.add(row["ik14"])
        if row["metric_key"] in seen_metric:
            metric_duplicates += 1
            continue
        seen_metric.add(row["metric_key"])
        unique_rows.append(row)
    unique_rows.sort(key=lambda r: (r["seed_rank"], r["ik14"], r["smiles"]))
    return unique_rows[:budget], {"eligible_raw": len(rows), "ik_duplicates": ik_collisions,
                                 "metric_duplicates": metric_duplicates, "unique_before_budget": len(unique_rows)}


def donor_maps(args):
    top = (pl.read_parquet(args.shortlist, columns=["qid", "ik14", "smiles", "rank_score"])
           .sort(["qid", "rank_score", "ik14"], descending=[False, True, False]).group_by("qid", maintain_order=True).head(50))
    analogs = (pl.read_parquet(args.analogs).filter(pl.col("sim") >= .35)
               .sort(["qid", "sim"], descending=[False, True]).group_by("qid", maintain_order=True).head(8))
    structures = (pl.scan_parquet(args.structures).filter(pl.col("mol_id").is_in(analogs["mol_id"].implode()))
                  .select("mol_id", "smiles").collect().cast({"mol_id": pl.Int64}))
    analogs = analogs.join(structures, on="mol_id").sort(
        ["qid", "sim", "mol_id"], descending=[False, True, False])
    result = {}
    tables = [("a3", top)]
    if args.stage == "reach":
        tables.append(("v12", pl.read_parquet(args.v12 / "top20.parquet").sort("qid", "r")))
    for scope, table in tables:
        mapping = {}
        for r in table.to_dicts():
            rows = mapping.setdefault(r["qid"], [])
            rows.append({"source": "shortlist", "smiles": r["smiles"],
                "source_id": str(r.get("ik14", "")), "source_rank": r.get("r", len(rows) + 1)})
        for r in analogs.to_dicts():
            mapping.setdefault(r["qid"], []).append({"source": "spectral_analog", "smiles": r["smiles"],
                "source_id": str(r["mol_id"]), "similarity": r["sim"]})
        result[scope] = mapping
    return result


def tasks_and_truths(args):
    if args.stage == "reach":
        raw, truths = prepare_reach(args)
        truths = [r for r in truths if r["scope"] == "v12_absent_pub_C3" or r["pool"] in ("pub", "np")]
        targets = {(r["scope"], r["qid"]) for r in truths}
        raw = [r for r in raw if r[:2] in targets]
    else:
        raw, _ = prepare_tasks(args)
        raw = [("c3_all", *r[1:]) for r in raw]
        truths = []
    donors = donor_maps(args)
    short = pl.read_parquet(args.shortlist, columns=["qid", "ik14", "smiles", "formula"])
    old_a3 = {q[0]: t.to_dicts() for q, t in short.group_by("qid")}
    v12_ids = [r[1] for r in raw if r[0] == "v12_absent_pub_C3"]
    old_v12 = (pl.scan_parquet(args.v12_pool).filter(pl.col("qid").is_in(v12_ids))
               .select("qid", "ik14", "smiles", "formula").collect()) if v12_ids else pl.DataFrame()
    old_v12_map = {q[0]: t.to_dicts() for q, t in old_v12.group_by("qid")} if len(old_v12) else {}
    tasks = []
    for scope, qid, seeds, local, mass, formulas, _ in raw:
        source = "v12" if scope == "v12_absent_pub_C3" else "a3"
        local_records = sorted(donors[source].get(qid, []), key=stable)
        if set(local) != {r["smiles"] for r in local_records}:
            raise ValueError(f"donor provenance does not match frozen local pool: {scope}:{qid}")
        old_rows = old_v12_map[qid] if source == "v12" else old_a3[qid]
        seed_ids = []
        for smiles in seeds:
            ids = sorted({r["source_id"] for r in local_records
                          if r["source"] == "shortlist" and r["smiles"] == smiles and r["source_id"]})
            ids = ids or sorted({r["ik14"] for r in old_rows if r["smiles"] == smiles})
            if not ids:
                raise ValueError(f"seed lacks its source candidate identity: {scope}:{qid}")
            seed_ids.append(ids[0])
        tasks.append({"scope": scope, "qid": qid, "seeds": seeds, "local": local_records,
                      "seed_ik14": seed_ids, "mass": mass, "formulas": sorted(formulas),
                      "old": sorted(old_rows, key=lambda r: (r["ik14"], r["smiles"]))})
    return tasks, truths


def worker(work):
    task, binding, out = work
    RDLogger.DisableLog("rdApp.*")
    started = time.monotonic()
    products, routes, groups, diagnostic = generate(task)
    raw_products = products
    raw_count = len(products)
    raw_metric_count = len({p["metric_key"] for p in products})
    ik_metrics = {}
    for p in products:
        ik_metrics.setdefault(p["ik14"], set()).add(p["metric_key"])
    products, overlap = old_identity_filter(products, task["old"])
    selected, admission = {}, {}
    for policy, mechanisms in POLICIES.items():
        for k in KS:
            rows, diag = admit(products, mechanisms, k)
            selected[f"{policy}:{k}"] = rows
            admission[f"{policy}:{k}"] = diag
    ident = f"{task['scope']}_{task['qid']}"
    route_path, group_path = out / "parts" / f"{ident}.routes.parquet", out / "parts" / f"{ident}.groups.parquet"
    product_path = out / "parts" / f"{ident}.products.parquet"
    common = {"qid": task["qid"], "scope": task["scope"]}
    atomic_parquet(route_path, pl.DataFrame([common | r for r in routes], schema=ROUTE_SCHEMA))
    atomic_parquet(group_path, pl.DataFrame([common | r for r in groups], schema=GROUP_SCHEMA))
    eligible = {r["smiles"] for r in products}
    atomic_parquet(product_path, pl.DataFrame([common | r | {"eligible_new": r["smiles"] in eligible}
                                               for r in raw_products], schema=PRODUCT_SCHEMA))
    record = {"complete": True, "binding": binding, **common, "selected": selected, "admission": admission,
              "query_mass": task["mass"], "outputs": bind([route_path, group_path, product_path]),
              "diagnostic": {**common, "seconds": time.monotonic() - started, "raw_products": raw_count,
                             "raw_distinct_metric_keys": raw_metric_count,
                             "IK_distinct_metric_collisions": sum(max(0, len(v) - 1) for v in ik_metrics.values()),
                             "remaining_products": len(products), "routes": len(routes), **diagnostic, **overlap}}
    atomic_json(out / "parts" / f"{ident}.json", record)
    return record


def summarize(records, truths):
    target = pl.DataFrame(truths)
    reports = []
    for scope, pool in (("v12_absent_pub_C3", "pub"), ("a3_absent_C3", "pub"), ("a3_absent_C3", "np")):
        q = target.filter((pl.col("scope") == scope) & (pl.col("pool") == pool))
        if not len(q):
            continue
        for k in KS:
            hits = {}
            for policy in POLICIES:
                ids, ikids, n = set(), set(), []
                for r in records:
                    if r["scope"] != scope or r["qid"] not in set(q["qid"]):
                        continue
                    truth = q.filter(pl.col("qid") == r["qid"]).row(0, named=True)
                    selected = r["selected"][f"{policy}:{k}"]
                    n.append(len(selected))
                    if any(x["ik14"] == truth["truth_ik14"] for x in selected):
                        ikids.add(r["qid"])
                    if any(x["metric_key"] == truth["truth_key"] for x in selected):
                        ids.add(r["qid"])
                hits[policy] = ids
                reports.append({"scope": scope, "pool": pool, "top_k": k, "policy": policy,
                    "queries": len(q), "ik_recovered": len(ikids), "metric_recovered": len(ids),
                    "metric_reach": len(ids) / len(q), "mean_candidates": float(np.mean(n)),
                    "median_candidates": float(np.median(n)), "max_candidates": max(n, default=0),
                    "recovered_qids": sorted(ids)})
            reports[-1].update(overlap_recovered=len(hits["m0_299"] & hits["m01_299"]),
                               marginal_recovered=sorted(hits["m01_299"] - hits["m0_299"]),
                               lost_recovered=sorted(hits["m0_299"] - hits["m01_299"]))
    return reports


def publish(args, tasks, truths, bindings):
    records = []
    for task in tasks:
        ident = f"{task['scope']}_{task['qid']}"
        path = args.out / "parts" / f"{ident}.json"
        if not path.exists():
            return
        record = json.loads(path.read_text())
        if record["binding"] != bindings[ident]:
            raise ValueError(f"stale checkpoint {ident}")
        verify(record["outputs"])
        records.append(record)
    with (args.out / ".publish.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for policy in POLICIES:
            destination = args.out / policy
            destination.mkdir(exist_ok=True)
            rows = [{"qid": r["qid"], **{c: x[c] for c in ("ik14", "smiles", "formula", "mono")},
                     "query_mass": r["query_mass"]} for r in records for x in r["selected"][f"{policy}:20"]]
            provenance = [{"scope": r["scope"], "qid": r["qid"], "policy": policy,
                           **{c: x[c] for c in ("ik14", "metric_key", "seed_rank")}}
                          for r in records for x in r["selected"][f"{policy}:20"]]
            # Reach scopes intentionally overlap qids; model exports are C3-only.
            if args.stage == "c3":
                model_rows = pl.DataFrame(rows, schema=CORE_SCHEMA).sort("qid", "ik14")
                if model_rows.select("qid", "ik14").is_duplicated().any() \
                        or (model_rows.group_by("qid").len()["len"].max() or 0) > 299:
                    raise ValueError("model export violates identity/budget contract")
                atomic_parquet(destination / "new_rows.parquet", model_rows)
                atomic_parquet(destination / "provenance.parquet", pl.DataFrame(provenance).cast(
                    {"qid": pl.UInt32, "seed_rank": pl.UInt32}).sort("qid", "ik14"))
        for kind in ("routes", "groups", "products"):
            paths = [str(args.out / "parts" / f"{r['scope']}_{r['qid']}.{kind}.parquet") for r in records]
            pl.scan_parquet(paths).sink_parquet(args.out / f"{kind}.parquet")
        atomic_parquet(args.out / "diagnostics.parquet", pl.DataFrame([r["diagnostic"] for r in records]))
        report = {"complete": True, "protocol": PROTOCOL, "queries": len(tasks),
                  "source_sha256": digest(Path(__file__)), "results": summarize(records, truths) if truths else [],
                  "bindings": bind([args.out / "manifest.json"]),
                  "total_worker_seconds": sum(r["diagnostic"]["seconds"] for r in records),
                  "policy_candidates": {p: sum(len(r["selected"][f"{p}:20"]) for r in records) for p in POLICIES}}
        if truths:
            atomic_parquet(args.out / "truths.parquet", pl.DataFrame(truths))
            if len(report["results"]):
                pl.DataFrame(report["results"]).drop("recovered_qids", "marginal_recovered", "lost_recovered").write_csv(args.out / "reach.csv")
        report["outputs"] = bind([args.out / f"{kind}.parquet" for kind in ("routes", "groups", "products", "diagnostics")]
                                  + [destination / name for destination in (args.out / p for p in POLICIES)
                                     for name in ("new_rows.parquet", "provenance.parquet") if (destination / name).exists()]
                                  + [args.out / name for name in ("truths.parquet", "reach.csv") if (args.out / name).exists()])
        atomic_json(args.out / "report.json", report)
        print(json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["reach", "c3"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--v12", type=Path, default=ROOT / "data/tmp/v12/reach")
    ap.add_argument("--v12-pool", type=Path, default=ROOT / "data/eval_v2g/pool.parquet")
    ap.add_argument("--analogs", type=Path, default=ROOT / "data/eval_v2/analogs_rows.parquet")
    ap.add_argument("--structures", type=Path, default=ROOT / "data/corpus/structures.parquet")
    ap.add_argument("--pools", nargs="+", default=["np", "pub", "e180"])
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.shard < args.shards:
        ap.error("invalid shard")
    args.out = args.out or OUT / args.stage
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parts").mkdir(exist_ok=True)
    source_paths = [Path(__file__), Path(__file__).with_name("chimera_candidates.py"),
                    Path(__file__).with_name("chimera_reach.py"), ROOT / "src/casmi/chem.py",
                    ROOT / "src/casmi/generate/edits.py", ROOT / "src/casmi/eval/candidates.py"]
    inputs = [args.shortlist, args.queries, args.analogs, args.structures, *source_paths]
    if args.stage == "reach":
        inputs += [args.v12 / "queries.parquet", args.v12 / "top20.parquet", args.v12_pool]
    snapshot = bind(inputs)
    tasks, truths = tasks_and_truths(args)
    runtime = {"python": platform.python_version(), "rdkit": rdBase.rdkitVersion,
               "polars": pl.__version__, "numpy": np.__version__}
    bindings = {f"{t['scope']}_{t['qid']}": stable([snapshot, PROTOCOL, runtime, t]) for t in tasks}
    manifest = {"protocol": PROTOCOL, "runtime": runtime, "bindings": snapshot,
                "task_bindings": bindings, "queries": len(tasks)}
    with (args.out / ".manifest.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        path = args.out / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("output namespace belongs to another frozen protocol/input snapshot")
        if not path.exists():
            atomic_json(path, manifest)
    pending = []
    for i, task in enumerate(tasks):
        ident = f"{task['scope']}_{task['qid']}"
        path = args.out / "parts" / f"{ident}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["binding"] != bindings[ident]:
                raise ValueError(f"stale checkpoint {ident}")
            continue
        if i % args.shards == args.shard:
            pending.append((task, bindings[ident], args.out))
    print(f"{len(tasks)} queries; shard{args.shard}/{args.shards} pending{len(pending)}", flush=True)
    if pending and not args.report_only:
        # Each chemistry worker writes small parquet checkpoints; do not let
        # eight workers each create a sixteen-thread Polars pool.
        previous_threads = os.environ.get("POLARS_MAX_THREADS")
        os.environ["POLARS_MAX_THREADS"] = "1"
        try:
            with mp.get_context("forkserver").Pool(args.workers, initializer=_limit_heap, maxtasksperchild=10) as pool:
                for record in pool.imap_unordered(worker, pending, chunksize=1):
                    d = record["diagnostic"]
                    print(f"{d['scope']}:{d['qid']} {d['seconds']:.2f}s products{d['remaining_products']} routes{d['routes']}", flush=True)
        finally:
            if previous_threads is None:
                os.environ.pop("POLARS_MAX_THREADS", None)
            else:
                os.environ["POLARS_MAX_THREADS"] = previous_threads
    verify(snapshot)
    publish(args, tasks, truths, bindings)


if __name__ == "__main__":
    main()
