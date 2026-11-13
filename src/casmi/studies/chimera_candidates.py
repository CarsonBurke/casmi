"""Truth-blind C3 policy exports, reusing exact raw reach-generation artifacts.

Eligibility reads query class/pool only: this is a conditional C3 policy assay,
not a deployable class predictor. Candidate generation, admission and exported
structure identifiers never read truth structures, labels or cached key coverage.
"""

from __future__ import annotations

import argparse
import bisect
import fcntl
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import polars as pl
from rdkit import Chem, RDLogger

from casmi.chem import hill, metric_key, mol_formula_and_mass, parse_formula
from casmi.generate.repair import _limit_heap
from casmi.studies.chimera_reach import (
    MECHANISMS,
    OUT,
    ROOT,
    SHORT,
    capped_submol,
    combine,
    counts,
    cuts,
    task_fingerprint,
    vocabulary,
)
from casmi.studies.chimera_reach_eval import atomic_json, collapse

POLICY = "same_anchor299"
NAMESPACE = "a3_absent_C3"  # frozen raw-cache namespace; never an eligibility rule


def prepare_tasks(args):
    columns = pl.read_parquet_schema(args.queries)
    q = pl.read_parquet(args.queries, columns=[c for c in ("qid", "pool", "cls") if c in columns])
    if "qid" not in q.columns:
        q = q.with_row_index("qid")
    # No is_true, truth formula, truth SMILES or theoretical mass is read.
    short = pl.read_parquet(args.shortlist, columns=["qid", "ik14", "smiles", "formula", "rank_score", "query_mass"])
    eligible = q.filter((pl.col("cls") == "C3") & pl.col("pool").is_in(args.pools)).join(
        short.select("qid").unique(), on="qid", how="semi").sort("qid")
    top = (short.sort(["qid", "rank_score", "ik14"], descending=[False, True, False])
           .group_by("qid", maintain_order=True).head(50))
    analogs = (pl.read_parquet(args.analogs).filter(pl.col("sim") >= .35)
               .sort(["qid", "sim"], descending=[False, True])
               .group_by("qid", maintain_order=True).head(8))
    structures = (pl.scan_parquet(args.structures).filter(pl.col("mol_id").is_in(analogs["mol_id"].implode()))
                  .select("mol_id", "smiles").collect().cast({"mol_id": pl.Int64}))
    analogs = analogs.join(structures, on="mol_id")
    analog_map = {r["qid"]: r["smiles"] for r in analogs.group_by("qid").agg("smiles").to_dicts()}
    local = {r["qid"]: r["smiles"] for r in top.group_by("qid", maintain_order=True).agg("smiles").to_dicts()}
    predicted = (top.group_by("qid", "formula").agg(pl.col("rank_score").max())
                 .sort(["qid", "rank_score", "formula"], descending=[False, True, False])
                 .group_by("qid", maintain_order=True).head(2).group_by("qid").agg("formula"))
    formulas = {r["qid"]: [hill(parse_formula(f)) for f in r["formula"]] for r in predicted.to_dicts()}
    existing = {r["qid"]: set(r["ik14"]) for r in short.group_by("qid").agg("ik14").to_dicts()}
    mass = dict(short.group_by("qid").agg(pl.col("query_mass").first()).iter_rows())
    tasks = [(NAMESPACE, qid, local[qid][:20], local[qid] + analog_map.get(qid, []), mass[qid],
              formulas[qid], existing[qid]) for qid in eligible["qid"].to_list()]
    return tasks, eligible


def admit(rows, budget=299):
    return [row for _, _, row in sorted((row[MECHANISMS[0]], row["ik14"], row) for row in rows
                                       if row[MECHANISMS[0]] is not None and row[MECHANISMS[0]] <= 20)[:budget]]


def same_anchor_generate(seeds, local_smiles, mass, formulas, ppm=10.):
    """Exact single-site subset of the frozen generator; no pair-sum table."""
    groups = vocabulary(local_smiles)
    index = sorted((g.mass, i) for i, g in enumerate(groups))
    masses = [m for m, _ in index]
    tolerance = mass * ppm * 1e-6
    products, seen_cores = {}, set()
    matched = 0
    for seed_rank, smiles in enumerate(seeds, 1):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        for cut in cuts(mol):
            try:
                core, mapping = capped_submol(mol, set(range(mol.GetNumAtoms())) - cut.atoms, (cut.anchor,))
            except (ValueError, RuntimeError):
                continue
            anchor = mapping[cut.anchor]
            marked = Chem.Mol(core)
            marked.GetAtomWithIdx(anchor).SetAtomMapNum(1)
            signature = Chem.MolToSmiles(marked)
            if signature in seen_cores:
                continue
            seen_cores.add(signature)
            base = counts(core)
            target = mass - mol_formula_and_mass(core)[1]
            lo = bisect.bisect_left(masses, target - tolerance)
            hi = bisect.bisect_right(masses, target + tolerance)
            for _, i in index[lo:hi]:
                group = groups[i]
                predicted = base.copy()
                predicted.update(dict(group.delta))
                if any(n < 0 for n in predicted.values()) or hill(predicted) not in formulas:
                    continue
                matched += 1
                product = combine(core, (anchor,), (group,))
                if product is None or hill(counts(product)) not in formulas:
                    continue
                if abs(mol_formula_and_mass(product)[1] - mass) > tolerance:
                    continue
                s = Chem.MolToSmiles(product, isomericSmiles=False)
                products.setdefault(s, seed_rank)
    return products, {"groups": len(groups), "cores": len(seen_cores), "mass_matches": matched}


def raw_same_anchor(task):
    scope, qid, seeds, local, mass, formulas, existing = task
    products, diagnostic = same_anchor_generate(seeds, local, mass, set(formulas))
    rows = []
    for smiles, rank in products.items():
        ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]
        if ik and ik not in existing:
            rows.append({"scope": scope, "qid": qid, "ik14": ik, "smiles": smiles,
                         MECHANISMS[0]: rank, MECHANISMS[1]: None, MECHANISMS[2]: None})
    return collapse_same_anchor(rows), diagnostic


def collapse_same_anchor(rows):
    """Choose one deterministic M0 representation, independent of other mechanisms."""
    clean = [{**{k: r[k] for k in ("scope", "qid", "ik14", "smiles")},
              MECHANISMS[0]: r[MECHANISMS[0]], MECHANISMS[1]: None, MECHANISMS[2]: None}
             for r in rows if r[MECHANISMS[0]] is not None]
    return collapse(sorted(clean, key=lambda r: (r[MECHANISMS[0]], r["smiles"])))


def cached_rows(task, reach):
    """Reuse structural outputs only; cached key availability never enters admission."""
    binding = task_fingerprint(task)
    # fast_parts collapsed all mechanisms before filtering. They cannot recover
    # which tautomer was actually first generated by M0, so regenerate the cheap
    # single-site subset instead of making model inputs depend on cache state.
    path = reach / "parts" / f"{task[0]}_{task[1]}.json"
    if path.exists():
        record = json.loads(path.read_text())
        if record.get("fingerprint") == binding:
            rows = [{k: r[k] for k in ("scope", "qid", "ik14", "smiles", *MECHANISMS)}
                    for r in record["rows"] if r[MECHANISMS[0]] is not None]
            return collapse_same_anchor(rows), record["diagnostic"], str(path)
    return None


def export_rows(task, rows):
    """Uniform, fresh canonicalization after label-independent admission."""
    selected = {row["ik14"]: row for row in admit(rows)}
    candidates, provenance = [], []
    failed = 0
    for ik, row in selected.items():
        mol = Chem.MolFromSmiles(row["smiles"])
        formula, mono = mol_formula_and_mass(mol)
        try:
            key = metric_key(row["smiles"])
        except MemoryError:
            key = None
        failed += int(key is None)
        candidates.append({"qid": task[1], "ik14": ik, "smiles": row["smiles"], "formula": formula,
                           "mono": mono, "query_mass": task[4]})
        provenance.append({"qid": task[1], "ik14": ik, "policy": POLICY, "metric_key": key,
                           "seed_rank": row[MECHANISMS[0]]})
    return candidates, provenance, failed


def _worker(work):
    task, binding, reach = work
    RDLogger.DisableLog("rdApp.*")
    started = time.monotonic()
    cached = cached_rows(task, reach)
    if cached is None:
        rows, diagnostic = raw_same_anchor(task)
        source = "generated"
    else:
        rows, diagnostic, source = cached
    candidates, provenance, failed = export_rows(task, rows)
    return {"qid": task[1], "binding": binding, "candidates": candidates, "provenance": provenance,
            "diagnostic": {"qid": task[1], "seconds": time.monotonic() - started,
                           "raw_candidates": len(rows), "union_candidates": len(candidates),
                           "metric_key_failures": failed, "source": source,
                           "generation_groups": diagnostic["groups"], "generation_cores": diagnostic["cores"]}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--analogs", type=Path, default=ROOT / "data/eval_v2/analogs_rows.parquet")
    ap.add_argument("--structures", type=Path, default=ROOT / "data/corpus/structures.parquet")
    ap.add_argument("--reach", type=Path, default=OUT)
    ap.add_argument("--out", type=Path, default=OUT.parent / "chimera_c3")
    ap.add_argument("--pools", nargs="+", default=["np", "pub", "e180"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.shard < args.shards:
        ap.error("shard must be in [0, shards)")
    started = time.monotonic()
    tasks, eligible = prepare_tasks(args)
    args.out.mkdir(parents=True, exist_ok=True)
    parts = args.out / "parts"
    parts.mkdir(exist_ok=True)
    code = Path(__file__).read_bytes()
    reuse_code = Path(__file__).with_name("chimera_reach_eval.py").read_bytes()
    binding = {t[1]: hashlib.sha256(code + reuse_code + task_fingerprint(t).encode()).hexdigest() for t in tasks}

    def record(task):
        path = parts / f"{task[1]}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get("binding") == binding[task[1]]:
                return saved
        return None

    pending = [t for i, t in enumerate(tasks) if i % args.shards == args.shard and record(t) is None]
    print(f"{len(tasks)} eligible queries; shard {args.shard} pending {len(pending)}; pools={args.pools}", flush=True)
    if not args.report_only and pending:
        work = [(task, binding[task[1]], args.reach) for task in pending]
        with mp.get_context("forkserver").Pool(args.workers, initializer=_limit_heap, maxtasksperchild=5) as pool:
            for i, saved in enumerate(pool.imap_unordered(_worker, work, chunksize=1), 1):
                atomic_json(parts / f"{saved['qid']}.json", saved)
                d = saved["diagnostic"]
                print(f"{i}/{len(pending)} qid={d['qid']} raw={d['raw_candidates']} union={d['union_candidates']} "
                      f"source={d['source']} query={d['seconds']:.1f}s wall={time.monotonic()-started:.1f}s", flush=True)
    records = [record(t) for t in tasks]
    complete = [r for r in records if r is not None]
    print(f"Complete {len(complete)}/{len(tasks)}", flush=True)
    if len(complete) != len(tasks):
        return
    with (args.out / ".publish.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        candidates = pl.DataFrame([r for saved in complete for r in saved["candidates"]], schema={
            "qid": pl.UInt32, "ik14": pl.String, "smiles": pl.String, "formula": pl.String,
            "mono": pl.Float64, "query_mass": pl.Float64}).sort("qid", "ik14")
        assert candidates.select("qid", "ik14").is_unique().all()
        candidates.write_parquet(args.out / "new_rows.parquet")
        provenance = pl.DataFrame([r for saved in complete for r in saved["provenance"]], schema={
            "qid": pl.UInt32, "ik14": pl.String, "policy": pl.String, "metric_key": pl.String,
            "seed_rank": pl.UInt32}).sort("policy", "qid", "ik14")
        provenance.write_parquet(args.out / "provenance.parquet")
        keys = provenance.select("qid", "ik14")
        assert (keys.group_by("qid").len()["len"].max() or 0) <= 299
        keys.write_parquet(args.out / f"{POLICY}_keys.parquet")
        eligible.write_parquet(args.out / "eligible_queries.parquet")
        pl.DataFrame([r["diagnostic"] for r in complete]).write_parquet(args.out / "diagnostics.parquet")
        report = {"complete": True, "eligible_queries": eligible.height, "pools": args.pools,
                  "eligible_by_cell": eligible.group_by("pool", "cls").len().sort("pool", "cls").to_dicts(),
                  "union_candidates": candidates.height,
                  "policy_candidates": provenance.group_by("policy").len().to_dicts(),
                  "metric_key_failures": sum(r["diagnostic"]["metric_key_failures"] for r in complete),
                  "reused_queries": sum(r["diagnostic"]["source"] != "generated" for r in complete),
                  "task_bindings": binding, "final_invocation_seconds": time.monotonic() - started,
                  "total_query_worker_seconds": sum(r["diagnostic"]["seconds"] for r in complete),
                  "source_sha256": hashlib.sha256(code).hexdigest(),
                  "reuse_helper_sha256": hashlib.sha256(reuse_code).hexdigest(),
                  "eligibility": "Known simulation C3 class; conditional policy, not a deployment class oracle"}
        atomic_json(args.out / "report.json", report)
        print(json.dumps({k: v for k, v in report.items() if k != "task_bindings"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
