"""Exact reach readout with structural prefilters, reusing frozen chimera work.

The generation implementation and its checkpoints remain unchanged. Canonicalize
every admitted structure and every potential truth-equivalent structure; formula
and skeleton (`casmi.structure.skeleton`) disagreement rule out metric equivalence exactly. Other raw
decoys need no metric key for reach. Off-budget null keys mean uncomputed, never
failed. They must not be consumed as a complete structure-key cache.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.chem import hill, metric_key, parse_formula
from casmi.generate.repair import _limit_heap
from casmi.queries import read_queries
from casmi.structure.skeleton import skeleton_digest
from casmi.studies.chimera_reach import (
    MECHANISMS,
    OUT,
    ROOT,
    SHORT,
    generate,
    prepare,
    readout,
    task_fingerprint,
)

PROTOCOL = "exact-formula-elementgraph-reach-and-admitted-keys-v1"


def collapse(rows: list[dict]) -> list[dict]:
    """Match the frozen final table's first SMILES/key and minimum route ranks."""
    by_ik = {}
    for row in rows:
        ik = row["ik14"]
        if ik not in by_ik:
            by_ik[ik] = dict(row)
        else:
            for m in MECHANISMS:
                ranks = [r for r in (by_ik[ik][m], row[m]) if r is not None]
                by_ik[ik][m] = min(ranks) if ranks else None
    return list(by_ik.values())


def admitted_keys(rows: list[dict], budget: int = 299) -> set[str]:
    """Union of the four frozen admission policies, without inspecting labels.

    A smaller top-K seed list is a prefix of the top-20 admission ordering, so
    its admitted candidates are already contained in this union.
    """
    out = set()
    for mechanism in (*MECHANISMS, "any"):
        def rank(row, mechanism=mechanism):
            values = ([row[m] for m in MECHANISMS if row[m] is not None]
                      if mechanism == "any" else [row[mechanism]])
            return min(values) if values and values[0] is not None else None

        eligible = [(rank(row), row["ik14"]) for row in rows if rank(row) is not None and rank(row) <= 20]
        out.update(ik for _, ik in sorted(eligible)[:budget])
    return out


def label_reach(rows: list[dict], truth_smiles: str, truth_formula: str, truth_key: str):
    """After generation/admission: compute every key relevant to exact readouts."""
    selected = admitted_keys(rows)
    true_formula = hill(parse_formula(truth_formula))
    if (metric_key(truth_smiles) != truth_key
            or hill(parse_formula(CalcMolFormula(Chem.MolFromSmiles(truth_smiles)))) != true_formula):
        raise ValueError("truth structure/formula/key binding disagrees across query sources")
    true_skeleton = skeleton_digest(truth_smiles)
    attempted = failed = near = near_failed = 0
    for row in rows:
        mol = Chem.MolFromSmiles(row["smiles"])
        same_formula = hill(parse_formula(CalcMolFormula(mol))) == true_formula
        potential_truth = same_formula and true_skeleton != 0 and skeleton_digest(row["smiles"]) == true_skeleton
        near += int(potential_truth)
        if row["ik14"] in selected or potential_truth:
            attempted += 1
            try:
                row["metric_key"] = metric_key(row["smiles"])
            except MemoryError:
                row["metric_key"] = None
            failed += int(row["metric_key"] is None)
            near_failed += int(potential_truth and row["metric_key"] is None)
        else:
            row["metric_key"] = None
    return rows, {"keys_computed": attempted, "metric_key_failures": failed,
                  "keys_uncomputed": len(rows) - attempted, "potential_truths": near,
                  "potential_truth_key_failures": near_failed,
                  "truth_key": truth_key}


def raw_candidates(task):
    """Truth-blind generation, identity collapse and admission input preparation."""
    scope, qid, seeds, local, mass, formulas, existing = task
    products, diagnostic = generate(seeds, local, mass, set(formulas))
    rows = []
    for smiles, routes in products.items():
        ik = Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))[:14]
        if ik and ik not in existing:
            rows.append({"scope": scope, "qid": qid, "smiles": smiles, "ik14": ik,
                         "metric_key": None, **{m: routes.get(m) for m in MECHANISMS}})
    return collapse(rows), diagnostic


def _worker(work):
    task, truth, generation_binding, label_binding = work
    RDLogger.DisableLog("rdApp.*")
    started = time.monotonic()
    rows, diagnostic = raw_candidates(task)
    # Neither truth nor labels are passed to raw_candidates/admitted_keys.
    rows, labels = label_reach(rows, truth["smiles"], truth["formula"], truth["truth_key"])
    return {"rows": rows, "generation_binding": generation_binding,
            "label_binding": label_binding, "protocol": PROTOCOL,
            "diagnostic": {"scope": task[0], "qid": task[1], "seconds": time.monotonic() - started,
                           **diagnostic, **labels}}


def atomic_json(path: Path, record: dict):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record))
    temporary.replace(path)


def gate_report(candidates, truths):
    result = readout(candidates, truths)
    arms = {r["scope"]: r for r in result if r["population"] == "pub" and r["mechanism"] == "any"
            and r["budget"] == 299 and r["top_k"] == 20}
    for row in arms.values():
        row["passed"] = row["key_reach"] >= .05 and row["max_candidates"] < 300
    primary = arms.get("v12_absent_pub_C3")
    return {"protocol": PROTOCOL, "results": result, "primary_gate": primary,
            "secondary_a3_gate": arms.get("a3_absent_C3"),
            "decision": ("pass-reach-gate" if primary["passed"] else "stop-below-reach-cost-gate")
            if primary else "primary-incomplete"}


def frame(rows):
    return pl.DataFrame(rows, schema={"scope": pl.String, "qid": pl.UInt32, "smiles": pl.String,
                                    "ik14": pl.String, "metric_key": pl.String,
                                    **{m: pl.UInt32 for m in MECHANISMS}})


def key_summary(records):
    """Distinguish omitted off-budget keys from attempted canonicalization failures."""
    attempted = failed = uncomputed = near_failed = 0
    for record in records:
        diag = record["diagnostic"]
        failures = diag["metric_key_failures"]
        failed += failures
        if record["protocol"] == "frozen-all-product-keys":
            attempted += len(record["rows"])
            # Old records do not distinguish near-truth failures. Treat every
            # failure conservatively until its structural scope is audited.
            near_failed += failures
        else:
            attempted += diag["keys_computed"]
            uncomputed += diag["keys_uncomputed"]
            near_failed += diag["potential_truth_key_failures"]
    return {"keys_computed": attempted, "metric_key_failures": failed, "keys_uncomputed": uncomputed,
            "potential_truth_key_failures_upper_bound": near_failed,
            "metric_reach_exact": near_failed == 0}


def require_exact_stop(report):
    if not report["metric_reach_exact"] and report["decision"] == "stop-below-reach-cost-gate":
        report["decision"] = "inconclusive-canonicalization-failure"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--v12", type=Path, default=ROOT / "data/tmp/v12/reach")
    ap.add_argument("--v12-pool", type=Path, default=ROOT / "data/eval_v2g/pool.parquet")
    ap.add_argument("--analogs", type=Path, default=ROOT / "data/eval_v2/analogs_rows.parquet")
    ap.add_argument("--structures", type=Path, default=ROOT / "data/corpus/structures.parquet")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.shard < args.shards:
        ap.error("shard must be in [0, shards)")
    started = time.monotonic()
    tasks, truths = prepare(args)
    truth_data = {r["qid"]: r for r in read_queries(args.queries).select("qid", "smiles", "formula").to_dicts()}
    truth_map = {(t["scope"], t["qid"]): t for t in truths}
    parts = args.out / "fast_parts"
    parts.mkdir(parents=True, exist_ok=True)
    bindings = {}
    for task in tasks:
        ident = task[:2]
        truth = truth_map[ident] | truth_data[task[1]]
        generation = task_fingerprint(task)
        labeling = hashlib.sha256(Path(__file__).read_bytes() + json.dumps(truth, sort_keys=True).encode()).hexdigest()
        bindings[ident] = generation, labeling, truth
    primary_tasks = [task for task in tasks if task[0] == "v12_absent_pub_C3"]

    def report_binding(selected):
        return hashlib.sha256(json.dumps([(t[0], t[1], *bindings[t[:2]][:2]) for t in selected]).encode()).hexdigest()

    complete_binding = report_binding(tasks)
    primary_binding = report_binding(primary_tasks)
    with (args.out / ".report.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for filename, binding in (("report.json", complete_binding), ("primary_report.json", primary_binding)):
            path = args.out / filename
            if path.exists() and json.loads(path.read_text()).get("binding") != binding:
                path.unlink()

    def record(task):
        scope, qid = task[:2]
        generation, labeling, _ = bindings[(scope, qid)]
        old = args.out / "parts" / f"{scope}_{qid}.json"
        if old.exists():
            saved = json.loads(old.read_text())
            if saved.get("fingerprint") == generation:
                saved["rows"] = collapse(saved["rows"])
                saved["protocol"] = "frozen-all-product-keys"
                return saved
        new = parts / f"{scope}_{qid}.json"
        if new.exists():
            saved = json.loads(new.read_text())
            if (saved.get("generation_binding"), saved.get("label_binding"), saved.get("protocol")) == (
                    generation, labeling, PROTOCOL):
                return saved
        return None

    pending = [task for i, task in enumerate(tasks) if i % args.shards == args.shard and record(task) is None]
    pending.sort(key=lambda t: (t[0] != "v12_absent_pub_C3", t[1]))
    work = [(task, bindings[task[:2]][2], *bindings[task[:2]][:2]) for task in pending]
    primary_written = False

    def maybe_primary():
        nonlocal primary_written
        if primary_written:
            return
        if not all((args.out / "parts" / f"{t[0]}_{t[1]}.json").exists()
                   or (parts / f"{t[0]}_{t[1]}.json").exists() for t in primary_tasks):
            return
        saved_primary = [record(task) for task in primary_tasks]
        if any(saved is None for saved in saved_primary):
            return
        with (args.out / ".report.lock").open("w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            report = gate_report(frame([row for saved in saved_primary for row in saved["rows"]]),
                                 pl.DataFrame([truth_map[t[:2]] for t in primary_tasks]))
            report["generation_bindings"] = {str(t[1]): bindings[t[:2]][0] for t in primary_tasks}
            report["label_bindings"] = {str(t[1]): bindings[t[:2]][1] for t in primary_tasks}
            report.update(binding=primary_binding, complete=True, completed_queries=len(primary_tasks),
                          expected_queries=len(primary_tasks), **key_summary(saved_primary))
            require_exact_stop(report)
            atomic_json(args.out / "primary_report.json", report)
        primary_written = True
        print("PRIMARY " + json.dumps(report["primary_gate"]), flush=True)

    print(f"{len(tasks)} total tasks; shard {args.shard} pending {len(work)}; v12 primary first", flush=True)
    maybe_primary()
    if not args.report_only and work:
        with mp.get_context("forkserver").Pool(args.workers, initializer=_limit_heap, maxtasksperchild=5) as pool:
            for i, saved in enumerate(pool.imap_unordered(_worker, work, chunksize=1), 1):
                d = saved["diagnostic"]
                atomic_json(parts / f"{d['scope']}_{d['qid']}.json", saved)
                print(f"{i}/{len(work)} scope={d['scope']} qid={d['qid']} products={len(saved['rows'])} "
                      f"keys={d['keys_computed']} query={d['seconds']:.1f}s wall={time.monotonic()-started:.1f}s", flush=True)
                if d["scope"] == "v12_absent_pub_C3":
                    maybe_primary()
    records = [(task, record(task)) for task in tasks]
    completed = [(task, saved) for task, saved in records if saved is not None]
    print(f"Complete {len(completed)}/{len(tasks)}", flush=True)
    primary = [(task, saved) for task, saved in completed if task[0] == "v12_absent_pub_C3"]
    report_lock = (args.out / ".report.lock").open("w")
    fcntl.flock(report_lock.fileno(), fcntl.LOCK_EX)
    atomic_json(args.out / f"progress_shard{args.shard}.json",
                {"binding": complete_binding, "complete": len(completed) == len(tasks),
                 "completed_queries": len(completed), "expected_queries": len(tasks),
                 "completed_primary_queries": len(primary), "expected_primary_queries": len(primary_tasks)})
    if len(primary) == len(primary_tasks):
        p_rows = [row for _, saved in primary for row in saved["rows"]]
        p_truths = [truth_map[task[:2]] for task, _ in primary]
        report = gate_report(frame(p_rows), pl.DataFrame(p_truths))
        report.update(binding=primary_binding, complete=True, completed_queries=len(primary_tasks),
                      expected_queries=len(primary_tasks), **key_summary([saved for _, saved in primary]))
        require_exact_stop(report)
        atomic_json(args.out / "primary_report.json", report)
        print("PRIMARY " + json.dumps(report["primary_gate"]), flush=True)
    if len(completed) != len(tasks):
        return
    all_rows = [row for _, saved in completed for row in saved["rows"]]
    candidates = frame(all_rows)
    candidates.write_parquet(args.out / "candidates.parquet")
    truth_frame = pl.DataFrame(truths)
    truth_frame.write_parquet(args.out / "truths.parquet")
    report = gate_report(candidates, truth_frame)
    report.update(final_invocation_seconds=time.monotonic() - started,
                  binding=complete_binding, complete=True, completed_queries=len(tasks), expected_queries=len(tasks),
                  **key_summary([saved for _, saved in completed]),
                  total_query_worker_seconds=sum(saved["diagnostic"]["seconds"] for _, saved in completed),
                  reused_all_key_tasks=sum(saved["protocol"] == "frozen-all-product-keys" for _, saved in completed),
                  generation_bindings={f"{t[0]}:{t[1]}": bindings[t[:2]][0] for t in tasks},
                  label_bindings={f"{t[0]}:{t[1]}": bindings[t[:2]][1] for t in tasks},
                  key_coverage="Every admitted key and every possible truth-equivalent raw key; remaining nulls uncomputed",
                  generation_source_sha256=hashlib.sha256((Path(__file__).with_name("chimera_reach.py")).read_bytes()).hexdigest(),
                  readout_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    require_exact_stop(report)
    pl.DataFrame(report["results"]).write_csv(args.out / "reach.csv")
    atomic_json(args.out / "report.json", report)
    pl.DataFrame([saved["diagnostic"] | {"protocol": saved["protocol"]} for _, saved in completed],
                 infer_schema_length=None).write_parquet(args.out / "diagnostics.parquet")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
