"""Matched Stage-2 evaluation of an expanded, truth-blind C3 candidate policy.

The old A3 rows are retained verbatim. New structures are labelled only after
admission and identity cleanup. By default both arms omit fwd_readout. Optional
paired readout tables restore the same feature with matched BF16 C3 readouts;
only that column may change on original C3 rows.
This is an oracle-C3 conditional assay, not a deployable class policy.
Run preparation and fitting through mlq, at most two memory-heavy jobs at once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

from casmi.chem import metric_key
from casmi.queries import read_queries
from casmi.studies.poe import EVIDENCE, FOLDS, KINDS, QUERIES, SHORT
from casmi.studies.refactor_eval import BASE, ROOT, ROUTE_DROP, paired, query_table

OUT = ROOT / "data/tmp/refactor_20261106/chimera_stage2"
ADMITTED = ROOT / "data/tmp/refactor_20261106/chimera_c3/new_rows.parquet"
KEYS = ["qid", "ik14"]
OWNED = {"is_true", "rank_score", "rank_score_non_np"}
SCOPE = ("all original A3 queries; top20 same-anchor @299 generation only on all 1,146 C3 queries; "
         "original five folds/weights; expected-tie RR@25; 78/22 NP clearing; matched fwd_readout drop")


def evaluation_scope(restored: bool) -> str:
    return SCOPE.replace("matched fwd_readout drop", "matched rebuilt BF16 C3 fwd_readout") if restored else SCOPE


def artifacts(restored: bool) -> dict[str, str]:
    suffix = "_readout" if restored else ""
    return {"preparation": f"preparation{suffix}.json", "support": f"query_support{suffix}.parquet",
            "labels": f"new_candidate_labels{suffix}.parquet", "report": f"stage2{suffix}_report.json",
            "control": "control_readout_short.parquet" if restored else "",
            "treatment": "expanded_readout_short.parquet" if restored else "expanded_short.parquet"}


def fit_tag(arm: str, protocol: str, restored: bool = False) -> str:
    return f"chimera_{'readout_' if restored else ''}{arm}_{protocol}"


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bindings(paths) -> dict[str, str]:
    return {str(p.resolve()): file_hash(p) for p in paths}


def verify_bindings(expected: dict[str, str]) -> None:
    for name, digest in expected.items():
        path = Path(name)
        if not path.exists() or file_hash(path) != digest:
            raise ValueError(f"input/output changed since evaluation: {name}")


def require_unique(t: pl.DataFrame, keys: list[str], name: str) -> None:
    if any(t[c].null_count() for c in keys) or t.select(keys).is_duplicated().any():
        raise ValueError(f"{name} has null or duplicate keys")


def truth_registry(queries: pl.DataFrame) -> pl.DataFrame:
    """Current structure keys, computed after generation; verify persisted target keys."""
    require_unique(queries, ["qid"], "queries")
    identities = {}
    for smiles in queries["smiles"].unique().to_list():
        mol = Chem.MolFromSmiles(smiles)
        key = metric_key(smiles)
        if mol is None or not key:
            raise ValueError("an evaluation truth has no valid structure identity")
        identities[smiles] = (Chem.MolToInchiKey(mol)[:14], key)
    t = queries.select("qid", "pool", "cls", "smiles", "key").with_columns(
        pl.Series("truth_ik14", [identities[s][0] for s in queries["smiles"]]),
        pl.Series("truth_key", [identities[s][1] for s in queries["smiles"]]),
    )
    if t.filter(pl.col("key").is_null() | (pl.col("key") != pl.col("truth_key"))).height:
        raise ValueError("persisted query keys differ from current metric keys; reconcile labels before fitting")
    return t.select("qid", "pool", "cls", "truth_ik14", "truth_key")


def append_candidates(short: pl.DataFrame, new: pl.DataFrame, ids: pl.DataFrame,
                      truth: pl.DataFrame, admitted: pl.DataFrame,
                      old_ids: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Append only admitted, scored, identity-clean candidates; never relabel old rows."""
    for name, table in (("shortlist", short), ("new evidence", new), ("new metric IDs", ids),
                        ("admitted candidates", admitted), ("old metric IDs", old_ids)):
        require_unique(table, KEYS, name)
    require_unique(ids, ["qid", "metric_key"], "new metric identities")
    require_unique(truth, ["qid"], "truth registry")
    if set(new.columns) & OWNED:
        raise ValueError("new evidence contains evaluator-owned labels or A3 scores")
    missing = set(short.columns) - OWNED - {"fwd_readout"} - set(new.columns)
    unknown = set(new.columns) - set(short.columns)
    if missing or unknown:
        raise ValueError(f"new evidence schema mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}")
    if short.select(KEYS).join(new.select(KEYS), on=KEYS, how="inner").height:
        raise ValueError("new evidence repeats an original shortlist key")
    if (new.select(KEYS).join(ids.select(KEYS), on=KEYS, how="anti").height
            or ids.select(KEYS).join(new.select(KEYS), on=KEYS, how="anti").height):
        raise ValueError("metric IDs and scored candidate keys differ")
    for name, table in (("new", ids), ("old", old_ids)):
        if table["metric_key"].null_count() or (table["metric_key"].str.len_chars() != 14).any():
            raise ValueError(f"{name} identity audit must contain complete 14-character metric keys")
    if ids.join(old_ids.select("qid", "metric_key").unique(), on=["qid", "metric_key"], how="inner").height:
        raise ValueError("new candidates repeat an old metric identity")
    if old_ids.select(KEYS).join(short.select(KEYS), on=KEYS, how="anti").height:
        raise ValueError("old identity audit contains rows outside the original shortlist")
    audit = old_ids.join(short.select(*KEYS, "is_true"), on=KEYS, validate="1:1").join(
        truth.select("qid", "truth_key"), on="qid", validate="m:1")
    if audit.filter(pl.col("is_true") != (pl.col("metric_key") == pl.col("truth_key"))).height:
        raise ValueError("old identity audit conflicts with frozen truth labels")

    core = ["smiles", "formula", "mono", "query_mass"]
    if any(new[c].null_count() for c in core) or new.filter(
            pl.any_horizontal(pl.col(c).str.len_chars() == 0 for c in ("smiles", "formula"))).height:
        raise ValueError("new core structure and mass fields must be non-null and nonempty")
    if new.filter(pl.any_horizontal(~pl.col(c).is_finite() | (pl.col(c) <= 0) | pl.col(c).is_null()
                                   for c in ("mono", "query_mass"))).height:
        raise ValueError("new candidate and query masses must be finite and positive")
    source = new.select(*KEYS, *core).join(admitted.select(*KEYS, *core), on=KEYS, how="left",
                                         suffix="_admitted", validate="1:1", maintain_order="left")
    if any(source[c + "_admitted"].null_count() for c in core):
        raise ValueError("scored candidate was not actually admitted")
    if source.filter(pl.any_horizontal(pl.col(c) != pl.col(c + "_admitted") for c in core)).height:
        raise ValueError("scored candidate representation or mass differs from the admitted structure")
    if new.group_by("qid").len().filter(pl.col("len") > 299).height:
        raise ValueError("candidate budget exceeds the frozen 299-row policy")
    if new["generated"].null_count() or not new["generated"].all():
        raise ValueError("appended candidates must carry generated=True")
    for name in KINDS:
        if name in short.columns:
            known = set(short[name].drop_nulls().to_list())
            if set(new[name].drop_nulls().to_list()) - known:
                raise ValueError(f"new candidates invent an untrained {name} category")

    registered = new.select(KEYS).join(ids, on=KEYS, validate="1:1").join(
        truth.select("qid", "cls", "truth_ik14", "truth_key"), on="qid", how="left", validate="m:1")
    if registered["cls"].null_count() or (registered["cls"] != "C3").any():
        raise ValueError("new rows must belong to the declared all-C3 conditional policy")
    registered = registered.with_columns((pl.col("metric_key") == pl.col("truth_key")).alias("is_true"))
    old_found = short.group_by("qid").agg(pl.col("is_true").any().alias("old_found"))
    if registered.join(old_found, on="qid").filter(pl.col("is_true") & pl.col("old_found")).height:
        raise ValueError("a new truth duplicates a supported old truth; canonical identity cleanup is incomplete")
    mass = short.group_by("qid").agg(pl.col("query_mass").first())
    if new.select("qid", "query_mass").join(mass, on="qid", suffix="_old").filter(
            pl.col("query_mass") != pl.col("query_mass_old")).height:
        raise ValueError("new rows use a different query mass")

    typed = new.with_columns(pl.col(c).cast(dtype, strict=True) for c, dtype in short.schema.items() if c in new.columns)
    if "fwd_readout" in short.columns and "fwd_readout" not in typed.columns:
        typed = typed.with_columns(pl.lit(None, dtype=short.schema["fwd_readout"]).alias("fwd_readout"))
    typed = typed.join(registered.select(*KEYS, "is_true"), on=KEYS, validate="1:1", maintain_order="left")
    typed = typed.with_columns(pl.lit(float("-inf"), dtype=short.schema[c]).alias(c)
                               for c in ("rank_score", "rank_score_non_np"))
    typed = typed.select(short.columns)
    expanded = pl.concat([short, typed], how="vertical")
    if not expanded.head(short.height).equals(short):
        raise AssertionError("appending candidates changed an original row")
    return expanded, registered


def support_table(short: pl.DataFrame, expanded: pl.DataFrame, truth: pl.DataFrame, q: pl.DataFrame) -> pl.DataFrame:
    """Query-level support/oracle outcomes on identical query IDs and fixed weights."""
    require_unique(q, ["qid"], "evaluation queries")
    require_unique(truth, ["qid"], "truth registry")
    qids = q["qid"].sort()
    for name, table in (("original shortlist", short), ("expanded shortlist", expanded), ("truth registry", truth)):
        if not table["qid"].unique().sort().equals(qids):
            raise ValueError(f"{name} query coverage differs from the fixed evaluation population")
    metadata = q.select("qid", "pool", "cls").join(truth.select("qid", "pool", "cls"), on="qid",
                                                        suffix="_truth", validate="1:1")
    if metadata.filter(pl.any_horizontal(pl.col(c).is_null() | pl.col(c + "_truth").is_null()
                                         | (pl.col(c) != pl.col(c + "_truth")) for c in ("pool", "cls"))).height:
        raise ValueError("truth and evaluation query pool/class metadata differ")
    info = q.join(truth.select("qid", "truth_ik14"), on="qid", validate="1:1")
    for prefix, table in (("old", short), ("expanded", expanded)):
        found = table.join(truth.select("qid", "truth_ik14"), on="qid", validate="m:1").group_by("qid").agg(
            pl.col("is_true").any().alias(prefix + "_metric_found"),
            (pl.col("ik14") == pl.col("truth_ik14")).any().alias(prefix + "_raw_found"),
            pl.len().alias(prefix + "_rows"))
        info = info.join(found, on="qid", validate="1:1")
    return info.with_columns(
        (~pl.col("old_metric_found") & pl.col("expanded_metric_found")).alias("newly_reached"),
        (pl.col("expanded_rows") - pl.col("old_rows")).alias("new_rows")).sort("qid")


def support_report(info: pl.DataFrame) -> dict:
    def summary(t):
        return {"n": t.height, "old_raw_recall": t["old_raw_found"].mean(),
                "expanded_raw_recall": t["expanded_raw_found"].mean(),
                "old_metric_recall": t["old_metric_found"].mean(),
                "expanded_metric_recall": t["expanded_metric_found"].mean(),
                "newly_reached": int(t["newly_reached"].sum()), "new_rows": int(t["new_rows"].sum()),
                "mean_new_rows": t["new_rows"].mean(), "median_new_rows": t["new_rows"].median()}

    oracle = paired(info, info["expanded_metric_found"].to_numpy().astype(float),
                    info["old_metric_found"].to_numpy().astype(float))
    oracle["scope"] = "candidate oracle: any present truth could rank first; not achieved ranking MRR"
    return {"all_queries": summary(info), "eligible_C3": summary(info.filter(pl.col("cls") == "C3")),
            "cells": {f"{pool}/{cls}": summary(t) for (pool, cls), t in info.partition_by(
                "pool", "cls", as_dict=True).items()}, "oracle_mrr": oracle}


def retain_provenance(registered: pl.DataFrame, provenance: pl.DataFrame) -> pl.DataFrame:
    """Keep nested seed-budget membership in diagnostics, never in ranker inputs."""
    require_unique(provenance, KEYS, "generation provenance")
    t = registered.join(provenance.select(*KEYS, "metric_key", "policy", "seed_rank"),
                        on=KEYS, how="left", suffix="_generated", validate="1:1", maintain_order="left")
    if any(t[c].null_count() for c in ("metric_key_generated", "policy", "seed_rank")):
        raise ValueError("retained candidates lack generation provenance")
    if t.filter((pl.col("metric_key") != pl.col("metric_key_generated"))
                | (pl.col("policy") != "same_anchor299")
                | ~pl.col("seed_rank").is_between(1, 20)).height:
        raise ValueError("candidate identity, policy or seed rank differs from frozen provenance")
    return t.drop("metric_key_generated")


def apply_readout_tables(short: pl.DataFrame, expanded: pl.DataFrame, control: pl.DataFrame,
                         treatment: pl.DataFrame, q: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Replace only readout, with exact key coverage and the frozen old-null policy."""
    require_unique(q, ["qid"], "evaluation queries")
    if not expanded.head(short.height).equals(short):
        raise ValueError("expanded base must preserve the complete original prefix before readout restoration")
    if not short["qid"].unique().sort().equals(q["qid"].sort()):
        raise ValueError("readout restoration query coverage differs from the fixed evaluation population")
    if short.filter(~pl.col("fwd_readout").is_finite() & pl.col("fwd_readout").is_not_null()).height:
        raise ValueError("original non-null readouts must be finite")
    old = short.select(*KEYS, pl.col("fwd_readout").alias("old_readout"))
    applied = {}
    old_views = {}
    for name, base, table in (("control", short, control), ("treatment", expanded, treatment)):
        if set(table.columns) != {*KEYS, "fwd_readout"} or table.schema["fwd_readout"] != short.schema["fwd_readout"]:
            raise ValueError(f"{name} readout table must contain only keys and the original readout dtype")
        require_unique(table, KEYS, f"{name} readout table")
        if (base.select(KEYS).join(table.select(KEYS), on=KEYS, how="anti").height
                or table.select(KEYS).join(base.select(KEYS), on=KEYS, how="anti").height):
            raise ValueError(f"{name} readout keys do not exactly cover the expected shortlist")
        if table.filter(~pl.col("fwd_readout").is_finite() & pl.col("fwd_readout").is_not_null()).height:
            raise ValueError(f"{name} readout contains a non-finite non-null score")
        checked = old.join(table, on=KEYS, validate="1:1", maintain_order="left").join(
            q.select("qid", "cls"), on="qid", how="left", validate="m:1", maintain_order="left")
        if checked["cls"].null_count():
            raise ValueError(f"{name} readout query class is missing")
        if checked.filter(pl.col("old_readout").is_null() != pl.col("fwd_readout").is_null()).height:
            raise ValueError(f"{name} readout changes an original null mask")
        if checked.filter((pl.col("cls") != "C3")
                          & ~pl.col("old_readout").eq_missing(pl.col("fwd_readout"))).height:
            raise ValueError(f"{name} readout changes an original non-C3 value")
        unchanged = checked.filter((pl.col("cls") != "C3") & pl.col("old_readout").is_not_null())
        if not np.array_equal(unchanged["old_readout"].to_numpy().view(np.uint8),
                              unchanged["fwd_readout"].to_numpy().view(np.uint8)):
            raise ValueError(f"{name} readout changes original non-C3 score bits")
        old_views[name] = checked
        result = base.drop("fwd_readout").join(table, on=KEYS, validate="1:1", maintain_order="left").select(base.columns)
        if not result.drop("fwd_readout").equals(base.drop("fwd_readout")):
            raise AssertionError("readout replacement changed other evidence or row order")
        applied[name] = result

    new = applied["treatment"].slice(short.height)
    if new.filter(pl.col("fwd_ll").is_not_null() != pl.col("fwd_readout").is_not_null()).height:
        raise ValueError("new readout availability must match new forward-likelihood availability")

    def changes(t: pl.DataFrame, a: str, b: str) -> dict:
        t = t.filter(pl.col(a).is_not_null() & pl.col(b).is_not_null())
        delta = t[a].cast(pl.Float64) - t[b].cast(pl.Float64)
        return {"n": t.height, "changed": int((delta != 0).sum()), "mean_delta": delta.mean(),
                "mean_abs_delta": delta.abs().mean(), "max_abs_delta": delta.abs().max()}

    c3 = old_views["control"].filter(pl.col("cls") == "C3")
    list_shift = old_views["control"].select(*KEYS, "cls", pl.col("fwd_readout").alias("control"))
    list_shift = list_shift.join(treatment, on=KEYS, validate="1:1").filter(pl.col("cls") == "C3")
    diagnostics = {"old_null_mask_preserved": True, "non_C3_values_preserved": True,
                   "control_C3_vs_stored_readout": changes(c3, "fwd_readout", "old_readout"),
                   "treatment_old_C3_vs_control_readout": changes(list_shift, "fwd_readout", "control"),
                   "new_readout_nonnull": new["fwd_readout"].len() - new["fwd_readout"].null_count(),
                   "new_readout_null": new["fwd_readout"].null_count()}
    return applied["control"], applied["treatment"], diagnostics


def validate_readout_receipt(path: Path, shortlist: Path, expanded: Path, control: Path,
                             treatment: Path, n_queries: int) -> dict:
    """Require a completed, globally fold-aligned BF16 producer and exact bound tables."""
    receipt = json.loads(path.read_text())
    required = {"complete": True, "precision": "cuda_bfloat16_mlp_float32_reductions", "compiled": True,
                "fold_policy": "saved_head_k_on_original_global_fold_k", "global_queries": n_queries,
                "fold_mismatches": 0, "old_nulls_preserved": True, "non_C3_unchanged": True}
    if any(receipt.get(k) != value for k, value in required.items()):
        raise ValueError("readout producer receipt is incomplete or has a different precision/fold/null policy")
    for group, expected in (("bindings", (shortlist, expanded, FOLDS)), ("outputs", (control, treatment))):
        if any(str(p.resolve()) not in receipt.get(group, {}) for p in expected):
            raise ValueError(f"readout producer receipt lacks required {group} paths")
        verify_bindings(receipt[group])
    return receipt


def prepare(args) -> None:
    started = time.perf_counter()
    restored = args.control_readout is not None
    names = artifacts(restored)
    scope = evaluation_scope(restored)
    short, new = pl.read_parquet(args.shortlist), pl.read_parquet(args.new_evidence)
    ids, old_ids, admitted = [pl.read_parquet(p) for p in (args.metric_ids, args.old_metric_ids, args.admitted)]
    q = query_table()
    raw_truth = read_queries(args.queries).join(q.select("qid"), on="qid", how="semi")
    truth = truth_registry(raw_truth)
    expanded, registered = append_candidates(short, new, ids, truth, admitted, old_ids)
    registered = retain_provenance(registered, pl.read_parquet(args.provenance))
    coverage = support_table(short, expanded, truth, q)
    args.out.mkdir(parents=True, exist_ok=True)
    readout_inputs = []
    readout_diagnostics = None
    producer = None
    producer_inputs = {}
    if restored:
        readout_inputs = [args.control_readout, args.treatment_readout]
        producer_path = args.readout_manifest or args.control_readout.with_name("heads.json")
        expanded_base = args.out / artifacts(False)["treatment"]
        producer = validate_readout_receipt(producer_path, args.shortlist, expanded_base,
                                           *readout_inputs, q.height)
        if (producer.get("control_rows"), producer.get("treatment_rows")) != (short.height, expanded.height):
            raise ValueError("readout producer receipt row counts differ from original/expanded population")
        if not pl.read_parquet(expanded_base).equals(expanded):
            raise ValueError("readout producer used a different expanded base candidate/evidence table")
        producer_inputs = {**producer["bindings"], **producer["outputs"], **bindings((producer_path,))}
        control, expanded, readout_diagnostics = apply_readout_tables(
            short, expanded, *(pl.read_parquet(p) for p in readout_inputs), q)
        control.write_parquet(args.out / names["control"])
    expanded.write_parquet(args.out / names["treatment"])
    registered.write_parquet(args.out / names["labels"])
    coverage.write_parquet(args.out / names["support"])
    report = support_report(coverage)
    report.update(scope=scope, shortlist=str(args.shortlist.resolve()), original_rows=short.height,
                  expanded_rows=expanded.height,
                  restored_readout=restored, original_rows_preserved=not restored,
                  original_non_readout_columns_preserved=True,
                  model_shortlists={"control": str(((args.out / names["control"]) if restored else args.shortlist).resolve()),
                                    "treatment": str((args.out / names["treatment"]).resolve())},
                  fwd_readout_policy=("matched rebuilt BF16 C3 readouts; original non-C3 values and old-null masks preserved"
                                      if restored else "dropped uniformly in control and treatment"),
                  readout_inputs=[str(p.resolve()) for p in readout_inputs], readout_diagnostics=readout_diagnostics,
                  readout_producer=producer,
                  evidence_missing={c: {"null": new[c].null_count(),
                                        "nonfinite_nonnull": int((~new[c].is_finite()).fill_null(False).sum())}
                                    for c in EVIDENCE if c in new.columns},
                  bindings={**bindings((args.shortlist, args.new_evidence, args.metric_ids,
                                     args.old_metric_ids, args.admitted, args.provenance, args.queries, QUERIES, FOLDS,
                                     Path(__file__), *readout_inputs)), **producer_inputs},
                  outputs=bindings(args.out / names[key] for key in (
                      "treatment", "labels", "support", *(["control"] if restored else []))),
                  elapsed_s=time.perf_counter() - started)
    (args.out / names["preparation"]).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("original_rows", "expanded_rows", "eligible_C3", "elapsed_s")}))


def fit_command(arm: str, protocol: str, out: Path, control_shortlist: Path = SHORT,
                restored: bool = False) -> list[str]:
    names = artifacts(restored)
    shortlist = control_shortlist if arm == "control" and not restored else out / names[arm]
    drop = [*(["fwd_readout"] if not restored else []), *(ROUTE_DROP if protocol == "route_free" else [])]
    command = [sys.executable, "-m", "casmi.studies.poe", "--shortlist", str(shortlist), "--resume",
               "--smooth", "0.03", "--out", str(out), "--tag", fit_tag(arm, protocol, restored)]
    return [*command, *(["--drop", *drop] if drop else [])]


def fit(args) -> None:
    restored = args.control_readout is not None
    names = artifacts(restored)
    scope = evaluation_scope(restored)
    command = fit_command(args.arm, args.protocol, args.out, args.shortlist, restored)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = fit_tag(args.arm, args.protocol, restored)
    ref = BASE / ("poe_v2_oof_0.03.npy" if args.protocol == "full" else "abl_gen_oof_0.03.npy")
    shortlist = Path(command[command.index("--shortlist") + 1])
    inputs = [shortlist, QUERIES, FOLDS, ref, Path(__file__), Path(__file__).with_name("poe.py"),
              Path(__file__).with_name("refactor_eval.py"), ROOT / "src/casmi/rank.py",
              ROOT / "src/casmi/metric.py", ROOT / "src/casmi/eval/report.py"]
    if args.arm == "treatment" or restored:
        preparation = json.loads((args.out / names["preparation"]).read_text())
        verify_bindings(preparation["bindings"])
        verify_bindings(preparation["outputs"])
        supplied = [str(p.resolve()) for p in (args.control_readout, args.treatment_readout)] if restored else []
        if preparation["restored_readout"] != restored or preparation["readout_inputs"] != supplied:
            raise ValueError("readout inputs/mode differ from prepared evaluation")
        inputs += [args.out / names["preparation"], args.out / names["support"]]
    input_hashes = bindings(inputs)
    started = time.perf_counter()
    with (args.out / f"{tag}.log").open("a") as log:
        log.write(json.dumps({"attempt_started_unix": time.time(), "command": command}) + "\n")
        log.flush()
        subprocess.run(command, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    verify_bindings(input_hashes)
    result = paired(query_table(), np.load(args.out / f"{tag}_oof_0.03.npy"), np.load(ref))
    result.update(scope=scope, command=command, arm=args.arm, protocol=args.protocol, restored_readout=restored,
                  shortlist=str(shortlist.resolve()), reference=str(ref), bindings=input_hashes,
                  outputs=bindings((args.out / f"{tag}_oof_0.03.npy", args.out / f"{tag}.json")),
                  elapsed_s=time.perf_counter() - started)
    (args.out / f"{tag}_paired.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("arm", "protocol", "headline", "delta", "delta_ci90", "lb_mix")}))


def ranking_cohorts(info: pl.DataFrame, rr: np.ndarray, control: np.ndarray) -> dict:
    """Distinguish added support, rescue and displacement without dropping failures."""
    require_unique(info, ["qid"], "support table")
    if not info["qid"].is_sorted():
        raise ValueError("support rows must follow the sorted OOF query order")
    if rr.shape != (info.height,) or control.shape != rr.shape:
        raise ValueError("ranking arrays do not match support rows")
    d = rr - control
    selected = {"all": np.ones(info.height, bool), "C3": (info["cls"] == "C3").to_numpy(),
                "C3_old_truth_present": ((info["cls"] == "C3") & info["old_metric_found"]).to_numpy(),
                "C3_newly_reached": ((info["cls"] == "C3") & info["newly_reached"]).to_numpy(),
                "C3_still_absent": ((info["cls"] == "C3") & ~info["expanded_metric_found"]).to_numpy()}
    wh = info["wh"].to_numpy()
    return {name: {"n": int(mask.sum()), "control_mrr": float(control[mask].mean()) if mask.any() else None,
                   "arm_mrr": float(rr[mask].mean()) if mask.any() else None,
                   "improved": int(((d > 1e-12) & mask).sum()), "worsened": int(((d < -1e-12) & mask).sum()),
                   "top25_rescues": int(((control == 0) & (rr > 0) & mask).sum()),
                   "top25_losses": int(((control > 0) & (rr == 0) & mask).sum()),
                   "headline_contribution": float(wh[mask] @ d[mask]),
                   "gross_headline_loss": float(wh[mask] @ np.maximum(-d[mask], 0.0)),
                   "gross_headline_gain": float(wh[mask] @ np.maximum(d[mask], 0.0))}
            for name, mask in selected.items()}


def readout(args) -> None:
    restored = args.control_readout is not None
    names = artifacts(restored)
    scope = evaluation_scope(restored)
    preparation = json.loads((args.out / names["preparation"]).read_text())
    verify_bindings(preparation["bindings"])
    verify_bindings(preparation["outputs"])
    supplied = [str(p.resolve()) for p in (args.control_readout, args.treatment_readout)] if restored else []
    if preparation["restored_readout"] != restored or preparation["readout_inputs"] != supplied:
        raise ValueError("readout inputs/mode differ from prepared evaluation")
    info = pl.read_parquet(args.out / names["support"]).sort("qid")
    q = query_table()
    if not info["qid"].equals(q["qid"]):
        raise ValueError("support rows do not match the frozen OOF query order")
    readout_limit = ("Rebuilt BF16 C3 readout may shift the matched control; control_vs_frozen measures the whole "
                     "reproduction/refit shift, while generator_increment compares matched rebuilt arms." if restored else
                     "Both arms omit the unavailable list-conditional fwd_readout; compare both frozen references and matched controls.")
    result = {"scope": scope, "restored_readout": restored,
              "readout_diagnostics": preparation["readout_diagnostics"], "protocols": {}, "limitations": [
        "Generation was applied to known C3 queries; this is not a deployable class-selection policy.",
        readout_limit,
        "A3 OOF seeds and historical pool/ranker dependencies are not fully nested; bootstrap intervals condition on fitted arms."]}
    for protocol in ("full", "route_free"):
        for arm in ("control", "treatment"):
            receipt = json.loads((args.out / f"{fit_tag(arm, protocol, restored)}_paired.json").read_text())
            verify_bindings(receipt["bindings"])
            verify_bindings(receipt["outputs"])
            if (receipt["arm"], receipt["protocol"], receipt["restored_readout"]) != (arm, protocol, restored):
                raise ValueError("fit receipt arm, protocol or readout mode does not match")
            if receipt["shortlist"] != preparation["model_shortlists"][arm]:
                raise ValueError("control/treatment used a different original or expanded shortlist")
            if any(receipt["bindings"].get(str(p.resolve())) != preparation["bindings"][str(p.resolve())]
                   for p in (QUERIES, FOLDS)):
                raise ValueError("fit weights/folds do not match prepared support cohorts")
        ranks = {arm: np.load(args.out / f"{fit_tag(arm, protocol, restored)}_oof_0.03.npy")
                 for arm in ("control", "treatment")}
        ref = np.load(BASE / ("poe_v2_oof_0.03.npy" if protocol == "full" else "abl_gen_oof_0.03.npy"))
        result["protocols"][protocol] = {
            "control_vs_frozen": paired(q, ranks["control"], ref),
            "treatment_vs_frozen": paired(q, ranks["treatment"], ref),
            "generator_increment": paired(q, ranks["treatment"], ranks["control"]),
            "cohorts": ranking_cohorts(info, ranks["treatment"], ranks["control"])}
        for key in ("control_vs_frozen", "treatment_vs_frozen", "generator_increment"):
            result["protocols"][protocol][key]["scope"] = scope
    result["bindings"] = bindings([args.out / names["preparation"], args.out / names["support"],
                                   *(args.out / f"{fit_tag(arm, p, restored)}_paired.json"
                                     for arm in ("control", "treatment") for p in ("full", "route_free"))])
    (args.out / names["report"]).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({p: result["protocols"][p]["generator_increment"] for p in result["protocols"]}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "fit", "readout", "commands"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--shortlist", type=Path, default=SHORT)
    ap.add_argument("--new-evidence", type=Path, default=OUT / "new_rows_evidence.parquet")
    ap.add_argument("--metric-ids", type=Path, default=OUT / "new_metric_ids.parquet")
    ap.add_argument("--old-metric-ids", type=Path, default=OUT / "old_metric_ids.parquet")
    ap.add_argument("--admitted", type=Path, default=ADMITTED)
    ap.add_argument("--provenance", type=Path, default=ADMITTED.with_name("provenance.parquet"))
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--control-readout", type=Path, help="complete keyed original-list readout table; requires paired treatment table")
    ap.add_argument("--treatment-readout", type=Path, help="complete keyed expanded-list readout table; requires paired control table")
    ap.add_argument("--readout-manifest", type=Path, help="producer receipt for preparation; defaults to control-table parent/heads.json")
    ap.add_argument("--arm", choices=["control", "treatment"], default="control")
    ap.add_argument("--protocol", choices=["full", "route_free"], default="full")
    args = ap.parse_args()
    if (args.control_readout is None) != (args.treatment_readout is None):
        ap.error("--control-readout and --treatment-readout must be supplied together")
    if args.readout_manifest is not None and args.control_readout is None:
        ap.error("--readout-manifest requires paired readout tables")
    {"prepare": prepare, "fit": fit, "readout": readout,
     "commands": lambda a: print(json.dumps({f"{arm}_{p}": fit_command(arm, p, a.out, a.shortlist,
                                                                   a.control_readout is not None)
                                            for arm in ("control", "treatment")
                                            for p in ("full", "route_free")}, indent=2))}[args.mode](args)


if __name__ == "__main__":
    main()
