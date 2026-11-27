"""Read a local Kaggle rehearsal and bind its actual parent and issued outputs."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import polars as pl

from casmi.fusion import fused
from casmi.queries import read_queries
from casmi.receipt import file_digest, write

IDS = ["qid", "ik14"]


def submissions(sample: Path, output: Path) -> tuple[list[str], list[list[str]]]:
    def read(path: Path) -> tuple[list[str], list[list[str]]]:
        with path.open(newline="") as f:
            reader = csv.reader(f)
            return next(reader), list(reader)

    header, wanted = read(sample)
    found_header, rows = read(output)
    ids = [row[0] for row in wanted]
    if (found_header != header or ids != [row[0] for row in rows] or len(ids) != len(set(ids))
            or any(len(row) != len(header) or not all(value.strip() for value in row) for row in rows)):
        raise ValueError("competition submission has different IDs, order, column counts or blank answers")
    return header, rows


def parent_delta(work: Path) -> dict:
    ranked = pl.read_parquet(work / "ranked.parquet", columns=["qid", "ik14", "formula", "score"])
    rows = pl.read_parquet(work / "rows.parquet", columns=["qid", "ik14", "writer"])
    answers = pl.read_parquet(work / "answers.parquet", columns=["qid", "ik14", "score"])
    if ranked.select(IDS).is_duplicated().any() or answers.select(IDS).is_duplicated().any():
        raise ValueError("duplicate catalogue drawing ID in writer input or output")
    finite = rows.filter(pl.col("writer").is_finite())
    match = ranked.join(answers.rename({"score": "issued_score"}), on=IDS, how="inner", validate="1:1")
    selected = finite.join(ranked.select(IDS), on=IDS, how="semi")
    if len(selected) != len(finite) or finite.select(IDS).is_duplicated().any():
        raise ValueError("legacy writer read contains duplicate IDs or IDs missing from its stage-2 parent")

    def heads(t: pl.DataFrame, col: str) -> pl.DataFrame:
        return (t.sort("qid", "score", "ik14", descending=[False, True, False])
                .unique(subset="qid", keep="first").select("qid", pl.col("ik14").alias(col)))

    head = heads(ranked, "parent_key").join(heads(answers, "answer_key"), on="qid", how="inner", validate="1:1")
    report = json.loads((work / "report.json").read_text())
    raw = ranked.filter(pl.col("score").rank("ordinal", descending=True).over("qid") <= int(report["top"]))
    q = raw.join(rows, on=IDS, how="left", validate="1:1", maintain_order="left").with_columns(
        pl.col("writer").fill_nan(None),
    )
    reissued = fused(q, "writer", float(report["weight"]), ["score"])
    fused_rows = ranked.update(reissued.select(*IDS, "score"), on=IDS)
    fused_heads = (heads(fused_rows, "fusion_key").join(head, on="qid", validate="1:1"))
    def lists(t: pl.DataFrame, col: str) -> pl.DataFrame:
        return (t.sort("qid", "score", "ik14", descending=[False, True, False])
                .group_by("qid", maintain_order=True).agg(pl.col("ik14").head(25).alias(col)))

    ordered = lists(fused_rows, "fusion").join(lists(answers, "stock"), on="qid", validate="1:1")
    changed = match.filter(pl.col("issued_score") != pl.col("score"))
    outside = changed.join(selected.select(IDS), on=IDS, how="anti")
    return {
        "policy": report["policy"],
        "weight": report["weight"],
        "top_cap": report["top"],
        "queries": ranked["qid"].n_unique(),
        "ranked_rows": len(ranked),
        "legacy_writer_rows": len(rows),
        "legacy_finite_parent_rows": len(finite),
        "fraction_of_parent_rescored": len(finite) / len(ranked),
        "pure_fusion_rows": len(fused_rows),
        "queries_with_top_drawing_changed_by_pure_fusion": fused_heads.filter(
            pl.col("fusion_key") != pl.col("parent_key"),
        ).height,
        "queries_with_top_drawing_changed_by_stock_vs_pure_fusion": fused_heads.filter(
            pl.col("fusion_key") != pl.col("answer_key"),
        ).height,
        "queries_with_top25_order_changed_by_stock_vs_pure_fusion": ordered.filter(
            pl.col("fusion") != pl.col("stock"),
        ).height,
        "stock_top25_drawings_absent_from_pure_fusion_top25": ordered.select(
            pl.col("stock").list.set_difference("fusion").list.len().sum(),
        ).item(),
        "answer_rows": len(answers),
        "inserted_drawings": len(answers) - len(match),
        "omitted_drawings": len(ranked) - len(match),
        "shared_drawings_with_score_change": len(changed),
        "shared_drawings_with_score_change_outside_writer_reads": len(outside),
        "queries_with_top_drawing_changed_before_handoff": head.filter(pl.col("parent_key") != pl.col("answer_key")).height,
    }

def compare_reference(run: Path, reference: Path) -> dict:
    left = run / "work/submission.csv"
    right = reference / "work/submission.csv"
    sample = run / "input/competition/sample_submission.csv"
    _, actual = submissions(sample, left)
    _, historical = submissions(sample, right)
    current_dump, = (run / "stage2").glob("*.parquet")
    old_dump, = (reference / "stage2").glob("*.parquet")
    lhs, rhs = (pl.read_parquet(p, columns=[*IDS, "stage2_score"]).sort(IDS) for p in (current_dump, old_dump))
    if not lhs.select(IDS).equals(rhs.select(IDS)):
        raise ValueError("reference changes stage-2 row identities")
    diff = lhs["stage2_score"] - rhs["stage2_score"]
    if not diff.is_finite().all():
        raise ValueError("reference comparison contains a nonfinite stage-2 score")
    inputs = {"current_submission": left, "historical_submission": right, "current_stage2": current_dump,
              "historical_stage2": old_dump}
    return {
        "stage2_drawing_keys": len(lhs),
        "stage2_scores_changed": int((diff != 0).sum()),
        "stage2_max_abs_score_delta": diff.abs().max(),
        "changed_final_csv_lists": sum(a != b for a, b in zip(actual, historical, strict=True)),
        "changed_final_top1_strings": sum(a[1].split(";")[0] != b[1].split(";")[0]
                                         for a, b in zip(actual, historical, strict=True)),
        "files": {name: file_digest(path) for name, path in inputs.items()},
    }


def active_delta(baseline: pl.DataFrame, answers: pl.DataFrame, chosen: pl.DataFrame) -> dict:
    parent = dict(baseline.select("qid", "smiles").iter_rows())
    selected = dict(chosen.group_by("qid", maintain_order=True).agg("smiles").iter_rows())
    if not selected.keys() <= parent.keys():
        raise ValueError("invalid C3 action query identities")
    if not baseline.select("qid").sort("qid").equals(answers.select("qid").sort("qid")):
        raise ValueError("C3 answers changed the query roster")
    changed, top1, displaced, emitted = 0, 0, 0, 0
    for qid, after in answers.select("qid", "smiles").iter_rows():
        before = parent[qid]
        if before == after:
            continue
        before_set = set(before)
        retained = [s for s in after if s in before_set]
        added = [s for s in after if s not in before_set]
        if retained != before[:len(retained)] or added != selected.get(qid, [])[:len(added)] or not added:
            raise ValueError(f"C3 changed incumbent order or emitted keys outside the action for {qid}")
        changed += 1
        top1 += before[:1] != after[:1]
        displaced += len(before) - len(retained)
        emitted += len(added)
    return {"changed_queries": changed, "changed_top1_queries": top1, "incumbent_tail_displacements": displaced,
            "emitted": emitted, "clipped_action_keys": len(chosen) - emitted}


def inspect(run: Path, require_parity: bool, expected_fault: str | None, log: Path | None,
            require_c3: bool = False) -> dict:
    inputs, work = run / "input", run / "work"
    competition = inputs / "competition"
    answers = work / "submission.csv"
    _, rows = submissions(competition / "sample_submission.csv", answers)
    samples = {"test": competition / "test.parquet", "sample": competition / "sample_submission.csv",
               "submission": answers, "kernel": run / "kernel.py"}
    mounts = {}
    for path in sorted(inputs.iterdir()):
        if path == competition:
            continue
        declaration = next((path / n for n in ("casmi-release.json", "casmi-inverse-catalogue.json", "casmi-c3-local.json")
                            if (path / n).is_file()), None)
        marker = path / "casmi-fallback-marker.json"
        if declaration is None:
            if expected_fault is None or not marker.is_file() or not json.loads(marker.read_text())["marker"]:
                raise ValueError(f"mount is not bound by an allowed local receipt: {path}")
            declaration = marker
        mounts[path.name] = {"source": str(path.resolve()), **file_digest(declaration)}

    ledger_path = run / "tree/ledger.jsonl"
    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    falls = sorted({e["stage"] for e in ledger if e.get("event") in {"fell_back", "raised"}})
    if expected_fault is None and falls:
        raise ValueError(f"stock writer or parent fell back during a commit-like run: {falls}")
    if expected_fault is not None and (expected_fault not in falls or falls != [expected_fault]):
        raise ValueError(f"wanted only the {expected_fault} fault, observed {falls}")
    parity = run / "rank_parity.json"
    if require_parity and not json.loads(parity.read_text())["pass"]:
        raise ValueError("stage-2 and incumbent rank parity failed")
    if parity.is_file():
        samples["rank_parity"] = parity
    root = run / "tree/writer/work"
    delta = parent_delta(root) if all((root / n).is_file() for n in ("ranked.parquet", "rows.parquet", "answers.parquet")) else None
    if delta is not None:
        samples |= {f"writer_{n}": root / n for n in ("ranked.parquet", "rows.parquet", "answers.parquet", "report.json")}
    pipeline = root / "c3/pipeline.json"
    active = None
    if pipeline.is_file():
        proof = json.loads(pipeline.read_text())
        active = proof["config"]
        paths = {"capture": root / "c3-capture/capture.json", "parent": root / "c3-parent.parquet",
                 "legacy_answers": root / "c3-baseline.parquet", "route": root / "c3/route.json",
                 "output": root / "c3/answers.parquet", "candidate": root / "c3/candidate.csv"}
        if not any({k: m[k] for k in ("bytes", "sha256")} == proof["inputs"]["bundle"] for m in mounts.values()):
            raise ValueError("active C3 receipt does not bind a mounted package")
        for name, path in paths.items():
            if file_digest(path) != proof["inputs"][name]:
                raise ValueError(f"C3 artifact differs from the active pipeline receipt: {name}")
            samples[f"c3_{name}"] = path
        route = root / "c3/route.parquet"
        if file_digest(route) != json.loads(paths["route"].read_text())["output"]:
            raise ValueError("C3 route differs from the active router receipt")
        route_queries = pl.read_parquet(route, columns=["qid"])
        if len(route_queries) != active["requests"] or route_queries.is_duplicated().any():
            raise ValueError("C3 routed requests differ from the pipeline receipt")
        answer_table = pl.read_parquet(paths["output"])
        baseline = pl.read_parquet(paths["legacy_answers"])
        actions_path = root / "c3/actions.parquet"
        chosen = pl.DataFrame(schema={"qid": baseline.schema["qid"], "smiles": pl.String})
        if actions_path.is_file():
            actions = pl.read_parquet(actions_path)
            if (actions["qid"].is_duplicated().any()
                    or not actions.select("qid").join(route_queries, on="qid", how="anti").is_empty()):
                raise ValueError("C3 actions contain duplicate or unrouted queries")
            if active["stage"] == "widened issued":
                inferred = root / "c3/k16.parquet"
                writer_binding = root / "c3/verifier/scores.json"
                for role, path in (("verified_nominees", inferred), ("verifier", writer_binding)):
                    if file_digest(path) != proof["inputs"][role]:
                        raise ValueError(f"widened C3 receipt differs at {role}")
                verify = json.loads(writer_binding.read_text())
                if (verify["inputs"]["nominees"] != proof["inputs"]["verified_nominees"]
                        or verify["outputs"]["scores.parquet"] != file_digest(writer_binding.with_name("scores.parquet"))):
                    raise ValueError("widened C3 score receipt lost its exact nominee binding")
                suffix = root / "c3/suffix-route.parquet"
                selected = actions.join(pl.read_parquet(suffix).select("qid"), on="qid", how="semi")
                active["suffix_issued"] = int(selected["keys"].list.len().sum())
                samples["c3_suffix_route"] = suffix
            else:
                writer = root / "c3/writer"
                inferred = writer / "features.parquet"
                writer_binding = writer / "writer-inference.json"
                if file_digest(inferred) != json.loads(writer_binding.read_text())["outputs"][inferred.name]:
                    raise ValueError("C3 writer features differ from the active inference receipt")
            features = pl.read_parquet(inferred, columns=["qid", "key", "smiles"])
            chosen = (actions.filter(pl.col("keys").list.len() > 0).select("qid", "keys")
                      .explode("keys", empty_as_null=False)
                      .rename({"keys": "key"}).join(features, on=["qid", "key"], how="left", validate="1:1",
                                                    maintain_order="left"))
            if chosen["smiles"].null_count():
                raise ValueError("C3 action includes a drawing missing from writer inference")
            samples |= {"c3_actions": actions_path, "c3_inference": writer_binding, "c3_features": inferred}
        if len(chosen) != active["issued"]:
            raise ValueError("C3 selected actions differ from the issued count in the pipeline receipt")
        active = {**active, **active_delta(baseline, answer_table, chosen)}
        query_path = run / "tree/data/test/queries.parquet"
        queries = read_queries(query_path).select("qid", "molecule_id")
        issued = queries.join(answer_table, on="qid", how="left", validate="1:1")
        values = {name: ";".join(guesses or []) or "CCO" for name, guesses in issued.select("molecule_id", "smiles").iter_rows()}
        if rows != [[name, values.get(name, "CCO")] for name, _ in rows]:
            raise ValueError("final submission differs from the C3 pipeline answer table")
        samples["c3_pipeline"] = pipeline
        samples["c3_route_rows"] = route
        samples["c3_query_ids"] = query_path
    if require_c3 and (active is None or active["stage"] not in ("issued", "widened issued") or active["requests"] <= 0
                       or active["emitted"] <= 0):
        raise ValueError(f"the C3 path did not issue from live evidence: {active}")
    if log is not None:
        samples["log"] = log
    rss = run / "rss.jsonl"
    result = {
        "format": "casmi-local-c3-rehearsal-v1",
        "purpose": "active-c3" if require_c3 else "legacy-parent-and-fallback",
        "audit_host_gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                       text=True).strip().splitlines(),
        "files": {k: file_digest(p) for k, p in samples.items()},
        "mounts": mounts,
        "submission_rows": len(rows),
        "fallbacks": falls,
        "writer_parent": delta,
        "active_c3": active,
        "resources": json.loads(rss.read_text().splitlines()[-1]),
    }
    return result


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("--log", type=Path)
    cli.add_argument("--require-parity", action="store_true")
    cli.add_argument("--expected-fault")
    cli.add_argument("--require-c3", action="store_true")
    cli.add_argument("--reference", type=Path)
    args = cli.parse_args()
    result = inspect(args.run, args.require_parity, args.expected_fault, args.log, args.require_c3)
    if args.reference is not None:
        result["cross_run_comparison"] = compare_reference(args.run, args.reference)
    write(args.receipt, result)
    print(json.dumps({key: result[key] for key in ("audit_host_gpu", "submission_rows", "fallbacks", "writer_parent", "active_c3")},
                     indent=2))


if __name__ == "__main__":
    main()
