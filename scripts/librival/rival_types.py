"""Describe fixed NP library rivals by structural relation and original/challenger Bayes factors.

C2 uses the top nontruth under the original matched LIB +2q read, then checks whether that
metric key is in the library. The comparison cohort is the canonical truth on each NP C1
query. Chemistry annotations reuse the shared observe cache. Stereo-only variants share
the truth's metric key and have no distinct rival in this evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from refit import ro

from casmi import usage
from casmi.receipt import file_digest
from casmi.studies.observe import annotate, annotation_cache_name, relation

TYPES = ("glycoside position", "positional", "other same-formula", "different formula",
         "uncertain", "stereo-collapsed")


def selected_pairs(rows: pl.DataFrame) -> pl.DataFrame:
    """Freeze the winner before checking library membership, matching the original head diagnostic."""
    rivals = (
        rows.filter(pl.col("cls") == "C2", pl.col("key") != pl.col("truth_key"))
        .with_columns(in_library=pl.col("in_library").fill_null(False).any().over("qid", "key"))
        .sort(["qid", "lib_fused", "key"], descending=[False, True, False])
        .unique("qid", keep="first", maintain_order=True)
        .filter("in_library")
    )
    truths = rows.filter(pl.col("cls") == "C1", pl.col("key") == pl.col("truth_key")).unique("qid")
    if truths["query_id"].n_unique() != len(truths):
        raise ValueError("C1 truth rows do not identify unique queries")
    return pl.concat([rivals, truths]).select("qid", "query_id", "cls", "key", "formula", "truth_key", "truth_formula").sort("qid")


def frozen_pairs(run: Path) -> tuple[pl.DataFrame, dict, list[Path]]:
    """Use the bound original matched LIB OOF vector and the original bench-shortlist positions."""
    b = ro.bench()
    listed, idx = ro.shortlist_index(b)
    positions = listed[np.argsort(idx)]
    cands_path = ro.S2 / "cands.parquet"
    score_path = run / "lib/oof.npy"
    receipt_path = run / "lib/scores.json"
    previous_path = run / "paired.json"
    if json.loads(receipt_path.read_text())["oof"] != file_digest(score_path):
        raise ValueError("original matched LIB score does not match its fit receipt")
    previous = json.loads(previous_path.read_text())["head_evidence"]
    cands = pl.read_parquet(cands_path, columns=["qid", "ik14", "in_library", "formula"])
    scores = np.load(score_path, mmap_mode="r")
    if scores.shape != (len(cands),) or not np.array_equal(np.sort(idx), np.arange(len(cands))):
        raise ValueError("original matched LIB score does not cover the shortlist")
    owner = np.searchsorted(b.query_off[1:], positions, side="right")
    if not np.array_equal(cands["qid"].to_numpy(), b.queries["qid"].to_numpy()[owner]):
        raise ValueError("shortlist positions do not match packed query order")
    np_queries = b.queries.filter(pl.col("pool") == "np", pl.col("cls").is_in(["C1", "C2"]))
    selected = np.flatnonzero(cands["qid"].is_in(np_queries["qid"].implode()).to_numpy())
    packed = np.full(len(b.rows["key"]), np.nan)
    packed[positions[selected]] = scores[selected]
    fused = ro.fuse_q(b, packed)[positions[selected]]
    if not np.isfinite(fused).all():
        raise ValueError("missing fused score on NP shortlist")
    rows = (
        cands[selected].with_columns(
            key=pl.Series(b.rows["key"][positions[selected]].astype(str)), lib_fused=pl.Series(fused),
        ).join(np_queries.select("qid", "query_id", "cls", "truth_key", "truth_formula"),
               on="qid", how="left", validate="m:1")
        .filter(pl.col("key") != "")
    )
    aliases = (
        rows.filter(pl.col("cls") == "C2", pl.col("key") == pl.col("truth_key"))
        .group_by("qid").agg(pl.col("ik14").n_unique().alias("drawings"))
        .filter(pl.col("drawings") > 1).height
    )
    return selected_pairs(rows), {"head": previous, "c2_queries_with_multiple_truth_drawings": aliases}, [
        cands_path, score_path, receipt_path, previous_path, ro.S2 / "pool_row.npy",
    ]


def describe_pairs(pairs: pl.DataFrame, query_smiles: pl.DataFrame, library: pl.DataFrame) -> pl.DataFrame:
    same_formula = pairs.filter(pl.col("cls") == "C2", pl.col("formula") == pl.col("truth_formula"))
    targets = same_formula.join(query_smiles, on=["qid", "truth_key", "truth_formula"], how="left", validate="1:1")
    reps = targets.join(library, on=["key", "formula"], how="left")
    smiles = pl.concat([reps["truth_smiles"], reps["smiles"]]).drop_nulls().unique().sort().to_list()
    chemistry = {r["smiles"]: r for r in annotate(smiles, workers=0).iter_rows(named=True)} if smiles else {}
    by_query: dict[int, set[str]] = {}
    for qid, p, r in reps.select("qid", "truth_smiles", "smiles").iter_rows():
        left, right = chemistry.get(p), chemistry.get(r)
        detail = (
            relation(left, right) if left and right and left["n_sugar"] is not None and right["n_sugar"] is not None
            else "uncertain"
        )
        by_query.setdefault(qid, set()).add(detail)

    detailed = [classify(qid, cls, same, by_query) for qid, cls, same in pairs.select(
        "qid", "cls", pl.col("formula") == pl.col("truth_formula"),
    ).iter_rows()]
    types = [
        "positional" if d == "substituent position" else
        "other same-formula" if d not in TYPES and d != "C1 truth" else d
        for d in detailed
    ]
    return pairs.with_columns(rival_type=pl.Series(types), relation=pl.Series(detailed))


def classify(qid: int, cls: str, same_formula: bool | None, relations: dict[int, set[str]]) -> str:
    if cls == "C1":
        return "C1 truth"
    if same_formula is None:
        return "uncertain"
    if not same_formula:
        return "different formula"
    choices = relations.get(qid, set())
    return next(iter(choices)) if len(choices) == 1 else "uncertain"


def add_evidence(pairs: pl.DataFrame, path: Path, name: str) -> pl.DataFrame:
    evidence = pl.read_parquet(path, columns=["qid", "key", "lib_lr"])
    if not evidence["lib_lr"].is_finite().fill_null(True).all():
        raise ValueError(f"{path}: nonfinite LR")
    return pairs.join(evidence.rename({"lib_lr": name}), on=["qid", "key"], how="left", validate="1:1")


def bf_stats(block: pl.DataFrame, name: str, truth: np.ndarray) -> dict:
    score = block[name].drop_nulls().to_numpy()
    margins = truth[:, None] - score[None, :]
    return {
        "total": len(block), "supported": len(score),
        "median_log_bf": float(np.median(score)) if len(score) else None,
        "above_one": int((score > 0).sum()), "above_ten": int((score > np.log(10)).sum()),
        "c1_truth_over_rival_auc": float(((margins > 0) + 0.5 * (margins == 0)).mean()) if margins.size else None,
    }


def summarize(pairs: pl.DataFrame, name: str) -> dict:
    truth = pairs.filter(pl.col("cls") == "C1")
    rivals = pairs.filter(pl.col("cls") == "C2")
    t = truth[name].drop_nulls().to_numpy()
    return {
        "c1_truth": bf_stats(truth, name, np.empty(0)),
        "c2_all": bf_stats(rivals, name, t),
        "c2_by_type": {r: bf_stats(rivals.filter(pl.col("rival_type") == r), name, t) for r in TYPES},
        "c2_by_relation": {r: bf_stats(g, name, t) for (r,), g in rivals.group_by("relation")},
    }


def verify_original(pairs: pl.DataFrame, previous: dict) -> None:
    for cls, label in (("C1", "c1_truth"), ("C2", "incumbent_best_library_rival")):
        block = pairs.filter(pl.col("cls") == cls)
        stats = bf_stats(block, "original", np.empty(0))
        expected = previous[label][f"np/{cls}"]
        if any(stats[k] != expected[k] for k in ("total", "supported", "above_one", "above_ten")):
            raise ValueError(f"{cls}: fixed cohort does not reproduce the published NP head counts")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="prior continuous LR run and matched LIB control")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hard-lr", type=Path, help="optional challenger table (qid, key, lib_lr)")
    args = ap.parse_args()
    lib_path = ro.DATA / "library/structures.parquet"
    queries_path = ro.DATA / "splits/queries.parquet"
    original_path = args.run / "evidence/bench_lr.parquet"
    with usage.Scope(whole=True) as scope:
        pairs, frozen, inputs = frozen_pairs(args.run)
        query_smiles = ro.read_queries(queries_path).select(
            "qid", truth_key="key", truth_smiles="smiles", truth_formula="formula",
        )
        library = (
            pl.scan_parquet(lib_path).select("key", "formula", "smiles")
            .filter(pl.col("key").is_in(pairs.filter(pl.col("cls") == "C2")["key"].implode()))
            .unique().collect()
        )
        pairs = describe_pairs(pairs, query_smiles, library)
        pairs = add_evidence(pairs, original_path, "original")
        verify_original(pairs, frozen["head"])
        stats = {"original": summarize(pairs, "original")}
        inputs.extend((lib_path, queries_path, original_path, Path(__file__)))
        if args.hard_lr is not None:
            inputs.append(args.hard_lr)
            pairs = add_evidence(pairs, args.hard_lr, "hard")
            common = pairs.filter(pl.col("original").is_not_null(), pl.col("hard").is_not_null())
            stats["hard"] = summarize(pairs, "hard")
            stats["common_supported"] = {name: summarize(common, name) for name in ("original", "hard")}
        args.out.mkdir(parents=True, exist_ok=True)
        pairs.sort("qid").write_parquet(args.out / "rival_types.parquet")
        report = {
            "stats": stats,
            "c2_queries_with_multiple_truth_drawings": frozen["c2_queries_with_multiple_truth_drawings"],
            "stereo_scope": "Stereo-only variants share the metric key and cannot be distinct C2 rivals. "
                            "Multiple standard truth drawings include tautomer aliases and cannot identify stereo alone.",
            "chemistry_scope": "Same-formula relations require agreement across available library SMILES. "
                               "Glycoside position also includes linkage changes with the same detected sugar units.",
            "annotation_cache": annotation_cache_name(),
            "inputs": {str(p): file_digest(p) for p in inputs},
        }
    report.update(usage=scope.report(), process=usage.process())
    (args.out / "rival_types.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
