"""Prepare and publish inverse scores for the held roster's truth-formula representatives."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.e2s.isomers import IsomerStore
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.structure.graph import HeapStrings
from scripts.bench.refit_inverse_scores import prepare
from scripts.bench.refit_reference import checked

PANELS = ("enveda", "np")
FEATURES = ("inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max")
KEYS = ("pop", "local", "input_qid", "qid", "isomer_row")
MEAN_TOLERANCE = 1e-5
PARITY_FIELDS = ("means_match", "maxima_exact", "support_equal", "each_query_supported", "top64_equal")
BF16_ABSOLUTE_TOLERANCE = 2**-7
BF16_RELATIVE_TOLERANCE = .02


def plan_parts(queries: pl.DataFrame, maximum: int, first_limit: int) -> list[dict]:
    """Slice the candidate axis. Every candidate retains all its query's acquisitions."""
    parts = []
    offset = 0
    for panel in PANELS:
        start, pairs, spans, count = offset, 0, [], 0
        for qid, first, n, scans in (queries.filter(pl.col("pop") == panel)
                                     .select("qid", "f_start", "f_reps", pl.col("spectra").list.len()).iter_rows()):
            if scans < 1 or scans > first_limit or n < 1:
                raise ValueError(f"invalid physical catalogue or spectrum range for qid {qid}")
            while n:
                limit = first_limit if count < 2 else maximum
                take = min(n, (limit - pairs) // scans)
                if take:
                    spans.append([qid, first, first + take])
                    first, n, offset = first + take, n - take, offset + take
                    pairs += take * scans
                else:
                    parts.append({"pop": panel, "start": start, "stop": offset, "pairs": pairs, "spans": spans})
                    start, pairs, spans, count = offset, 0, [], count + 1
        if spans:
            parts.append({"pop": panel, "start": start, "stop": offset, "pairs": pairs, "spans": spans})
    return parts


def plan(data: Path, roster: Path, out: Path, maximum: int, first_limit: int) -> dict:
    manifest = roster / "manifest.json"
    roster_snapshot = out / "roster.json"
    roster_snapshot.write_bytes(manifest.read_bytes())
    root = json.loads(roster_snapshot.read_text())
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    if root["isomer_build"] != store.meta["build"]:
        raise ValueError("the roster and isomer store use different row spaces")
    queries = (pl.scan_parquet(checked(roster / "queries.parquet", root["outputs"]["queries.parquet"]))
               .filter(pl.col("pop").is_in(PANELS))
               .select("pop", pl.col("local").cast(pl.UInt32), "qid", pl.col("scans").alias("spectra"),
                       "tgroup", "f_start", "f_reps", "key", "formula")
               .collect())
    group = queries["tgroup"].to_numpy()
    if (not queries["qid"].is_sorted() or queries["qid"].n_unique() != len(queries) or (group < 0).any()
            or not np.array_equal(store.group_off[group], queries["f_start"].to_numpy())
            or not np.array_equal(store.group_rep[group], queries["f_reps"].to_numpy())):
        raise ValueError("the roster panel rows do not bind canonical truth-formula representatives")
    bridges, releases = [], {}
    for panel in PANELS:
        panel_rows = queries.filter(pl.col("pop") == panel)
        release = data / "bench" / f"{panel}-series/input-v1"
        signed = json.loads((release / "manifest.json").read_text())
        answers = pl.read_parquet(checked(release / "answers.parquet", signed["outputs"]["answers.parquet"]))
        inputs = read_queries(checked(release / "input/queries.parquet", signed["outputs"]["input/queries.parquet"]))
        pairs = (panel_rows.join(answers.rename({"qid": "local"}), on=["local", "key", "formula"], validate="1:1")
                 .join(inputs.select(pl.col("qid").cast(pl.UInt32).alias("input_qid"), "molecule_id"),
                       on="molecule_id", validate="1:1").select("qid", "input_qid"))
        if not pairs.height or not pairs.height == panel_rows.height == answers.height == inputs.height:
            raise ValueError(f"incomplete panel and reader qid mapping for {panel}")
        bridges.append(pairs)
        releases[panel] = receipt.file_digest(release / "manifest.json")
    queries = queries.join(pl.concat(bridges), on="qid", validate="1:1", maintain_order="left").drop("key", "formula")
    queries.write_parquet(out / "queries.parquet")
    parts = plan_parts(queries, maximum, first_limit)
    counts = {
        panel: {"queries": queries.filter(pl.col("pop") == panel).height,
                "rows": sum(p["stop"] - p["start"] for p in parts if p["pop"] == panel),
                "pairs": sum(p["pairs"] for p in parts if p["pop"] == panel)}
        for panel in PANELS
    }
    return {"roster": receipt.file_digest(roster_snapshot), "source_queries": root["outputs"]["queries.parquet"],
            "panel_releases": releases,
            "isomer_build": root["isomer_build"], "parts": parts, "counts": counts, "scope_name": "truth_formula"}


def draw_rows(part: dict, queries: pl.DataFrame, store: IsomerStore,
              sample: np.ndarray | None = None) -> pl.DataFrame:
    heap = HeapStrings(store.smiles_heap, store.smiles_off)
    groups = dict(queries.select("qid", "tgroup").iter_rows())
    qid_type = queries.schema["qid"]
    chunks = []
    for qid, lo, hi in part["spans"]:
        group = groups[qid]
        if sample is not None:
            rows = sample[lo:hi]
            ids, inverse = np.unique(store.group_of(rows), return_inverse=True)
            formulas = np.asarray([store.formula(g) for g in ids])[inverse]
            if len(rows) != hi - lo or np.any(ids == group):
                raise ValueError(f"the off-formula draw changed for qid {qid}")
            chunks.append(pl.DataFrame({"isomer_row": rows, "ik14": store.ik14[rows],
                                        "smiles": store.smiles(rows), "formula": formulas})
                          .with_columns(pl.lit(qid, dtype=qid_type).alias("qid"), pl.col("ik14").cast(pl.String))
                          .select("isomer_row", "ik14", "smiles", "qid", "formula"))
            continue
        formula_start = int(store.group_off[group])
        if not formula_start <= lo < hi <= formula_start + int(store.group_rep[group]):
            raise ValueError(f"physical rows leave the signed catalogue for qid {qid}")
        chunks.append(pl.DataFrame({
            "isomer_row": np.arange(lo, hi, dtype=np.uint32),
            "ik14": store.ik14[lo:hi],
            "smiles": heap.series(lo, hi),
        }).with_columns(pl.lit(qid, dtype=qid_type).alias("qid"), pl.lit(store.formula(group)).alias("formula"),
                        pl.col("ik14").cast(pl.String)))
    return pl.concat(chunks)


def sample_rows(plan: Path, spec: dict) -> np.ndarray | None:
    if spec["scope_name"] != "other_formula_sample":
        return None
    rows = checked(plan / "isomer_rows.npy", spec["outputs"]["isomer_rows.npy"])
    return np.load(rows, mmap_mode="r", allow_pickle=False)


def pack(a, out: Path) -> dict:
    manifest = a.plan / "manifest.json"
    spec = json.loads(manifest.read_text())
    qfile = checked(a.plan / "queries.parquet", spec["outputs"]["queries.parquet"])
    roster = json.loads(checked(a.plan / "roster.json", spec["roster"]).read_text())
    store = IsomerStore.open(a.data / "e2s/isomers", unmasked=True)
    if store.meta["build"] != spec["isomer_build"]:
        raise ValueError("the packed part addresses a different isomer store")
    part = spec["parts"][a.part]
    candidates = draw_rows(part, pl.read_parquet(qfile), store, sample_rows(a.plan, spec))
    path = a.data / "corpus/spectra_store"
    corpus_meta = roster["inputs"]["corpus/spectra_store/meta.parquet"]
    checked(path / "meta.parquet", corpus_meta)
    spectra = SpectrumStore(path)
    config = json.loads(a.recipe.read_text())
    result = prepare(qfile, None, spectra, config, part, out, a.workers, candidates=candidates,
                     maximum_block_pairs=a.max_block_pairs, random_cache_reads=True, compact_cache_reads=True)
    return result | {"roster": spec["roster"], "donors": spec["outputs"]["queries.parquet"],
                     "plan": receipt.file_digest(manifest), "corpus_meta": corpus_meta}


def verify_rows(scored: pl.DataFrame, part: dict, sample: np.ndarray | None = None) -> None:
    offset = 0
    for qid, first, end in part["spans"]:
        rows = scored.slice(offset, end - first)
        expected = np.arange(first, end) if sample is None else sample[first:end]
        if not (rows["qid"] == qid).all() or not np.array_equal(rows["isomer_row"].to_numpy(), expected):
            raise ValueError(f"inverse scores changed physical order for qid {qid}")
        offset += end - first
    if offset != len(scored):
        raise ValueError("inverse scores have extra physical rows")


def top_rows(frame: pl.DataFrame) -> pl.DataFrame:
    return (frame.filter(pl.col("joint_mean").is_finite())
            .sort(["qid", "joint_mean", "isomer_row"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(64))


def terminal_fit(a) -> tuple[dict, dict]:
    run = json.loads(a.finished.read_text())
    checkpoint = run["checkpoint"]
    manifest = a.prepared / "manifest.json"
    runtime = receipt.file_digest(manifest)
    if run["status"]["status"] != "completed" or runtime != run["inputs"]:
        raise ValueError("the clean read requires the terminal checkpoint and its sealed runtime")
    return checkpoint, runtime


def canary(a, out: Path) -> dict:
    checkpoint, runtime = terminal_fit(a)
    fit = json.loads((a.prepared / "manifest.json").read_text())
    best = checked(Path(fit["run"]) / "best.pt", checkpoint)
    selected = [a.packs / f"{i:04d}" for i in (0, 1)]
    packs = [json.loads((p / "manifest.json").read_text()) for p in selected]
    if packs[0]["part"]["pop"] != packs[1]["part"]["pop"] or len(packs[0]["blocks"]) < 6:
        raise ValueError("the canary requires two native parts from one panel and six scored blocks in the first")
    if any(packs[0][name] != packs[1][name] for name in ("plan", "roster", "donors", "corpus_meta")):
        raise ValueError("the canary packs belong to different physical inputs")
    common = [sys.executable, "-m", "scripts.bench.refit_inverse_scores", "read",
              "--data", str(a.data), "--prepared-fit", str(a.prepared), "--checkpoint", str(best),
              "--pack", str(selected[0])]
    if a.reuse_grouped is not None:
        for name in ("traced", "second", "warm-repeat"):
            (out / name).symlink_to((a.reuse_grouped / name).resolve(), target_is_directory=True)
        (out / "single-reference").symlink_to(a.reuse_reference.resolve(), target_is_directory=True)
    else:
        pinned = ["--pin-inputs"] if a.pin_inputs else []
        subprocess.run([*common, *pinned, "--out", str(out / "traced"), "--trace-first-part", "--next-part",
                        str(selected[1]), str(out / "second"), "--next-part", str(selected[0]),
                        str(out / "warm-repeat")], check=True)
        subprocess.run([*common, "--out", str(out / "single-reference")], check=True)
    reports = {}
    tables = {}
    for name in ("traced", "second", "warm-repeat", "single-reference"):
        path = out / name / "manifest.json"
        result = json.loads(path.read_text())
        index = int(name == "second")
        expected = {"checkpoint": checkpoint, "runtime": runtime, "part": packs[index]["part"],
                    "pack": receipt.file_digest(selected[index] / "manifest.json"), "roster": packs[index]["roster"],
                    "donors": packs[index]["donors"], "plan": packs[index]["plan"],
                    "corpus_meta": packs[index]["corpus_meta"], "scorer": fit["files"]["runtime/src/casmi/inverse/score.py"]}
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError(f"the canary route {name} changed its checkpoint, runtime or physical pack")
        if result["timing"].get("pinned_inputs", False) != (a.pin_inputs and name != "single-reference"):
            raise ValueError(f"the canary route {name} used a different input transfer mode")
        reports[name] = receipt.file_digest(path)
        scored = pl.read_parquet(checked(path.with_name("inverse.parquet"), result["outputs"]["inverse.parquet"]))
        verify_rows(scored, result["part"])
        tables[name] = scored
    comparisons = {name: compare_scores(tables[name], tables["single-reference"])
                   for name in ("traced", "warm-repeat")}
    passed = parity_passed(comparisons)
    return {"checkpoint": checkpoint, "runtime": runtime, "plan": packs[0]["plan"], "parts": reports,
            "comparisons": comparisons, "passed": passed, "pinned_inputs": a.pin_inputs,
            "reused_routes": a.reuse_grouped is not None,
            "mean_tolerance": {"absolute": MEAN_TOLERANCE, "relative": MEAN_TOLERANCE}}


def compare_scores(candidate: pl.DataFrame, reference: pl.DataFrame) -> dict:
    issued = top_rows(reference).select("qid", "isomer_row")
    expected, actual = [frame.select(FEATURES).to_numpy() for frame in (reference, candidate)]
    valid = np.isfinite(expected) & np.isfinite(actual)
    return {
        "means_match": np.allclose(expected[:, ::2], actual[:, ::2], rtol=MEAN_TOLERANCE,
                                   atol=MEAN_TOLERANCE, equal_nan=True),
        "maxima_exact": np.array_equal(expected[:, 1::2], actual[:, 1::2], equal_nan=True),
        "support_equal": np.array_equal(np.isfinite(expected), np.isfinite(actual)),
        "each_query_supported": issued["qid"].n_unique() == reference["qid"].n_unique() > 0,
        "max_abs_score_difference": float(np.max(np.abs(expected[valid] - actual[valid]), initial=0.0)),
        "changed_cells": int(np.count_nonzero(expected[valid] != actual[valid])),
        "top64_equal": top_rows(candidate).select("qid", "isomer_row").equals(issued),
    }


def parity_passed(comparisons: dict) -> bool:
    return (set(comparisons) == {"traced", "warm-repeat"}
            and all(all(row[key] for key in PARITY_FIELDS)
                    for row in comparisons.values()))


def admission_check(scored: Path, reference: Path, binding: dict) -> dict:
    path = reference / "manifest.json"
    archive = json.loads(path.read_text())
    keys = ("pack", "checkpoint", "runtime", "scorer", "plan", "part", "corpus_meta")
    if any(archive[key] != binding[key] for key in keys) or archive["timing"].get("pinned_inputs", False):
        raise ValueError("the same-lease admission reference changed its physical inputs or scorer")
    columns = ("qid", "isomer_row", *FEATURES)
    expected = pl.read_parquet(checked(reference / "inverse.parquet", archive["outputs"]["inverse.parquet"]), columns=columns)
    actual = pl.read_parquet(scored, columns=columns)
    verify_rows(expected, binding["part"])
    verify_rows(actual, binding["part"])
    comparison = compare_scores(actual, expected)
    return {"reference": receipt.file_digest(path), "comparison": comparison,
            "passed": all(comparison[name] for name in PARITY_FIELDS)}


def verify_admission(binding: dict, reference: dict, checkpoint: dict, runtime: dict, scorer: dict) -> bool:
    manifest = json.loads(checked(Path(binding["path"]), binding["manifest"]).read_text())
    result = manifest["qualification"]
    if (manifest["checkpoint"], manifest["runtime"], manifest["scorer"], result["reference"], result["passed"]) != (
            checkpoint, runtime, scorer, reference, binding["passed"]):
        raise ValueError("the score part points to a different same-lease admission")
    return result["passed"] and all(result["comparison"][name] for name in PARITY_FIELDS)


def cross_run_comparison(actual: pl.DataFrame, reference: pl.DataFrame) -> dict:
    keys = ["qid", "isomer_row"]
    if not actual.select(keys).equals(reference.select(keys)):
        raise ValueError("the cross-run scores do not address identical candidates")
    expected, got = (frame.select(FEATURES).to_numpy() for frame in (reference, actual))
    finite = np.isfinite(expected) & np.isfinite(got)
    support = np.isfinite(expected)
    scale = np.abs(expected)
    scale[:, 4] = scale[:, 0] + scale[:, 2]
    scale[:, 5] = np.maximum(scale[:, 0], scale[:, 1]) + np.maximum(scale[:, 2], scale[:, 3])
    distance = np.zeros_like(expected)
    np.subtract(expected, got, out=distance, where=finite)
    distance = np.abs(distance)
    limit = BF16_ABSOLUTE_TOLERANCE + BF16_RELATIVE_TOLERANCE * scale
    misses = ((distance > limit) & finite).sum(axis=0)
    ranked = [top_rows(frame).with_columns(pl.col("qid").cum_count().over("qid").alias("rank"))
              .select(*keys, "rank", "joint_mean") for frame in (reference, actual)]
    old, new = ranked
    changes = (old.join(new.select(*keys, "rank"), on=keys, how="full", coalesce=True, suffix="_new")
               .filter(pl.col("rank").ne_missing(pl.col("rank_new"))))
    membership = not changes.select(pl.col("rank").is_null() | pl.col("rank_new").is_null()).to_series().any()
    adjacent, largest_gap = False, None
    if membership:
        swapped = changes.join(old.select("qid", "rank", "joint_mean").rename({"rank": "rank_new", "joint_mean": "rival"}),
                               on=["qid", "rank_new"], how="left", validate="m:1")
        gap = (swapped["joint_mean"] - swapped["rival"]).abs()
        tolerance = BF16_ABSOLUTE_TOLERANCE + BF16_RELATIVE_TOLERANCE * swapped["joint_mean"].abs()
        adjacent = bool(((swapped["rank"].cast(pl.Int64) - swapped["rank_new"]).abs() == 1).all() and (gap <= tolerance).all())
        largest_gap = gap.max() if len(gap) else 0.0
    support_equal = np.array_equal(support, np.isfinite(got)) and old["qid"].n_unique() == reference["qid"].n_unique() > 0
    return {"policy": "bf16-cross-run-v1", "absolute_tolerance": BF16_ABSOLUTE_TOLERANCE,
            "relative_tolerance": BF16_RELATIVE_TOLERANCE,
            "score_scale": "component magnitude; joint mean sum of component magnitudes; joint max component envelopes",
            "support_equal": support_equal, "outside_tolerance": dict(zip(FEATURES, misses.tolist(), strict=True)),
            "max_abs_score_difference": float(distance.max(initial=0.0)), "top64_membership_equal": membership,
            "adjacent_within_tolerance": adjacent, "changed_top64_positions": changes.height,
            "changed_queries": changes["qid"].n_unique(), "largest_reference_swap_gap": largest_gap,
            "passed": bool(support_equal and not misses.any() and membership and adjacent)}


def review_admission(binding: dict, reference: Path, reference_id: dict, checkpoint: dict, runtime: dict, scorer: dict) -> dict:
    strict = verify_admission(binding, reference_id, checkpoint, runtime, scorer)
    if strict:
        return {"strict": True, "passed": True}
    archive = json.loads(checked(reference / "manifest.json", reference_id).read_text())
    path = Path(binding["path"])
    admission = json.loads(checked(path, binding["manifest"]).read_text())
    columns = ("qid", "isomer_row", *FEATURES)
    old = pl.read_parquet(checked(reference / "inverse.parquet", archive["outputs"]["inverse.parquet"]), columns=columns)
    new = pl.read_parquet(checked(path.with_name("inverse.parquet"), admission["outputs"]["inverse.parquet"]), columns=columns)
    return {"strict": False, **cross_run_comparison(new, old)}


def require_canary(path: Path, checkpoint: dict, runtime: dict, catalogue_plan: dict) -> dict:
    gate = json.loads(path.read_text())
    comparisons = gate["comparisons"]
    if ((gate["checkpoint"], gate["runtime"], gate["plan"]) != (checkpoint, runtime, catalogue_plan)
            or not parity_passed(comparisons)):
        raise ValueError("the held inverse read requires a matched production canary")
    return receipt.file_digest(path)


def strict_regime(prepared: Path, roster: dict) -> str:
    fit = json.loads((prepared / "manifest.json").read_text())
    protected, negative = fit["protected"], fit["negative"]
    whole = roster["inputs"]["bench/series-guard/wfsr-tuebingen-v2/manifest.json"]
    external = roster["inputs"]["splits/panel_enveda_ext_frozen.parquet"]["sha256"]
    if (protected["whole_source"] != whole or negative["whole_source"] != whole
            or protected["zenodo"] != external or not 0 < negative["protected_keys"] == protected["keys"]
            or not all(negative["sources"][source]["training_veto"] for source in ("decoys", "foreign", "hard"))):
        raise ValueError("the terminal inverse fit does not bind the roster's strict negative regime")
    return "strict"


def publish(a, out: Path) -> dict:
    manifest = a.plan / "manifest.json"
    spec = json.loads(manifest.read_text())
    plan_digest = receipt.file_digest(manifest)
    roster = json.loads(checked(a.plan / "roster.json", spec["roster"]).read_text())
    corpus_meta = roster["inputs"]["corpus/spectra_store/meta.parquet"]
    queries = pl.read_parquet(checked(a.plan / "queries.parquet", spec["outputs"]["queries.parquet"]),
                              columns=["pop", "local", "input_qid", "qid"]).with_columns(pl.col("pop").cast(pl.String))
    checkpoint, runtime = terminal_fit(a)
    gate = require_canary(a.canary, checkpoint, runtime, spec.get("canary_plan", plan_digest))
    sample = sample_rows(a.plan, spec)
    qualified = json.loads(a.canary.read_text())
    pinned = qualified["pinned_inputs"]
    scorer = json.loads((a.prepared / "manifest.json").read_text())["files"]["runtime/src/casmi/inverse/score.py"]
    reference = a.canary.parent / "single-reference"
    reference_id = qualified["parts"]["single-reference"]
    regime = strict_regime(a.prepared, roster)
    top = []
    members = {}
    admissions = {}
    invalid = 0
    sink = None
    try:
        for i, part in enumerate(spec["parts"]):
            root = a.scores / f"{i:04d}"
            signed = root / "manifest.json"
            found = json.loads(signed.read_text())
            expected = {"roster": spec["roster"], "donors": spec["outputs"]["queries.parquet"],
                        "part": part, "runtime": runtime, "checkpoint": checkpoint, "plan": plan_digest,
                        "corpus_meta": corpus_meta, "scorer": scorer}
            if any(found.get(k) != v for k, v in expected.items()) or found["timing"].get("pinned_inputs", False) != pinned:
                raise ValueError(f"inverse score slice has a different physical input: {root}")
            if i >= 2 or sample is not None:
                gate_binding = found["admission"]
                gate_id = gate_binding["manifest"]["sha256"]
                if gate_id not in admissions:
                    review = review_admission(gate_binding, reference, reference_id, checkpoint, runtime, scorer)
                    if not review["passed"]:
                        raise ValueError("the inverse group is unqualified and its score parts are held for review")
                    admissions[gate_id] = {"binding": gate_binding, "review": review}
                elif gate_binding != admissions[gate_id]["binding"]:
                    raise ValueError(f"inverse part {i} changed its admission binding")
            scores = pl.read_parquet(checked(root / "inverse.parquet", found["outputs"]["inverse.parquet"]),
                                     columns=["qid", "isomer_row", *FEATURES])
            verify_rows(scores, part, sample)
            scores = scores.join(queries, on="qid", how="left", validate="m:1", maintain_order="left").select(*KEYS, *FEATURES)
            invalid += scores.filter(~pl.col("joint_mean").is_finite() | pl.col("joint_mean").is_null()).height
            top.append(top_rows(scores))
            table = scores.to_arrow()
            if sink is None:
                sink = pq.ParquetWriter(out / "rows.parquet", table.schema, compression="zstd")
            sink.write_table(table)
            members[str(i)] = receipt.file_digest(signed)
    finally:
        if sink is not None:
            sink.close()
    top_rows(pl.concat(top)).with_columns(pl.col("qid").cum_count().over("qid").alias("rank")).write_parquet(out / "top64.parquet")
    if sample is not None:
        os.link(checked(a.plan / "weights.parquet", spec["outputs"]["weights.parquet"]), out / "weights.parquet")
    return {"roster": spec["roster"], "plan": plan_digest, "counts": spec["counts"], "canary": gate,
            "admissions": list(admissions.values()),
            "scope_name": spec["scope_name"], "checkpoint": checkpoint, "runtime": runtime, "parts": members,
            "unsupported_joint_rows": invalid, "top_k": 64, "top_score": "joint_mean", "tie_break": "isomer_row",
            "negative_regime": regime, "local_join": ["pop", "local", "isomer_row"],
            "input_join": ["pop", "input_qid", "isomer_row"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "pack", "canary", "publish"))
    for name in ("data", "out", "roster", "plan", "recipe", "packs", "scores", "prepared", "finished", "canary"):
        parser.add_argument(f"--{name}", required=name in ("data", "out"), type=Path)
    parser.add_argument("--part", type=int)
    parser.add_argument("--max-pairs", type=int, default=1_000_000)
    parser.add_argument("--first-pairs", type=int, default=384_000)
    parser.add_argument("--max-block-pairs", type=int, default=64_000)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    parser.add_argument("--pin-inputs", action="store_true", help="use pinned prefetch for the grouped canary")
    parser.add_argument("--reuse-grouped", type=Path, help="audit a preserved grouped canary")
    parser.add_argument("--reuse-reference", type=Path, help="the preserved independent pageable reference")
    a = parser.parse_args()
    required = {"plan": ("roster",), "pack": ("plan", "recipe", "part"), "canary": ("packs", "prepared", "finished"),
                "publish": ("plan", "scores", "prepared", "finished", "canary")}
    if any(getattr(a, name) is None for name in required[a.phase]):
        parser.error(f"{a.phase} requires {', '.join(required[a.phase])}")
    if a.phase == "pack" and a.part < 0:
        parser.error("a pack needs a nonnegative part index")
    if (a.reuse_grouped is None) != (a.reuse_reference is None) or (a.reuse_grouped is not None and a.phase != "canary"):
        parser.error("canary replay requires both saved grouped and reference inputs")
    if not 1 <= a.first_pairs <= a.max_pairs or not 1 <= a.max_block_pairs:
        parser.error("choose positive part and block bounds and a first-part bound within the part size")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as temporary:
        stage = Path(temporary)
        storage = {}
        if a.phase == "pack":
            fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "--target", str(stage)], text=True).strip()
            if fs == "btrfs":
                subprocess.run(["chattr", "+C", str(stage)], check=True)
            storage = {"filesystem": fs, "nocow": fs == "btrfs"}
        with usage.Scope(whole=a.phase != "pack") as scope:
            if a.phase == "plan":
                result = plan(a.data, a.roster, stage, a.max_pairs, a.first_pairs)
            elif a.phase == "pack":
                result = pack(a, stage)
            elif a.phase == "canary":
                result = canary(a, stage)
            else:
                result = publish(a, stage)
        outputs = {path.name: receipt.file_digest(path) for path in stage.iterdir() if path.is_file()}
        receipt.write(stage / "manifest.json", result | {"format": 1, "driver": receipt.file_digest(Path(__file__)),
                                                        "scope": scope.report(), "outputs": outputs, "storage": storage})
        stage.rename(a.out)
    if a.phase == "canary" and not result["passed"]:
        raise RuntimeError(f"the production canary failed score parity. Receipts are retained at {a.out}")


if __name__ == "__main__":
    main()
