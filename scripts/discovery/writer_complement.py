"""Replay distinct offer budgets on the fixed masked development problem.

Run via cpujob as python -m scripts.discovery.writer_complement.
The offer planner never receives a target key. This grades presence, not ranking.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import parse_formula
from casmi.eval.replay import require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process

DATA = Path("data")
REACH = "tmp/reach_vs_order_20261211/"
V5 = "tmp/writer_v5_v4_20261128/"
PHYSICAL = "tmp/ranker_union_20261128/formula-picker-panels/score/w1/queries.parquet"
SOURCES = {
    REACH + "writer_audit.parquet": "d0e2c5ba619afeb22429178b685e0246f7582e87d871ff0812bc52578a5418f6",
    REACH + "edit_reach.parquet": "3a0e6d5ea299a3c881e135e947ea2188aafb9f92a4c9372ee9b3507f085a2987",
    REACH + "v32_rows.parquet": PINS["issued_keys"],
    "tmp/gc_v4_c3_eval_20261210/gc_v4_candidates_c3_only.parquet": "b092bc3d1cdbd2d3f95010ab3e42448ce5813e4511e48ce08b856c614de32438",
    V5 + "outer-issue/issue.json": "dca095f63af61418210e2f49c63ad867376c172dd541397fe47a67d2b7243255",
    "roster/v2/writes/c2-served/rows.parquet": "08296ec5b29686d9c7772f136b116d4ae8cd76b62222da3ad3ce96e2b7009bb7",
    "roster/v2/queries.parquet": "cd933df716c6af74f7430f302fc8bf09dc8f69c6b1c76f880b35019c56db118a",
    "splits/queries.parquet": "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f",
}
BUDGETS = (1, 4, 8, 12, 16, 24, 48)


def _collect(keys: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(keys))


def plan(base: Sequence[str], streams: Sequence[Sequence[str]], residual: bool) -> list[str]:
    """Take turns offering one novel key per stream, in native order."""
    seen = set(base) if residual else set()
    cursors = [iter(s) for s in streams]
    result = []
    while cursors:
        live = []
        for stream in cursors:
            for key in stream:
                if key not in seen:
                    seen.add(key)
                    result.append(key)
                    live.append(stream)
                    break
        cursors = live
    return result


def qualify(physical: pl.DataFrame, declared: pl.DataFrame) -> pl.DataFrame:
    """An absent V5 tape earns zero. A misbound tape is a protocol error."""
    joined = physical.join(declared, on="qid", how="inner", validate="1:1")
    require(joined["spectra"].equals(joined["spectra_right"]), "different acquisition order")
    return joined.drop("spectra_right")


def _v5(inputs: dict[str, Path], manifest: dict, panel: pl.DataFrame):
    issue = json.loads(inputs[V5 + "outer-issue/issue.json"].read_text())

    def bind(name: str, entry: dict) -> Path:
        path = checked(DATA / name, entry["sha256"])
        require(path.stat().st_size == entry["bytes"], "size mismatch")
        manifest[name] = entry["sha256"]
        return path

    decode = json.loads(bind(V5 + "outer-decode/decode.json", issue["decode"]).read_text())
    fit = json.loads(bind(V5 + "fit/fit.json", issue["fit"]).read_text())
    roles = json.loads(bind(V5 + "roles-fit/roles.json", fit["inputs"]["roles"]).read_text())
    require(
        fit["outputs"]["generator_checkpoint"] == issue["checkpoint"] == decode["checkpoint"]
        and issue["fit"] == decode["fit"]
        and roles["zero_exposure"] is True,
        "unbound writer",
    )
    embargo = np.load(bind(V5 + "roles-fit/forbidden_keys.npy", roles["outputs"]["forbidden_keys.npy"]))
    require(
        np.isin(np.asarray(panel["truth_key"], dtype="S14"), embargo).all(), "target outside writer guard"
    )
    (entry,) = [x for path, x in decode["inputs"].items() if path.endswith("/data/" + PHYSICAL)]
    physical = pl.read_parquet(bind(PHYSICAL, entry))

    def issued(name):
        return pl.read_parquet(bind(V5 + "outer-issue/w1/" + name, issue["outputs"]["w1/" + name]))

    signed = issued("queries.parquet")
    require(
        signed.select("qid", "bag_id").sort("qid").equals(physical.select("qid", "bag_id").sort("qid")),
        "changed query bags",
    )
    offered = issued("offers.parquet").sort("qid", "source_rank")
    require(not offered.select("qid", "metric_key").is_duplicated().any(), "duplicate V5 key")
    offered = offered.group_by("qid", maintain_order=True).agg("metric_key", "source_rank")
    available = signed.join(offered, on="qid", how="left", validate="1:1")
    require(
        all(
            n == len(keys or []) and (ranks or []) == list(range(1, n + 1)) and n <= 48
            for n, keys, ranks in available.select("offered", "metric_key", "source_rank").iter_rows()
        ),
        "partial V5 offers",
    )
    eligible = qualify(panel.select("qid", "spectra"), physical)
    require(eligible.height == 143, "changed V5 support")
    return eligible.join(
        available.select("qid", "bag_id", "metric_key", "formulas"), on=["qid", "bag_id"], validate="1:1"
    ), issue["checkpoint"]


def _c2(inputs, panel):
    mapping = (
        pl.read_parquet(
            inputs["roster/v2/queries.parquet"], columns=["qid", "local", "scans", "mol_id", "pop"]
        )
        .filter(pl.col("pop") == "eval")
        .select(
            pl.col("qid").alias("roster_id"),
            pl.col("local").cast(pl.Int64).alias("qid"),
            pl.col("scans").cast(pl.List(pl.Int64)).alias("spectra"),
            pl.col("mol_id").cast(pl.Int64),
        )
    )
    aligned = qualify(panel.select("qid", "spectra", "mol_id"), mapping)
    require(
        len(aligned) == len(panel) and aligned["mol_id"].equals(aligned["mol_id_right"]),
        "changed c2 population",
    )
    c2 = (
        pl.scan_parquet(inputs["roster/v2/writes/c2-served/rows.parquet"])
        .filter(pl.col("source") == "eval_lists_v1")
        .select(pl.col("qid").alias("roster_id"), "metric_key", "rank")
        .join(aligned.select("roster_id", "qid").lazy(), on="roster_id")
        .sort("qid", "rank", "metric_key")
        .group_by("qid", maintain_order=True)
        .agg("metric_key")
        .collect()
    )
    return {qid: _collect(keys) for qid, keys in c2.iter_rows()}


def _read():
    manifest = dict(SOURCES)
    inputs = {key: checked(DATA / key, sha) for key, sha in SOURCES.items()}
    fixed, cells = roster(DATA)
    queries = (
        pl.read_parquet(
            inputs["splits/queries.parquet"], columns=["mol_id", "formula", "spectra", "pool", "cls"]
        )
        .with_row_index("qid")
        .with_columns(pl.col("qid").cast(pl.Int64))
    )
    q = (
        fixed.filter(pl.Series(cells["c3"]))
        .with_columns(pl.col("uid").str.extract(r"^w1:(\d+)(?::c3)?$", 1).cast(pl.Int64).alias("mol_id"))
        .join(queries, on="mol_id", validate="1:1")
        .join(
            pl.read_parquet(
                inputs[REACH + "writer_audit.parquet"],
                columns=["uid", "qid", "truth_trained", "truth_in_prior_keys", "w_truth", "nonw_truth"],
            ),
            on=["uid", "qid"],
            validate="1:1",
        )
        .join(pl.read_parquet(inputs[REACH + "edit_reach.parquet"]), on="uid", validate="1:1")
        .sort("uid")
    )
    require(
        q.height == q["truth_key"].n_unique() == 238 and q["w_excl"].equals(q["w_truth"] & ~q["nonw_truth"]),
        "changed masked roster",
    )
    require(not (q["truth_trained"] | q["truth_in_prior_keys"]).any(), "exposed historical writer")
    v5, checkpoint = _v5(inputs, manifest, q)
    c2 = _c2(inputs, q)
    queries = q.join(
        v5.rename({"metric_key": "v5_keys"}), on="qid", how="left", validate="1:1", maintain_order="left"
    )
    gcfile = next(v for k, v in inputs.items() if k.endswith("gc_v4_candidates_c3_only.parquet"))
    gc = pl.read_parquet(gcfile, columns=["query_id", "metric_key", "s_ret", "gc_score"]).sort(
        ["query_id", "s_ret", "gc_score", "metric_key"], descending=[False, True, True, False]
    )
    require(
        not gc.select("query_id", "metric_key").is_duplicated().any()
        and set(gc["query_id"]) <= set(q["uid"]),
        "GC roster/key mismatch",
    )
    by_id = dict(gc.group_by("query_id", maintain_order=True).agg("metric_key").iter_rows())
    v32 = (
        pl.scan_parquet(inputs[REACH + "v32_rows.parquet"])
        .select("uid", "mk", "score", "is_alt_precursor_hyp")
        .join(q.select("uid").lazy(), on="uid")
        .collect()
    )
    require((v32["score"].is_null() == (v32["is_alt_precursor_hyp"] != 0)).all(), "v32 score mask")
    rank = (
        v32.group_by("uid", "mk")
        .agg(pl.col("score").max())
        .sort(["uid", "score", "mk"], descending=[False, True, False], nulls_last=True)
        .group_by("uid", maintain_order=True)
        .agg("mk", pl.col("score").drop_nulls())
    )
    queries = queries.join(rank, on="uid", validate="1:1", maintain_order="left")
    require(queries.height == 238, "missing incumbent")
    streams = {"v5": [], "c2": [], "mixture": [], "gc": []}
    gaps = []
    post, full = [], []
    for row in queries.iter_rows(named=True):
        scores, keys = row["score"], row["mk"]
        require(len(scores) >= 2 and np.isfinite(scores).all(), "missing v32 ranking")
        gaps.append(scores[0] - scores[1])
        post.append(keys[: len(scores)])
        full.append(keys)
        a, b = row["v5_keys"] or [], c2.get(row["qid"], [])
        streams["v5"].append([a])
        streams["c2"].append([b])
        streams["mixture"].append([a, b])
        streams["gc"].append([by_id.get(row["uid"], [])])
    return queries, streams, post, full, np.array(gaps), manifest, checkpoint


@cache
def _formula(text):
    return parse_formula(text)


def _draws(families: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(families, return_inverse=True)
    n = int(inverse.max() + 1)
    counts = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=8192)
    rows = counts[:, inverse].astype(np.float64)
    return rows / rows.sum(axis=1, keepdims=True)


def evaluate(
    target: list[str], base: list[list[str]], offers: list[list[str]], budget: int, fixed_size: bool
):
    """Filter overlap after truncation for native, before truncation for residual."""
    hit, used = [], []
    for y, old, add in zip(target, base, offers, strict=True):
        new = set(add[:budget]).difference(old)
        if fixed_size:
            require(len(new) <= len(old), "cannot retain fixed size")
            old = old[: len(old) - len(new)]
        hit.append(y in old or y in new)
        used.append(len(new))
    return np.array(hit), np.array(used)


def run():
    q, streams, post, full, gaps, inputs, checkpoint = _read()
    y = q["truth_key"].to_list()
    baseline = np.array([key in pool for key, pool in zip(y, post, strict=True)])
    assembly = np.array([key in pool for key, pool in zip(y, full, strict=True)])
    require(np.array_equal(baseline, q["v32_post"].to_numpy()), "post-prune reach mismatch")
    covered = q["bag_id"].is_not_null().to_numpy()
    compatible = np.array(
        [
            any(_formula(x) == _formula(t) for x in menu or [])
            for t, menu in q.select("formula", "formulas").iter_rows()
        ]
    )
    writer = q["w_excl"].to_numpy()
    far = q["t_top1"].to_numpy() < 0.5
    c3_masks = {
        "all": np.ones(len(y), bool),
        "v5_eligible": covered,
        "v5_missing": ~covered,
        "v13_writer_only": writer,
        "missed_writer": writer & ~baseline,
        "missed_other": ~writer & ~baseline,
        "missed_far": ~baseline & far,
        "missed_writer_far": writer & ~baseline & far,
        "v5_missed_writer": covered & writer & ~baseline,
        "v5_missed_other": covered & ~writer & ~baseline,
        "v5_missed": covered & ~baseline,
        "v5_missed_writer_far": covered & writer & ~baseline & far,
    }
    for key in ("np", "e180"):
        c3_masks[key] = np.array([x == key for x in q["pool"]])
    c3_masks["original_c3"] = (q["cls"] == "C3").to_numpy()
    c3_masks["synthetic_c3"] = ~c3_masks["original_c3"]
    views = {
        key: {
            "n": int(m.sum()),
            "supported": int((m & covered).sum()),
            "formula_match": int((m & compatible).sum()),
            "incumbent": int((m & baseline).sum()),
            "incumbent_all": int((m & assembly).sum()),
        }
        for key, m in c3_masks.items()
    }
    draws = _draws(q["family"].to_numpy())

    def paired(a, b):
        delta = a.astype(float) - b
        return {
            "delta": float(delta.mean()),
            "ci95": np.quantile(draws @ delta, [0.025, 0.975]).tolist(),
            "gains": int((a & ~b).sum()),
            "losses": int((b & ~a).sum()),
        }

    def measure(a, b, used):
        return {
            **paired(a, b),
            "hits": int(a.sum()),
            "slots": int(used.sum()),
            "by_group": {key: int((m & a & ~b).sum()) for key, m in c3_masks.items()},
        }

    results = {}
    for name, ss in streams.items():
        native = [plan([], s, False) for s in ss]
        residual = [plan(old, s, True) for old, s in zip(post, ss, strict=True)]
        all_offers = [plan(old, s, True) for old, s in zip(full, ss, strict=True)]
        results[name] = {}
        for k in BUDGETS:
            raw, cost = evaluate(y, post, native, k, False)
            a, used = evaluate(y, post, residual, k, False)
            other, more = evaluate(y, full, all_offers, k, False)
            fixed, fcost = evaluate(y, post, residual, k, True)
            results[name][k] = {
                "native": measure(raw, baseline, cost),
                "residual": measure(a, baseline, used),
                "residual_full": measure(other, assembly, more),
                "fixed": measure(fixed, baseline, fcost),
                "residual_minus_native": paired(a, raw),
            }
        if name == "v5":
            picked = np.flatnonzero(covered)
            half = picked[np.argsort(gaps[picked], kind="stable")[: len(picked) // 2]]
            routed = [s if i in half else [] for i, s in enumerate(residual)]
            low, cost = evaluate(y, post, routed, 24, False)
            all12, allcost = evaluate(y, post, residual, 12, False)
            routing = {
                "selected": len(half),
                "low_margin": measure(low, baseline, cost),
                "uniform": measure(all12, baseline, allcost),
                "low_minus_uniform": paired(low, all12),
            }
    return {
        "scope": "Archived masked C3 development. Key presence only, no promotion.",
        "allow_promotion": False,
        "inputs": inputs,
        "checkpoint": checkpoint,
        "script": file_digest(Path(__file__)),
        "n_families": q["family"].n_unique(),
        "counts": views,
        "budgets": results,
        "routing": routing,
        "usage": process(),
    }


if __name__ == "__main__":
    report = run()
    out = DATA / "tmp/discovery_20261211"
    out.mkdir(exist_ok=True)
    with (out / "writer_complement.json").open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
    print(report["counts"])
    for label, values in report["budgets"].items():
        print(label, values[24])
    print(report["routing"], report["usage"])
