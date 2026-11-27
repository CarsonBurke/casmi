"""Serve the signed widened C3 policy after the already valid pure +2q parent."""

from __future__ import annotations

import numpy as np
import polars as pl

from casmi.aligned.c3_issuance import issue
from casmi.aligned.c3_placement import Placement, feature_arrays

WIDTH = 16
ORIGINAL_PCT = 20
IDENTITY = ["qid", "key"]


def partition(route: pl.DataFrame, total: int, budget: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    if budget not in (35, 50) or not route["route_rank"].is_between(1, total * budget // 100).fill_null(False).all():
        raise ValueError("widened C3 route falls outside its signed budget")
    if route["qid"].is_duplicated().any() or route["route_rank"].is_duplicated().any():
        raise ValueError("widened C3 route repeats a query or rank")
    prefix = pl.col("route_rank") <= total * ORIGINAL_PCT // 100
    return route.filter(prefix), route.filter(~prefix)


def seed_candidates(parent: pl.DataFrame, slate: pl.DataFrame, suffix: pl.DataFrame) -> pl.DataFrame:
    """Choose only from physically counted router nominees on the live +2q rail."""
    keys = ["qid", "ik14"]
    shortlist = slate.select(keys).cast(parent.select(keys).schema)
    if shortlist.is_duplicated().any():
        raise ValueError("router nominee tape repeats a physical drawing")
    return (parent.select(*keys, "smiles", "formula", "score")
            .join(suffix.select("qid"), on="qid", how="semi")
            .join(shortlist, on=keys, how="semi")
            .filter(pl.col("score").is_finite() & pl.col("formula").is_not_null() & pl.col("smiles").is_not_null())
            .sort("qid", "score", "formula", "ik14", descending=[False, True, False, False]))


def prefix_nominees(features: pl.DataFrame, requests: pl.DataFrame, placement: Placement) -> pl.DataFrame:
    if features.is_empty():
        return pl.DataFrame(schema={"qid": requests.schema["qid"], "key": pl.String, "smiles": pl.String,
                                    "formula": pl.String, "rank": pl.UInt32})
    rows = features.sort(IDENTITY)
    query = requests.sort("qid")
    qid = rows["qid"].to_numpy()
    roster = query["qid"].to_numpy()
    if rows.select(IDENTITY).is_duplicated().any() or not np.isin(qid, roster).all():
        raise ValueError("legacy C3 candidates do not bind the original route")
    cx, qx = feature_arrays(rows, query)
    probability, _ = placement.predict(cx, np.searchsorted(roster, qid), qx)
    return (rows.select(*IDENTITY, "smiles", "formula").with_columns(hit=pl.Series(probability))
            .sort("qid", "hit", "key", descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(WIDTH)
            .with_columns(rank=pl.col("key").cum_count().over("qid")).drop("hit"))


class RerankedPrefix:
    """Reuse legacy skip, count and slots while changing the ranked nominee order."""

    def __init__(self, placement: Placement, verified: pl.DataFrame, readers: tuple[str, ...]):
        self.placement = placement
        self.ordered = (verified.with_columns(
            fusion=1 / (10 + pl.col("rank")) + sum(
                1 / (10 + pl.col(reader).rank(method="average", descending=True).over("qid"))
                for reader in readers))
            .sort("qid", "fusion", "rank", descending=[False, True, False])
            .group_by("qid", maintain_order=True).agg(pl.col("key").alias("verified_keys")))

    def plan(self, candidates: pl.DataFrame, requests: pl.DataFrame) -> pl.DataFrame:
        selected = self.placement.plan(candidates, requests)
        ordered = selected.join(self.ordered, on="qid", how="left", validate="1:1", maintain_order="left")
        keys = []
        for before, after in ordered.select("keys", "verified_keys").iter_rows():
            if before and (after is None or len(after) < len(before)):
                raise ValueError("prefix verification lost an issued candidate")
            keys.append(after[:len(before)] if before else [])
        return selected.with_columns(pl.Series("keys", keys, dtype=pl.List(pl.String)))


def wide_manifest(manifest: dict) -> dict:
    cfg = manifest["widened"]
    if (cfg.get("format") != "casmi-c3-widened-v1" or cfg["width"] != WIDTH
            or cfg["budget_pct"] not in (35, 50) or cfg["reader"]["name"] != "omni"):
        raise ValueError("unsupported widened C3 release")
    paths = [cfg["reader"]["checkpoint"], cfg["placement"]["manifest"], *cfg["teacher"].values()]
    if any(rel not in manifest["files"] for rel in paths):
        raise ValueError("widened C3 names an unbound release file")
    if manifest["files"][cfg["reader"]["checkpoint"]]["sha256"] != cfg["reader"]["sha256"]:
        raise ValueError("widened C3 uses an unbound verification checkpoint")
    return cfg


def run_wide(bundle, cfg, test, parent_path, parent, baseline, route, admitted, route_proof, prefix_features,
             out, workers, subprocess_read, read, checked):
    from casmi.aligned.c3_wide_placement import WidePlacement

    if __package__:
        from .c3_wide_infer import reduce_draws
    else:
        from c3_wide_infer import reduce_draws

    prefix_path = out / "prefix-route.parquet"
    suffix_path = out / "suffix-route.parquet"
    before = pl.read_parquet(prefix_path)
    suffix = pl.read_parquet(suffix_path)
    prefix = admitted.join(before.select("qid"), on="qid", how="semi")
    after = admitted.join(suffix.select("qid"), on="qid", how="semi")
    scout = route.with_name(f"{route.stem}-nominees.parquet")
    checked(scout, route_proof["config"]["route_nominees"])
    seeds = seed_candidates(parent, pl.read_parquet(scout), suffix)
    seeds_path = out / "wide-seeds.parquet"
    seeds.write_parquet(seeds_path)
    formula_path = out / "wide-formula.parquet"
    (seeds.unique("qid", keep="first", maintain_order=True).select("qid", "formula")
     .with_columns(rank=pl.lit(1, pl.UInt32), posterior=pl.lit(1.0)).write_parquet(formula_path))
    wide_out = out / "wide-writer"
    suffix_features = None
    binds = {"route_nominees": scout, "wide_seeds": seeds_path, "wide_formulas": formula_path}
    if seeds.height:
        teacher = cfg["teacher"]
        subprocess_read(bundle, (str(bundle / "kaggle/writer/c3_wide_infer.py"),),
                        "--test", test, "--route", suffix_path, "--formulas", formula_path,
                        "--seed-candidates", seeds_path, "--ranked", parent_path,
                        "--run", bundle / "writer/run", "--bank", bundle / "writer/bank",
                        "--teacher", bundle / teacher["checkpoint"], "--out", wide_out,
                        "--workers", workers, "--force-fp16", timeout=1800)
        wide_proof = wide_out / "writer-inference.json"
        binds["wide_writer"] = wide_proof
        outputs = read(wide_proof)["outputs"]
        requests = wide_out / "requests.parquet"
        checked(requests, outputs[requests.name])
        plan = pl.read_parquet(requests)
        tape = wide_out / "draws.npz"
        if not plan.is_empty():
            checked(tape, outputs[tape.name])
        suffix_features = reduce_draws(tape, plan, parent, bundle / "writer/bank", workers)
        features = wide_out / "features.parquet"
        suffix_features.write_parquet(features)
        binds["wide_features"] = features
    legacy = Placement.load(bundle / "placement.json")
    nominees = prefix_nominees(prefix_features, prefix, legacy)
    if suffix_features is not None and not suffix_features.is_empty():
        suffix_rows = suffix_features.select("qid", "key", "smiles", "formula", pl.col("writer_rank").alias("rank"))
        nominees = pl.concat([nominees, suffix_rows.cast(nominees.schema)])
    if nominees.is_empty():
        return baseline, {"requests": admitted.height, "issued": 0, "stage": "no candidates"}, binds
    nominee_path = out / "k16.parquet"
    nominees.write_parquet(nominee_path)
    verify_out = out / "verifier"
    reader = cfg["reader"]
    # Size the deadline from distinct whole bags, with a cold graph allowance.
    verify_timeout = max(1200, 360 + 12 * nominees["qid"].n_unique())
    subprocess_read(bundle, ("-m", "casmi.omni.c3_live"), "--nominees", nominee_path, "--queries", test / "queries.parquet",
                    "--spectra", test / "spectra_store", "--route", route, "--checkpoint", bundle / reader["checkpoint"],
                    "--sha256", reader["sha256"], "--out", verify_out, "--workers", workers, timeout=verify_timeout)
    proof = verify_out / "scores.json"
    result = verify_out / "scores.parquet"
    reader_meta = read(proof)
    checked(result, reader_meta["outputs"][result.name])
    checked(nominee_path, reader_meta["inputs"]["nominees"])
    scores = pl.read_parquet(result)
    keys = [*IDENTITY, "rank"]
    if (not scores.select(keys).cast(nominees.select(keys).schema).equals(nominees.select(keys))
            or not scores["omni_score"].is_finite().fill_null(False).all()):
        raise ValueError("verifier changed the ordered exact K16 slate")
    scored = scores.select(*IDENTITY, "rank", pl.col("omni_score").alias("omni")).cast({"qid": nominees.schema["qid"]})
    binds["verified_nominees"] = nominee_path
    binds["verifier"] = proof
    plans = []
    ordered = baseline
    if not prefix_features.is_empty():
        reorder = RerankedPrefix(legacy, scored.join(prefix.select("qid"), on="qid", how="semi"), ("omni",))
        ordered, actions = issue(ordered, parent, prefix_features, prefix, reorder, workers)
        plans.append(actions)
    if suffix_features is not None and not suffix_features.is_empty():
        wider = WidePlacement.load(bundle / cfg["placement"]["manifest"])
        candidates = suffix_features.join(scored.select(*IDENTITY, "omni"), on=IDENTITY, validate="1:1")
        if len(candidates) != len(suffix_features):
            raise ValueError("widened candidates lost a verified identity")
        ordered, actions = issue(ordered, parent, candidates, after, wider, workers)
        plans.append(actions)
    actions = pl.concat(plans).sort("qid")
    actions.write_parquet(out / "actions.parquet")
    return ordered, {
        "requests": len(admitted), "prefix": len(prefix), "suffix": len(after), "verified": len(scored),
        "issued": int(actions["keys"].list.len().sum()), "stage": "widened issued",
    }, binds
