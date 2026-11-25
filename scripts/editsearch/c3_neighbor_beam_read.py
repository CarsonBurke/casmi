"""Compare sealed C3 neighbor beam arms with late metric-key labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.bench.__main__ import paired_intervals
from casmi.metric import MAX_RANK
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_feedback_eval import (
    CANDIDATE,
    DRAW,
    HEADS,
    _drawn,
    _label_free,
    frozen_scores,
    rank_arm,
)
from scripts.editsearch.c3_neighbor import C3, CAP, SIZES
from scripts.editsearch.c3_neighbor_w1 import w1_truths

FORMAT = "c3-neighbor-beam-v1"
BAG = ["panel", "qid"]
KEY = [*BAG, "ik14"]
ARM_COLUMNS = [*KEY, "arm", "rank"]
ARMS = ("first", "proxy", "guided")
BOOTSTRAP = 4000


def _signed(root: Path, meta: dict, name: str) -> Path:
    return require_digest(root / name, meta["outputs"][name])


def _draws(root: Path, slate: Path, queries: pl.DataFrame) -> tuple:
    path = root / "draws.json"
    meta = read_json(path)
    if meta["config"]["format"] != FORMAT:
        raise ValueError("unexpected neighbor beam ledger format")
    require_digest(slate, meta["inputs"]["slates"])
    candidates = _label_free(_signed(root, meta, "candidates.parquet"), CANDIDATE)
    arms = _label_free(_signed(root, meta, "arms.parquet"), ARM_COLUMNS)
    _signed(root, meta, "frontier.parquet")
    if (not candidates.select(_drawn()).to_series().all() or candidates.select(KEY).is_duplicated().any()
            or candidates.select(DRAW).is_duplicated().any()
            or candidates.join(queries.select(BAG), on=BAG, how="anti").height):
        raise ValueError("candidate union needs unique exact drawings on the signed query rows")
    lane = [*BAG, "arm"]
    if (not arms.schema["rank"].is_integer() or any(arms.null_count().row(0))
            or not arms["arm"].is_in(ARMS).all()
            or arms.select(*lane, "rank").is_duplicated().any()
            or arms.select(*lane, "ik14").is_duplicated().any()
            or arms.join(candidates.select(KEY), on=KEY, how="anti").height):
        raise ValueError("arm rows need unique issuance ranks and must name ledger drawings")
    bounds = arms.group_by(lane).agg(n=pl.len(), lo=pl.col("rank").min(), hi=pl.col("rank").max())
    if bounds.filter((pl.col("lo") != 1) | (pl.col("hi") != pl.col("n"))).height:
        raise ValueError("arm ranks must be contiguous and one based")
    members = (arms.join(candidates, on=KEY, validate="m:1", maintain_order="left")
               .select(*ARM_COLUMNS, "mkey", "smiles", "formula"))
    if members.select(*lane, "mkey").is_duplicated().any():
        raise ValueError("an issuance arm repeats a competition identity")
    return path, meta, candidates, members


def _head_values(heads: pl.DataFrame, config: dict) -> pl.DataFrame:
    if config.get("explained") == "constant zero for schema compatibility":
        if heads.filter(pl.col("explained").is_not_null() & (pl.col("explained") != 0)).height:
            raise ValueError("the neighbor verifier declares a constant placeholder head")
        # An unsupported spectral row cannot be rescued by a schema placeholder.
        return heads.with_columns(explained=pl.when(pl.col("spectral").is_finite()).then(pl.col("explained")))
    return heads


def _stage(data: Path, slate: Path, ledger: Path, scores: Path | None, first: Path | None) -> tuple:
    stamp = slate / "slates.json"
    slate_meta = read_json(stamp)
    if slate_meta["config"]["format"] != "c3-neighbor-slates-v1" or slate_meta["config"]["cap"] != CAP:
        raise ValueError("unexpected neighbor slate format")
    original = require_digest(data / C3 / "manifest.json", slate_meta["inputs"]["c3"])
    query_path = _signed(slate, slate_meta, "queries.parquet")
    _signed(slate, slate_meta, "seeds.parquet")
    queries = _label_free(query_path, [*BAG, "pool", "subset", "formula"]).sort(BAG)
    if (any(queries.select(*BAG, "pool", "formula").null_count().row(0))
            or queries.select(BAG).is_duplicated().any()
            or dict(queries.group_by("pool").len().iter_rows()) != SIZES):
        raise ValueError("neighbor beams must preserve all signed evaluation bags")
    queries = queries.with_columns(stratum=pl.coalesce("subset", "pool"))
    path, draws, candidates, members = _draws(ledger, stamp, queries)
    files = {"slates": stamp, "draws": path, "c3": original}
    phase = draws["config"]["phase"]
    if phase == "first" and first is None:
        arms = ARMS[:1]
    elif phase == "second" and first is not None:
        arms = ARMS if "first_scores" in draws["inputs"] else ARMS[:2]
        prior_path, initial, _, prior = _draws(first, stamp, queries)
        require_digest(prior_path, draws["inputs"]["first"])
        compare = [*ARM_COLUMNS, "mkey", "smiles", "formula"]
        if initial["config"]["phase"] != "first" or not prior.select(compare).sort(ARM_COLUMNS).equals(
                members.filter(arm="first").select(compare).sort(ARM_COLUMNS)):
            raise ValueError("the continuation changed its frozen shared first arm")
        files["first"] = prior_path
    else:
        raise ValueError("a second-round ledger needs its signed first-round ledger")
    if not members["arm"].is_in(arms).all():
        raise ValueError("the beam ledger contains an undeclared arm")
    identity = [*BAG, "rank", "mkey", "smiles", "formula"]
    shared = members.filter(arm="first").select(identity)
    for arm in arms[1:]:
        if shared.join(members.filter(arm=arm), on=identity, how="anti").height:
            raise ValueError(f"the {arm} continuation changed a shared first-arm slot")

    if scores is not None:
        score_path = scores / "scores.json"
        scored = read_json(score_path)
        require_digest(path, scored["inputs"]["draws"])
        if scored["config"]["scope"] != "neighbor" or scored["config"]["independent"] is not True:
            raise ValueError("neighbor beam needs the sealed independent neighbor verifier")
        candidates_digest = draws["outputs"]["candidates.parquet"]
        if scored["outputs"]["candidates.parquet"] != candidates_digest:
            raise ValueError("neighbor verifier used another physical candidate union")
        require_digest(scores / "candidates.parquet", candidates_digest)
        heads = _label_free(_signed(scores, scored, "scores.parquet"), [*DRAW, *HEADS])
        normal = frozen_scores(candidates, candidates, _head_values(heads, scored["config"]))
        members = members.join(normal.select(*KEY, *HEADS, "score"), on=KEY, validate="m:1")
        files["scores"] = score_path
    return queries, members, arms, slate_meta["config"]["w1"], files


def _oracle(distance: Path, slate: Path, queries: pl.DataFrame) -> tuple[pl.DataFrame, Path]:
    path = distance / "read.json"
    meta = read_json(path)
    require_digest(slate / "slates.json", meta["inputs"]["slates"])
    pairs = (pl.read_parquet(_signed(distance, meta, "pairs.parquet"), columns=[*BAG, "rank", "edit_distance"])
             .cast({"qid": pl.Int64}))
    bridge = (pl.read_parquet(_signed(distance, meta, "assemblies.parquet"), columns=[*BAG, "source", "witnessed"])
              .cast({"qid": pl.Int64}))
    if any(rows.join(queries.select(BAG), on=BAG, how="anti").height for rows in (pairs, bridge)):
        raise ValueError("the exact distance audit includes another evaluation cohort")
    exact = pairs.filter((pl.col("rank") <= CAP) & pl.col("edit_distance").is_between(1, 2)).select(BAG).unique()
    assembled = bridge.filter((pl.col("source") == "union") & pl.col("witnessed")).select(BAG).unique()
    return (queries.select(BAG)
            .join(exact.with_columns(oracle_edit=pl.lit(True)), on=BAG, how="left", validate="1:1")
            .join(assembled.with_columns(oracle_bridge=pl.lit(True)), on=BAG, how="left", validate="1:1")
            .with_columns(pl.col("oracle_edit", "oracle_bridge").fill_null(False))
            .with_columns(oracle_union=pl.col("oracle_edit") | pl.col("oracle_bridge"))), path


def _late_truth(data: Path, queries: pl.DataFrame, binding: dict) -> tuple[pl.DataFrame, Path]:
    path = _truth_path(data / C3)
    columns = [*BAG, "pool", "mkey", "formula"]
    clean = (pl.scan_parquet(path).filter((pl.col("panel") == "clean_z") & pl.col("pool").is_in(["z_np", "z_other"]))
             .select(columns).cast({"qid": pl.Int64}).collect())
    w1 = w1_truths(data, queries.filter(panel="w1"), binding=binding).select(columns)
    truths = pl.concat([clean, w1]).sort(BAG)
    if (not truths.select(*BAG, "pool").equals(queries.select(*BAG, "pool"))
            or not truths["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
        raise ValueError("late metric-key labels do not match the sealed query denominator")
    return queries.join(truths.select(*BAG, truth_key="mkey", truth_formula="formula"), on=BAG, validate="1:1"), path


def _rank(queries: pl.DataFrame, members: pl.DataFrame, arms: tuple[str, ...], oracle: pl.DataFrame,
          scored: bool) -> pl.DataFrame:
    groups = queries.select(*BAG, "pool", "stratum", observed_truth_formula=pl.col("truth_formula") == pl.col("formula"))
    groups = groups.join(pl.DataFrame({"arm": arms}), how="cross")
    raw = (members.join(queries.select(*BAG, "truth_key"), on=BAG, validate="m:1")
           .group_by(*BAG, "arm").agg(n_raw=pl.len(),
                                     raw_rank=pl.col("rank").filter(pl.col("mkey") == pl.col("truth_key")).min()))
    out = (groups.join(raw, on=[*BAG, "arm"], how="left", validate="1:1")
           .join(oracle, on=BAG, validate="m:1").with_columns(
               pl.col("n_raw").fill_null(0), raw_reach_all=pl.col("raw_rank").is_not_null(),
               raw_reach25=(pl.col("raw_rank") <= MAX_RANK).fill_null(False)))
    if scored:
        lanes = members.with_columns(lane=pl.col("arm"))
        ranked = pl.concat([rank_arm(queries, lanes, arm) for arm in arms], how="diagonal_relaxed")
        if not out.select(*BAG, "arm", "raw_reach_all").sort(*BAG, "arm").equals(
                ranked.select(*BAG, "arm", raw_reach_all="raw_support").sort(*BAG, "arm")):
            raise ValueError("scoring changed the exact membership of an arm")
        out = out.join(ranked.drop("raw_support"), on=[*BAG, "arm"], validate="1:1")
    return out.sort("arm", *BAG)


def _summary(per_query: pl.DataFrame, arms: tuple[str, ...], scored: bool) -> dict:
    raw = ("raw_reach25", "raw_reach_all")
    scores = ("mrr25", "reach25", "issued25") if scored else ()
    by_arm = (per_query.group_by("pool", "arm").agg(
        queries=pl.len(), raw_truths25=pl.col(raw[0]).sum(), raw_truths_all=pl.col(raw[1]).sum(),
        **{name: pl.col(name).mean() for name in (*raw, *scores)},
        oracle_edit=pl.col("oracle_edit").sum(), oracle_bridge=pl.col("oracle_bridge").sum(),
        oracle_union=pl.col("oracle_union").sum(),
        oracle_union_observed_formula=(pl.col("oracle_union") & pl.col("observed_truth_formula")).sum(),
        observed_truth_formula=pl.col("observed_truth_formula").sum(),
        oracle_reached25=(pl.col("oracle_union") & pl.col(raw[0])).sum(),
        oracle_reached_all=(pl.col("oracle_union") & pl.col(raw[1])).sum(),
        beyond_oracle=(~pl.col("oracle_union") & pl.col(raw[1])).sum(),
        mean_issued=pl.col("n_raw").mean(),
        **({"scored_truths": pl.col("scored_truth").sum()} if scored else {}),
    ).sort("pool", "arm").to_dicts())
    paired = []
    if arms == ARMS:
        measures = (*raw, *scores)
        proxy = per_query.filter(arm="proxy").select(*BAG, *(pl.col(name).alias(f"proxy_{name}") for name in measures))
        comparison = per_query.filter(arm="guided").join(proxy, on=BAG, validate="1:1").sort(BAG)
        for (pool,), group in comparison.group_by("pool", maintain_order=True):
            delta = group.select((pl.col(name).cast(pl.Float64) - pl.col(f"proxy_{name}").cast(pl.Float64)).alias(name)
                                 for name in measures).to_numpy()
            row = {"pool": pool, "queries": len(group),
                   "delta": dict(zip(measures, delta.mean(0).tolist(), strict=True)),
                   "ci95": dict(zip(measures, paired_intervals(delta, group["stratum"].to_numpy(),
                                                               BOOTSTRAP).tolist(), strict=True)),
                   "raw_all_gains": int((delta[:, 1] > 0).sum()), "raw_all_losses": int((delta[:, 1] < 0).sum())}
            if scored:
                row |= {"ranked_issued25_gains": int((delta[:, -1] > 0).sum()),
                        "ranked_issued25_losses": int((delta[:, -1] < 0).sum()),
                        "ranked_reach25_net_expected": float(delta[:, -2].sum())}
            paired.append(row)
    return {"arms": by_arm, "guided_minus_proxy": paired}


def audit(data: Path, slate: Path, ledger: Path, out: Path, scores: Path | None = None,
          first: Path | None = None, *, distance: Path | None = None) -> dict:
    with usage.Scope() as scope:
        queries, members, arms, w1_binding, files = _stage(data, slate, ledger, scores, first)
        oracle, files["distance"] = _oracle(distance or slate.parent / "read", slate, queries)
        # Every nomination and score file is sealed before opening evaluation truth keys.
        queries, files["clean_truths"] = _late_truth(data, queries, w1_binding)
        per_query = _rank(queries, members, arms, oracle, scores is not None)
        summary = _summary(per_query, arms, scores is not None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as staged:
        path = staged / "per_query.parquet"
        per_query.write_parquet(path)
        result = receipt.receipt(files, {"format": FORMAT, "cutoff": MAX_RANK, "bootstrap_draws": BOOTSTRAP,
                                        "score_rule": "expected cutoff ties on 75/25 common-union head percentiles",
                                        "scope": scope.report(), **summary})
        result["outputs"] = {path.name: receipt.file_digest(path)}
        receipt.write(staged / "read.json", result)
    print(pl.DataFrame(summary["arms"]), flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--slate", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, required=True)
    ap.add_argument("--scores", type=Path)
    ap.add_argument("--first", type=Path)
    ap.add_argument("--distance", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    audit(args.data.resolve(), args.slate, args.ledger, args.out, args.scores, args.first, distance=args.distance)


if __name__ == "__main__":
    main()
