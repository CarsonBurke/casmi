"""Read MRR@25, fixed fusion, and spectrum-permutation controls for AnalogCtx."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from casmi import receipt
from casmi.compile_cache import grant
from casmi.fusion import fused, z
from casmi.metric import grouped_rr
from casmi.queries import read_queries
from scripts.analog_ctx.coverage import NP500, SIMDATA, checked, panel_inputs
from scripts.analog_ctx.eval_pack import KEY, W1, W1_KEYS, guarded_anb, rekey_w1

W1_BASE = Path("tmp/ranker_20261121")
S1P = Path("tmp/inverse2_20261121/s1b/np500/s1-p/inverse.parquet")
FUSION_WEIGHT = 0.5


def normal(column: str) -> pl.Expr:
    return z(column, ("qid",))


def rr_table(queries: pl.DataFrame, rows: pl.DataFrame, cols: tuple[str, ...]) -> pl.DataFrame:
    qid = rows["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    truth = rows["is_true"].to_numpy()
    keys = rows["mkey"].to_list()
    rr = {name: np.nan_to_num(grouped_rr(starts, truth, rows[name].to_numpy(), keys=keys), nan=0.0)
          for name in cols}
    return (queries.join(pl.DataFrame({"qid": pl.Series(qid[starts], dtype=rows.schema["qid"]), **rr}),
                         on="qid", how="left", validate="1:1")
            .with_columns(pl.col(*cols).fill_null(0.0)))


def read_summary(per: pl.DataFrame, arms: tuple[str, ...], pairs: tuple[tuple[str, str], ...]) -> dict:
    if not len(per):
        return {"queries": 0}
    margin = np.column_stack([(per[a] - per[b]).to_numpy() for a, b in pairs])
    if "family" in per.columns:
        from scripts.ranker.lab import cluster_boot

        samples = cluster_boot(margin, np.zeros(len(per), np.int8), per["family"].to_numpy(), {0: 1.0})
    else:
        rng = np.random.default_rng(0)
        indices = rng.integers(len(per), size=(2000, len(per)), dtype=np.int32)
        samples = margin[indices].mean(axis=1)
    pair = {}
    for (a, b), mean, limits in zip(pairs, margin.mean(axis=0), np.quantile(samples, (.025, .975), axis=0).T, strict=True):
        pair[f"{a}-{b}"] = [float(mean), *map(float, limits)]
    return {"queries": len(per), "mrr_at_25": {n: float(per[n].mean()) for n in arms}, "paired_95": pair}


def per_query_rho(rows: pl.DataFrame, column: str) -> dict:
    values = []
    for group in rows.partition_by("qid", maintain_order=True):
        if len(group) < 10:
            continue
        right, other = group.select("analog_ctx", column).to_numpy().T
        if np.std(right) > 0 and np.std(other) > 0:
            values.append(float(np.corrcoef(rankdata(right), rankdata(other))[0, 1]))
    return {"queries": len(values),
            "median_spearman": float(np.median(values)) if values else None,
            "iqr": np.quantile(values, [.25, .75]).tolist() if values else None}


def np500(data: Path, scores: Path, coverage: Path) -> dict:
    rows = pl.read_parquet(scores / "np500.parquet")
    perm = pl.read_parquet(scores / "np500-perm.parquet").select(*KEY, perm="analog_ctx",
                                                               perm_shift="formula_shift_available")
    if not rows.select(KEY).equals(perm.select(KEY)):
        raise ValueError("spectrum permutation changed the np500 candidate roster")
    kin = pl.read_parquet(data / NP500 / "table/scores/kin2_channels.parquet").select(*KEY, kin2="score")
    xe = pl.read_parquet(data / S1P).select(*KEY, xe="xe_mean")
    rows = rows.join(kin, on=KEY, how="left", validate="1:1").join(xe, on=KEY, how="left", validate="1:1")
    if rows["kin2"].null_count() or rows["xe"].null_count():
        raise ValueError("np500 fusion input lacks a frozen baseline score")
    rows = rows.with_columns(
        base=normal("kin2") + 0.5 * normal("xe"),
        context_z=normal("analog_ctx").fill_null(0.0),
    ).with_columns(fuse=pl.col("base") + FUSION_WEIGHT * pl.col("context_z"))
    rows = rows.sort(KEY)
    queries = pl.read_parquet(data / NP500 / "queries.parquet", columns=["qid"])
    nearest = (pl.read_parquet(data / NP500 / "nn.parquet").filter(pl.col("pool") == "db")
               .select("qid", "nn_tanimoto"))
    covered = (pl.read_parquet(coverage / "np500-donors.parquet")
               .filter((pl.col("modified_cosine") >= 0.6) & (pl.col("matching_peaks") >= 6)).select("qid").unique())
    queries = queries.join(nearest, on="qid", how="left", validate="1:1")
    arms = ("analog_ctx", "anb_wmean", "kin2", "xe", "base", "fuse")
    rr = rr_table(queries, rows, arms)
    pairs = (("analog_ctx", "anb_wmean"), ("fuse", "base"))
    groups = {"all": rr, "cosine_06_six_ions": rr.join(covered, on="qid", how="semi"),
              "tan_ge_06": rr.filter(pl.col("nn_tanimoto") >= .6), "tan_ge_08": rr.filter(pl.col("nn_tanimoto") >= .8)}
    return {seg: read_summary(part, arms, pairs) for seg, part in groups.items()} | {
        "right_perm": per_query_rho(rows.with_columns(perm["perm"]), "perm"),
        "queries_with_formula_shift": {
            "right": rows.filter("formula_shift_available")["qid"].n_unique(),
            "permuted": perm.filter("perm_shift")["qid"].n_unique(),
        },
        **({"fixed_reference_shuffle": per_query_rho(rows, "local_shuffle")} if "local_shuffle" in rows.columns else {}),
    }


def h1(data: Path, scores: Path, coverage: Path) -> dict:
    rows = pl.read_parquet(scores / "h1.parquet").sort(KEY)
    drawings = pl.read_parquet(data / SIMDATA / "h1-compact/panel.parquet", columns=[*KEY, "smiles"])
    donors = pl.read_parquet(coverage / "h1-donors.parquet").rename({"ref_smiles": "smiles"})
    rows = rows.join(drawings, on=KEY, validate="1:1", maintain_order="left")
    rows = rows.with_columns(guarded_anb=pl.Series(guarded_anb(rows, donors, grant())))
    queries, _ = panel_inputs(data, "h1", {})
    queries = queries.select("qid", true_formula="formula")
    within = (rows.join(queries, on="qid", validate="m:1").filter(pl.col("formula") == pl.col("true_formula")).sort(KEY))
    arms = ("analog_ctx", "guarded_anb", "anb_wmean", "omni_total")
    pairs = (("analog_ctx", "guarded_anb"), ("analog_ctx", "anb_wmean"), ("analog_ctx", "omni_total"))
    covered = (pl.read_parquet(coverage / "h1-donors.parquet")
               .filter((pl.col("modified_cosine") >= 0.6) & (pl.col("matching_peaks") >= 6)).select("qid").unique())
    full = rr_table(queries, rows, arms)
    formula = rr_table(queries, within, arms)
    groups = {"all": full, "same_formula": formula, "same_formula_cosine_06_six_ions": formula.join(covered, on="qid", how="semi")}
    return {name: read_summary(part, arms, pairs) for name, part in groups.items()}


def w1(data: Path, scores: Path) -> dict:
    rows = pl.read_parquet(scores / "w1.parquet")
    if rows["mkey"].null_count():
        drawings = pl.scan_parquet(data / W1).select(*KEY, "smiles")
        missing = (rows.filter(pl.col("mkey").is_null()).select(*KEY, "mkey").lazy()
                   .join(drawings, on=KEY, validate="1:1").collect())
        missing = rekey_w1(missing, grant()).select(*KEY, resolved_key="mkey")
        rows = (rows.join(missing, on=KEY, how="left", validate="1:1")
                .with_columns(mkey=pl.coalesce("mkey", "resolved_key"),
                              analog_ctx=pl.when(pl.coalesce("mkey", "resolved_key").is_not_null())
                              .then("analog_ctx").otherwise(0.0)).drop("resolved_key"))
    baseline = data / W1_BASE / "arms/e-m1-noprov:mk-s1p"
    fit = json.loads((baseline / "fit.json").read_text())
    at = fit["ladder"].index(300)
    values = np.asarray(np.load(baseline / "oof.npy", mmap_mode="r")[at], np.float64)
    table = pl.read_parquet(data / W1_KEYS, columns=[*KEY, "is_true"])
    if len(table) != len(values):
        raise ValueError("W1 frozen ranker does not match its score roster")
    truth = read_queries(data / "splits/queries.parquet").select("qid", true_mkey="key")
    attach = table.with_columns(w1_base=pl.Series(values))
    rows = (rows.join(attach, on=KEY, validate="1:1").join(truth, on="qid", validate="m:1")
            .with_columns(is_true=pl.col("is_true") | (pl.col("mkey") == pl.col("true_mkey")).fill_null(False))
            .sort(KEY))
    # Train lists fix formula. Keep the incumbent's cross-formula slots unchanged.
    mixed = fused(rows.select("qid", "formula", "w1_base", "analog_ctx"), "analog_ctx", FUSION_WEIGHT, ["w1_base"])
    rows = rows.with_columns(mixed["w1_base"].alias("w1_fuse"))
    query_path = data / W1_BASE / "queries.parquet"
    queries = pl.read_parquet(query_path)
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    arms = ("w1_base", "w1_fuse")
    per = rr_table(queries.select("qid", "pool", "member", "family"), rows, arms)
    groups = {"all": per, "np_non_member": per.filter((pl.col("pool") == "np") & ~pl.col("member")),
              "pub_non_member": per.filter((pl.col("pool") == "pub") & ~pl.col("member"))}
    return {name: read_summary(part, arms, (("w1_fuse", "w1_base"),)) for name, part in groups.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--w1-scores", type=Path)
    p.add_argument("--coverage", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = args.data.resolve()
    scored = args.scores / "scores.json"
    integrity = json.loads(scored.read_text())
    donor_manifest = args.coverage / "coverage.json"
    trusted = json.loads(donor_manifest.read_text())
    for name in ("np500", "np500-perm", "h1"):
        checked(args.scores / f"{name}.parquet", integrity["panels"][name]["scores"])
    for name in ("np500", "h1"):
        file = f"{name}-donors.parquet"
        checked(args.coverage / file, trusted["outputs"][file])
    result = {"np500": np500(data, args.scores, args.coverage), "h1": h1(data, args.scores, args.coverage)}
    baselines = [NP500 / "table/scores/kin2_channels.parquet", S1P, NP500 / "nn.parquet"]
    inputs = {str(scored): receipt.file_digest(scored), str(donor_manifest): receipt.file_digest(donor_manifest)}
    if args.w1_scores:
        w1_meta = args.w1_scores / "scores.json"
        w1_integrity = json.loads(w1_meta.read_text())
        if w1_integrity["checkpoint"] != integrity["checkpoint"]:
            raise ValueError("W1 and held panels use different AnalogCtx checkpoints")
        checked(args.w1_scores / "w1.parquet", w1_integrity["panels"]["w1"]["scores"])
        baselines.extend(W1_BASE / "arms/e-m1-noprov:mk-s1p" / f for f in ("fit.json", "oof.npy"))
        inputs[str(w1_meta)] = receipt.file_digest(w1_meta)
        result["w1"] = w1(data, args.w1_scores)
    result["inputs"] = inputs | {str(path): receipt.file_digest(data / path) for path in baselines}
    receipt.write(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
