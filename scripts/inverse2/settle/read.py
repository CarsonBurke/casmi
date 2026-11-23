"""The settling experiment's read (data/tmp/inverse2_20261121/settle/PREREG.md), CPU, from the scored tables:

    PYTHONPATH=src python scripts/inverse2/settle/read.py      # writes settle/read.json, settle/per_query.parquet

Per verifier score s, per candidate: R its score through the query's own spectra, B_k through reference bag k
(k = 0..7), fbar = mean_k B_k (the f(c) estimate). The centred right score C = R - fbar; the permuted read of bag k
is P_k = B_k - mean_{j != k} B_j (leave-one-out, so the bag read is not centred on itself). Reads per query: rank
nats (`truth_ranks`), softmax nats (`soft_information`, folds `stratified_folds(seed 0)` as the onepager's), rank 1.
Spectrum information per query = info(C) - mean_k info(P_k). Fusion: fixed z-sums over the query's rows, as fuse.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.spectrum_info import compare, soft_information, stratified_folds, summarise, truth_ranks

R = Path("/home/marvin/Documents/repositories/casmi")
NP = R / "data/tmp/verifier_20261122/np500"
OUT = R / "data/tmp/inverse2_20261121/settle"
K = 8
BAGS = [f"bag{k}" for k in range(K)]
KEY = ["qid", "ik14"]

rows = (pl.read_parquet(NP / "rows.parquet", columns=["qid", "ik14", "pool", "is_true"])
        .with_columns(pl.col("qid").cast(pl.UInt32)).filter((pl.col("pool") == "db") | pl.col("is_true")).drop("pool"))
ql = pl.read_parquet(NP / "query_list.parquet").select(pl.col("qid").cast(pl.UInt32), "stratum")
folds = stratified_folds(ql)


def get(path: Path, col: str, name: str) -> pl.DataFrame:
    return (pl.read_parquet(path, columns=[*KEY, col])
            .with_columns(pl.col("qid").cast(pl.UInt32), pl.col(col).cast(pl.Float64)).rename({col: name}))


# verifier -> read -> (path, column)
SRC = {"kin2": {r: (OUT / f"table_{r}/scores/kin2.parquet", "score") for r in ["right", *BAGS]}}
for c in ("xe_mean", "joint_mean", "inv_mean"):
    for dom in ("own", "unknown"):
        SRC[f"f844_{c}" + ("" if dom == "own" else "~unknown")] = {
            r: (OUT / f"inverse/{r}.parquet", f"{c}_{dom}") for r in ["right", *BAGS]}

t = rows
for v, reads in SRC.items():
    for r, (p, c) in reads.items():
        t = t.join(get(p, c, f"{v}|{r}"), on=KEY, how="left", validate="1:1")
missing = {c: t[c].null_count() for c in t.columns
           if t[c].null_count() | (t[c].dtype == pl.Float64 and t[c].is_nan().any())}
assert not missing, f"unscored rows: {missing}"

cols = {}
for v in SRC:
    b = [pl.col(f"{v}|{k}") for k in BAGS]
    fbar = pl.sum_horizontal(b) / K
    cols[f"{v}|C"] = pl.col(f"{v}|right") - fbar
    cols[f"{v}|fbar"] = fbar
    for k in range(K):
        cols[f"{v}|P{k}"] = b[k] - (pl.sum_horizontal(b) - b[k]) / (K - 1)
t = t.with_columns(**cols)


def z(e):
    return ((e - e.mean().over("qid")) / e.std().over("qid")).fill_nan(0).fill_null(0)


fus = {"kin2": z(pl.col("kin2|right"))}
for c in ("xe_mean", "joint_mean", "inv_mean"):
    v = f"f844_{c}"
    fus[f"kin2+{v}:centred"] = z(pl.col("kin2|right")) + z(pl.col(f"{v}|C"))
    fus[f"kin2+{v}:raw"] = z(pl.col("kin2|right")) + z(pl.col(f"{v}|right"))
    fus[f"kin2+{v}:fbar"] = z(pl.col("kin2|right")) + z(pl.col(f"{v}|fbar"))
fus["kin2:centred"] = z(pl.col("kin2|C"))
t = t.with_columns(**{f"fuse|{k}": e for k, e in fus.items()})


def read(col: str) -> pl.DataFrame:
    """qid, info, rank1, soft for one score column."""
    return truth_ranks(t, col).select("qid", "N", "info", "rank1").join(
        soft_information(t, col, folds).select("qid", "soft"), on="qid", validate="1:1")


def ci(d: dict) -> dict:
    return d | {"ci95_mean": [d["mean"] - 1.96 * d["se"], d["mean"] + 1.96 * d["se"]]}


def share(x: np.ndarray) -> dict:
    p = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    return {"share": p, "se": se, "ci95": [p - 1.96 * se, p + 1.96 * se]}


per = {}
for v in SRC:
    right_c, right_raw = read(f"{v}|C"), read(f"{v}|right")
    perm_c = pl.concat([read(f"{v}|P{k}").with_columns(k=pl.lit(k)) for k in range(K)])
    perm_raw = pl.concat([read(f"{v}|{b}").with_columns(k=pl.lit(k)) for k, b in enumerate(BAGS)])
    pm = perm_c.group_by("qid").agg(perm=pl.col("info").mean(), perm_soft=pl.col("soft").mean(),
                                    perm_rank1=pl.col("rank1").mean())
    pr = perm_raw.group_by("qid").agg(perm_raw=pl.col("info").mean(), perm_raw_soft=pl.col("soft").mean())
    q = (right_c.rename({"info": "right", "soft": "right_soft", "rank1": "rank1"})
         .join(right_raw.select("qid", right_raw="info", right_raw_soft="soft", rank1_raw="rank1"), on="qid")
         .join(pm, on="qid").join(pr, on="qid")
         .with_columns(spectrum=pl.col("right") - pl.col("perm"),
                       spectrum_soft=pl.col("right_soft") - pl.col("perm_soft"),
                       spectrum_raw=pl.col("right_raw") - pl.col("perm_raw")))
    # one bag as a single partner, raw: the onepager's read with a serving-like partner (joined, not positional)
    b0 = perm_raw.filter(pl.col("k") == 0).select("qid", b0="info")
    q = q.join(b0, on="qid", validate="1:1").with_columns(
        spectrum_raw_bag0=pl.col("right_raw") - pl.col("b0")).drop("b0")
    per[v] = (q.sort("qid"), perm_c, perm_raw)
for k in fus:
    per[f"fuse|{k}"] = (read(f"fuse|{k}").sort("qid"), None, None)

out = {"per_verifier": {}, "pred": {}, "parity": {}, "fusion": {}}
for v in SRC:
    q, pc, pr = per[v]
    out["per_verifier"][v] = {
        **{c: summarise(q[c]) for c in ("right", "right_soft", "right_raw", "right_raw_soft", "perm", "perm_soft",
                                        "perm_raw", "perm_raw_soft", "spectrum", "spectrum_soft", "spectrum_raw",
                                        "spectrum_raw_bag0")},
        "rank1_centred": share(q["rank1"].to_numpy().astype(float)),
        "rank1_raw": share(q["rank1_raw"].to_numpy().astype(float)),
        "perm_pooled": summarise(pc["info"]), "perm_raw_pooled": summarise(pr["info"]),
        "perm_pooled_by_bag": {int(k): float(g["info"].median()) for (k,), g in pc.group_by("k")},
        "perm_rank1_pooled": float(pc["rank1"].mean())}


def paired(a: str, b: str, col: str, col_b: str | None = None) -> dict:
    qa, qb = per[a][0], per[b][0]
    if col_b:
        qb = qb.select("qid", pl.col(col_b).alias(col))
    return ci(compare(qa, qb, col))


def rank1_paired(a: str, b: str, ca: str = "rank1", cb: str = "rank1") -> dict:
    j = per[a][0].select("qid", x=pl.col(ca).cast(pl.Float64)).join(
        per[b][0].select("qid", y=pl.col(cb).cast(pl.Float64)), on="qid")
    d = (j["x"] - j["y"]).to_numpy()
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    return {"diff": float(d.mean()), "se": se, "ci95": [float(d.mean()) - 1.96 * se, float(d.mean()) + 1.96 * se]}


X, J, KIN = "f844_xe_mean", "f844_joint_mean", "kin2"
pv = out["per_verifier"]
# Prediction 1: centred xe against omni (kin2's right read, raw: the serving read the draft quotes)
p1a = paired(X, KIN, "right_soft", "right_raw_soft")
p1b = pv[X]["rank1_centred"]
p1c = pv[X]["perm_pooled"]
p1d = pv[X]["spectrum"]
out["pred"]["1a_soft_right_xeC_minus_kin2"] = p1a | {"hit": abs(p1a["mean"]) <= 0.15}
out["pred"]["1a_secondary_vs_kin2_centred"] = paired(X, KIN, "right_soft")
out["pred"]["1b_rank1_xeC"] = p1b | {"hit": p1b["share"] >= 0.40}
# 1c re-registered (PREREG amendment, before any score): against omni's same definition, kin2's centred P_k
out["pred"]["1c_perm_pooled_median_xeC"] = p1c | {"hit": abs(p1c["median"] - pv[KIN]["perm_pooled"]["median"]) <= 0.1,
                                                  "draft_band_0.5_0.7": 0.5 <= p1c["median"] <= 0.7,
                                                  "omni_same_def": pv[KIN]["perm_pooled"],
                                                  "omni_raw_bags": pv[KIN]["perm_raw_pooled"],
                                                  "per_query_mean_median": pv[X]["perm"]["median"]}
out["pred"]["1d_spectrum_median_xeC"] = p1d | {"hit": 2.6 <= p1d["median"] <= 3.0, "omni_same_def": pv[KIN]["spectrum"],
                                               "omni_raw_bags": pv[KIN]["spectrum_raw"],
                                               "vs_kin2_centred": paired(X, KIN, "spectrum"),
                                               "vs_kin2_raw": paired(X, KIN, "spectrum", "spectrum_raw")}
out["pred"]["1_all"] = all(out["pred"][k]["hit"] for k in ("1a_soft_right_xeC_minus_kin2", "1b_rank1_xeC",
                                                           "1c_perm_pooled_median_xeC", "1d_spectrum_median_xeC"))
# Prediction 2: centred joint 0.3-0.5 below centred xe on the nats reads
p2 = {c: paired(J, X, c) for c in ("right", "right_soft", "spectrum")}
out["pred"]["2_joint_minus_xe_centred"] = {c: d | {"hit": -0.5 <= d["mean"] <= -0.3} for c, d in p2.items()}
out["pred"]["2_joint_minus_xe_centred"]["perm_reported"] = paired(J, X, "perm")
out["pred"]["2_joint_minus_xe_centred"]["rank1_reported"] = rank1_paired(J, X)
out["pred"]["2_all"] = all(d["hit"] for c, d in out["pred"]["2_joint_minus_xe_centred"].items() if c in p2)
# Prediction 3: kin2 + centred xe over kin2 (fixed z-sum)
f3s = paired(f"fuse|kin2+{X}:centred", "fuse|kin2", "soft")
f3r = rank1_paired(f"fuse|kin2+{X}:centred", "fuse|kin2")
out["pred"]["3_fusion"] = {"soft": f3s | {"hit": 0.3 <= f3s["mean"] <= 0.5},
                           "rank1": f3r | {"hit": 0.03 <= f3r["diff"] <= 0.05},
                           "info": paired(f"fuse|kin2+{X}:centred", "fuse|kin2", "info")}
out["pred"]["3_all"] = out["pred"]["3_fusion"]["soft"]["hit"] and out["pred"]["3_fusion"]["rank1"]["hit"]
# Prediction 4: the domain-unknown rescore leaves the raw permuted read within +-0.1 (joint primary)
p4 = {c: paired(f"f844_{c}~unknown", f"f844_{c}", "perm_raw") for c in ("joint_mean", "xe_mean", "inv_mean")}
out["pred"]["4_unknown_minus_own_perm_raw"] = {c: d | {"hit": abs(d["mean"]) <= 0.1} for c, d in p4.items()}
out["pred"]["4_reported"] = {c: {r: paired(f"f844_{c}~unknown", f"f844_{c}", r) for r in ("right_raw", "right", "spectrum")}
                             for c in ("joint_mean", "xe_mean")}
out["pred"]["4_all"] = out["pred"]["4_unknown_minus_own_perm_raw"]["joint_mean"]["hit"]
# Falsifiers
out["falsifiers"] = {"F1_xeC_soft_right_more_than_0.3_below_omni": p1a["mean"] < -0.3,
                     "F2_fusion_soft_gain_below_0.15": f3s["mean"] < 0.15}
for k in fus:
    if k == "kin2":
        continue
    out["fusion"][k] = {"soft": paired(f"fuse|{k}", "fuse|kin2", "soft"), "info": paired(f"fuse|{k}", "fuse|kin2", "info"),
                        "rank1": rank1_paired(f"fuse|{k}", "fuse|kin2")}
out["fusion"]["kin2_base"] = {"soft": summarise(per["fuse|kin2"][0]["soft"]),
                              "rank1": float(per["fuse|kin2"][0]["rank1"].mean())}
# Parity: this experiment's right reads against the onepager's (full-table kin2; f844 bf16 in other batches)
for v, (p, c) in {"kin2": (NP / "table/scores/kin2.parquet", "score"),
                  X: (NP / "inverse.parquet", "xe_mean"), J: (NP / "inverse.parquet", "joint_mean")}.items():
    old = rows.join(get(p, c, "old"), on=KEY, how="left")
    j = t.select(*KEY, "is_true", new=pl.col(f"{v}|right")).join(old.select(*KEY, "old"), on=KEY)
    a, b = truth_ranks(j, "new"), truth_ranks(j, "old")
    out["parity"][v] = {"max_abs": float((j["new"] - j["old"]).abs().max()),
                        "mean_info_new": float(a["info"].mean()), "mean_info_old": float(b["info"].mean()),
                        "queries_differing_r": int((a["r"] != b["r"]).sum())}
# Centring vs the single-partner contrast read (the onepager's): what 8 bags bought
pq = pl.read_parquet(R / "data/tmp/inverse2_20261121/onepager/per_query.parquet")
for v, rd in ((X, "f844_xe_mean"), (J, "f844_joint_mean"), (KIN, "kin2_score")):
    old = pq.filter(pl.col("read") == rd).select("qid", contrast="contrast")
    out.setdefault("vs_single_partner_contrast", {})[v] = ci(compare(per[v][0], old.rename({"contrast": "right"}),
                                                                     "right"))
(OUT / "read.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
pl.concat([per[v][0].with_columns(verifier=pl.lit(v)) for v in SRC], how="diagonal").write_parquet(OUT / "per_query.parquet")


def fmt(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = fmt(v) if any(isinstance(x, dict) for x in v.values()) else {
                x: round(y, 3) if isinstance(y, float) else y for x, y in v.items()
                if x in ("mean", "se", "median", "lo", "hi", "share", "diff", "hit")}
        elif not isinstance(v, list):
            out[k] = round(v, 3) if isinstance(v, float) else v
    return out


for k, v in out["pred"].items():
    print(k, fmt(v) if isinstance(v, dict) else v)
print("falsifiers", out["falsifiers"])
print("parity", out["parity"])
