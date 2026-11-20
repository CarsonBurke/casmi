"""Replay the matched c2 continuations and summarize fixed-pair mechanism contrasts."""

import argparse
import json
import subprocess
import sys

import numpy as np
import polars as pl

from casmi import usage
from casmi.receipt import file_digest

from scripts.c2rank.discriminative import ROOT
from scripts.c2rank.discriminative_read import LISTS, MANIFEST, PLACEBO, PLACEMENT, QKEY

ARMS = ("origin", "mle", "listwise")
OUT = ROOT / "result"


def clustered(frame, field, weight):
    obs = frame.select(field, weight, "formula").drop_nulls().filter(pl.col(weight) > 0)
    if not len(obs):
        return None, None, None
    by = (obs.with_columns(wv=pl.col(field) * pl.col(weight)).group_by("formula")
          .agg(pl.col("wv").sum(), pl.col(weight).sum()).sort("formula"))
    weighted = by["wv"].to_numpy()
    weights = by[weight].to_numpy()
    rng = np.random.default_rng(523)
    draws = []
    for _ in range(8):
        indices = rng.integers(len(by), size=(256, len(by)))
        draws.append(weighted[indices].sum(1) / weights[indices].sum(1))
    low, high = np.quantile(np.concatenate(draws), [.025, .975])
    return float(weighted.sum() / weights.sum()), float(low), float(high)


def metrics(frame, field="delta"):
    old, new = pl.col("old_rank"), pl.col("new_rank")
    n, won, lost = frame.select(pl.len(), ((old != 1) & (new == 1)).sum().alias("won"),
                                ((old == 1) & (new != 1)).sum().alias("lost")).row(0)
    avg, lo, hi = clustered(frame, field, "weight")
    return {"n": n, "mass": frame["weight"].sum(), "delta": avg,
            "ci_lo": lo, "ci_hi": hi, "first_won": won, "first_lost": lost}


def replay(arm):
    src = ROOT / f"{arm}_slots.parquet"
    if not (ROOT / f"{arm}_read.json").exists():
        raise ValueError(f"Missing complete read receipt for {arm}")
    dest = OUT / f"placement_{arm}"
    receipt = dest / "receipt.json"
    if not receipt.exists():
        subprocess.run([sys.executable, str(PLACEMENT / "run.py"), "--scores", str(src),
                        "--out", str(dest)], check=True)
    binding = json.loads(receipt.read_text())
    if binding["scores_sha256"] != file_digest(src)["sha256"]:
        raise ValueError(f"Placement scores changed after issuer replay for {arm}")
    return dest


def placement():
    issued = [pl.read_parquet(replay(arm) / "per_query.parquet").filter(pl.col("arm") == arm) for arm in ARMS]
    q = pl.read_parquet(LISTS / "queries.parquet", columns=["qid", "nn_lib"])
    per = (pl.concat(issued)
           .join(q, on="qid", validate="m:1")
           .with_columns(
               nn_band=(pl.when(pl.col("nn_lib").is_null()).then(pl.lit("unknown"))
                        .when(pl.col("nn_lib") < .5).then(pl.lit("<.5"))
                        .when(pl.col("nn_lib") < .7).then(pl.lit(".5–.7"))
                        .when(pl.col("nn_lib") < .85).then(pl.lit(".7–.85"))
                        .otherwise(pl.lit("≥.85"))),
               distance=(pl.when(pl.col("nn_lib").is_null()).then(pl.lit("unknown"))
                         .when(pl.col("nn_lib") < .7).then(pl.lit("far")).otherwise(pl.lit("near"))),
               rank_band=(pl.when(pl.col("old_rank") == 0).then(pl.lit("absent"))
                          .when(pl.col("old_rank") <= 2).then(pl.col("old_rank").cast(pl.String))
                          .when(pl.col("old_rank") <= 5).then(pl.lit("3–5"))
                          .when(pl.col("old_rank") <= 10).then(pl.lit("6–10"))
                          .when(pl.col("old_rank") <= 25).then(pl.lit("11–25")).otherwise(pl.lit(">25")))))
    cells, paired = [], []
    for (arm,), body in per.group_by("arm", maintain_order=True):
        for weight, dataset in (("native_judge", body.filter(pl.col("judge_weight") > 0)
                                 .with_columns(weight="judge_weight")),
                                ("uniform", body.with_columns(weight=pl.lit(1.0)))):
            for keys in ([], ["cls"], ["rank_band"], ["cls", "nn_band"],
                         ["cls", "distance", "rank_band"], ["cls", "rank_band"]):
                regions = (dataset.partition_by(keys, as_dict=True).items() if keys else [((), dataset)])
                for labels, region in regions:
                    group = {key: label for key, label in zip(keys, labels, strict=True)}
                    cells.append({"arm": arm, "weighting": weight} | group | metrics(region))
    bases = {arm: per.filter(pl.col("arm") == arm) for arm in ARMS}
    for lhs, rhs in (("mle", "origin"), ("listwise", "origin"), ("listwise", "mle")):
        comp = (bases[lhs].drop("old_rank").join(
            bases[rhs].select("qid", old_rank="new_rank", reference="rr"),
            on="qid", validate="1:1").with_columns(paired=pl.col("rr") - pl.col("reference")))
        for label, weights in (("native_judge", pl.col("judge_weight")), ("uniform", pl.lit(1.0))):
            frame = comp.with_columns(weight=weights).filter(pl.col("weight") > 0)
            for cls in ("all", "C1", "C2", "C3"):
                region = frame if cls == "all" else frame.filter(pl.col("cls") == cls)
                paired.append({"arm": lhs, "reference": rhs, "weighting": label, "cls": cls}
                              | metrics(region, "paired"))
    pl.DataFrame(cells, infer_schema_length=None).write_csv(OUT / "stratified.tsv", separator="\t")
    pl.DataFrame(paired).write_csv(OUT / "paired.tsv", separator="\t")

    def native(arm, cls):
        return metrics(bases[arm].filter(pl.col("judge_weight") > 0,
                       pl.lit(True) if cls == "all" else pl.col("cls") == cls)
                       .with_columns(weight="judge_weight"))

    control, treated = native("mle", "all"), native("listwise", "all")
    c2, c3 = native("listwise", "C2"), native("listwise", "C3")
    gates = {"judge": treated["delta"] >= .030, "control": abs(control["delta"]) <= .005,
             "c2_firsts": c2["first_won"] > c2["first_lost"], "c3": c3["delta"] >= -.005}
    return {"gate": "pass" if all(gates.values()) else "miss", "gates": gates,
            "native": {a: {k: native(a, k) for k in ("all", "C1", "C2", "C3")} for a in ARMS},
            "paired": [c for c in paired if c["weighting"] == "native_judge"]}


def pairs_for(arm, endpoints, edges, donor):
    q = (pl.read_parquet(ROOT / f"{arm}_pairs.parquet").with_columns(
         pl.col("spectra").cast(pl.List(pl.Int64)), pl.col("q", "q0").cast(pl.Float64)))
    source = q.select(*QKEY, "q", "q0")
    native = (endpoints.join(edges.select("edge_id", spectra="q_spectra"),
                            on="edge_id", validate="m:1").with_columns(
                            pl.col("spectra").cast(pl.List(pl.Int64)))
              .join(source, on=QKEY, how="left", validate="m:1"))
    if native.select(pl.any_horizontal(pl.col("q", "q0").is_null()).any()).item():
        raise ValueError(f"Missing fixed native endpoints for {arm}")

    def subtract(table, key, field):
        return table.filter(pl.col("side") == "rival").select(*key, rival=field).join(
            table.filter(pl.col("side") == "truth").select(*key, truth=field),
            on=key, validate="1:1").select(*key, (pl.col("rival") - pl.col("truth")).alias(field))

    margins = (edges.join(subtract(native, ["edge_id"], "q"), on="edge_id", validate="1:1")
               .join(subtract(native, ["edge_id"], "q0"), on="edge_id", validate="1:1")
               .rename({"target_formula": "formula", "q": "native_margin", "q0": "formula_margin"}))
    swap = donor.join(endpoints, on="edge_id", how="inner", validate="m:m").join(
        source.select(*QKEY, "q"), on=QKEY, how="left", validate="m:1")
    if swap["q"].null_count():
        raise ValueError(f"Missing fixed donor endpoints for {arm}")
    swap = subtract(swap, ["edge_id", "tier", "slot"], "q")
    donor_means = (pl.concat([swap, swap.with_columns(tier=pl.lit("all"))]).group_by("edge_id", "tier")
                   .agg(donor_margin=pl.col("q").mean(), donors=pl.len()))
    parts = margins.join(donor_means, on="edge_id", validate="1:m").with_columns(
        spectrum_margin=pl.col("native_margin") - pl.col("donor_margin"))
    full = margins.with_columns(tier=pl.lit("full"), donors=pl.lit(0, dtype=pl.UInt32))
    return pl.concat([parts, full], how="diagonal_relaxed").with_columns(arm=pl.lit(arm))


def mechanism():
    e = pl.read_parquet(PLACEBO / "q_prior/crossings.parquet").select(
        "edge_id", "qid", "target_formula", "pool", "cls", "allocated_loss", "allocated_judge_loss", "q_spectra")
    endpoints = pl.read_parquet(PLACEBO / "q_prior/endpoint_bindings.parquet").select(
        "edge_id", "side", "formula", "drawing_id")
    donor = (pl.read_parquet(PLACEBO / "bags.parquet").select("edge_id", "tier", "slot", "spectra")
             .join(e.select("edge_id"), on="edge_id", how="semi")
             .with_columns(pl.col("spectra").cast(pl.List(pl.Int64))))
    out = {arm: pairs_for(arm, endpoints, e, donor) for arm in ARMS}
    contrast = ("native_margin", "formula_margin", "spectrum_margin")
    ID = ["edge_id", "tier"]
    for lhs, rhs in (("mle", "origin"), ("listwise", "origin"), ("listwise", "mle")):
        compare = out[lhs].join(out[rhs].select(*ID, *contrast), on=ID, validate="1:1", suffix="_prev")
        assert len(compare) == len(out[lhs]) == len(out[rhs])
        out[f"{lhs}_minus_{rhs}"] = compare.with_columns(
            *[(pl.col(c) - pl.col(c + "_prev")).alias(c) for c in contrast],
            arm=pl.lit(f"{lhs}_minus_{rhs}"),
            cleared=(pl.col("native_margin_prev") > 0) & (pl.col("native_margin") <= 0),
            worsened=(pl.col("native_margin_prev") <= 0) & (pl.col("native_margin") > 0))
    all_pairs = pl.concat(list(out.values()), how="diagonal_relaxed")
    all_pairs.write_parquet(OUT / "mechanism_pairs.parquet")
    cells = []
    for (arm, tier), body in all_pairs.group_by("arm", "tier", maintain_order=True):
        for pool, frame in [("all", body), *[(p, body.filter(pl.col("pool") == p))
                                            for p in ("np", "pub", "e180")]]:
            for name, weights in (("uniform", pl.lit(1.0)), ("harm_weighted", pl.col("allocated_loss")),
                                  ("native_harm_weighted", pl.col("allocated_judge_loss"))):
                region = frame.with_columns(weight=weights).filter(pl.col("weight") > 0)
                if region.is_empty():
                    continue
                for what in contrast:
                    value, lo, hi = clustered(region, what, "weight")
                    if value is None:
                        continue
                    cells.append({"arm": arm, "tier": tier, "pool": pool, "weighting": name, "margin": what,
                                  "mean": value, "ci_lo": lo, "ci_hi": hi, "edges": len(region),
                                  "cleared": region["cleared"].sum(), "worsened": region["worsened"].sum()})
    pl.DataFrame(cells).write_csv(OUT / "mechanism.tsv", separator="\t")
    return [cell for cell in cells if cell["pool"] == "all" and cell["weighting"] == "native_harm_weighted"
            and ((cell["tier"] == "full" and cell["margin"] in ("formula_margin", "native_margin"))
                 or (cell["tier"] == "exact" and cell["margin"] == "spectrum_margin"))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--place-only", choices=ARMS)
    arm = ap.parse_args().place_only
    OUT.mkdir(exist_ok=True)
    if arm:
        print(replay(arm))
        sys.exit(0)
    with usage.Scope() as scope:
        result = placement()
        result["mechanism"] = mechanism()
        sources = [MANIFEST, *[ROOT / f"{arm}_{name}" for arm in ARMS
                              for name in ("read.json", "slots.parquet", "pairs.parquet")]]
        control = ROOT / "control64/read.json"
        if control.exists():
            result["control64"] = json.loads(control.read_text())["margins"]
            sources.append(control)
        result["inputs"] = {str(path): file_digest(path) for path in sources}
    result["usage"] = scope.report()
    with (OUT / "report.json").open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: result[k] for k in ("gate", "gates", "native", "usage")}))
