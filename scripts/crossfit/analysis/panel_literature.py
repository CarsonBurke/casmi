from __future__ import annotations

import json

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import ROOT, catalogue, component, evaluate, panel, roster

RUN = panel.RUNS / "panel_literature"
EXPOSURE = ROOT / "data/tmp/exposure_map_20261212/exposure_table.parquet"
BASE = ("inverse_v3_frag", "forward_v2")
UNION = "v13_served_union"
BINS = ((-1, "not in catalogue"), (0, "0"), (10, "1-10"), (100, "11-100"), (1000, "101-1000"), (np.inf, ">1000"))
SEED = 20261212
DRAWS = 2000


def literature(table: pl.DataFrame, cat: catalogue.Catalogue) -> pl.DataFrame:
    rows = table["truth_row"].to_numpy()
    value = np.full(len(rows), -1.0)
    at = np.flatnonzero(rows >= 0)
    order = np.argsort(rows[at])
    value[at[order]] = np.expm1(np.asarray(cat.prior[rows[at][order], 1], np.float64)).round()
    label = np.full(len(rows), BINS[-1][1], dtype=object)
    for edge, name in reversed(BINS):
        label[value <= edge] = name
    return table.select("bag", literature=pl.Series(value), lit_bin=pl.Series(label.astype(str)))


def rank(v: np.ndarray) -> np.ndarray:
    return pl.Series(v).rank().to_numpy()


def census(frame: pl.DataFrame, by: list[str]) -> list[dict]:
    out = []
    for limit, name in ((-1, "not in catalogue"), (0, "<=0"), (10, "<=10"), (100, "<=100"), (np.inf, "any")):
        g = frame.filter(pl.col("literature") == -1) if limit == -1 else frame.filter(pl.col("literature") <= limit)
        if not g.height:
            continue
        got = g.group_by(by).agg(bags=pl.len(), molecules=pl.col("mol_id").n_unique(), clusters=pl.col("cluster").n_unique(),
                                 base_untrained_bags=pl.col("base_clean").sum(), base_untrained_molecules=pl.col("mol_id").filter("base_clean").n_unique(),
                                 base_untrained_clusters=pl.col("cluster").filter("base_clean").n_unique(),
                                 union_untrained_bags=pl.col("union_clean").sum(), union_untrained_molecules=pl.col("mol_id").filter("union_clean").n_unique()).sort(by)
        out += [{"literature": name} | r for r in got.to_dicts()]
    return out


def main() -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    table = roster.load()
    cat = catalogue.Catalogue()
    exposure = pl.read_parquet(EXPOSURE, columns=["mol_id", *BASE, UNION]).select(
        "mol_id", base_clean=pl.all_horizontal([(pl.col(c).cast(pl.Int64) & component.TRAINED_BITS) == 0 for c in BASE]),
        union_clean=(pl.col(UNION).cast(pl.Int64) & component.TRAINED_BITS) == 0)
    lit = literature(table, cat)
    judged = roster.judged(table).with_columns(natural=roster.natural(roster.judged(table))).join(lit, on="bag").join(exposure, on="mol_id")
    b = evaluate.labelled(evaluate.bags(table)).join(lit, on="bag").join(exposure, on="mol_id").with_columns(natural=pl.col("kind") == "np")
    report: dict = {"census": {
        "panel natural products by instrument and class": census(b.filter("natural"), ["domain", "class"]),
        "panel natural products by cell": census(b.filter("natural"), ["cell3"]),
        "roster natural products by instrument and catalogue presence": census(judged.filter("natural"), ["domain", "absent"]),
        "roster natural products by instrument and library": census(judged.filter("natural"), ["domain", "source"])}, "baselines": {}, "forward": {}}
    for path in sorted(evaluate.RR.glob("*__*.parquet")):
        system, arm = path.stem.split("__")
        if arm not in evaluate.ISSUED_ARMS:
            continue
        g = b.join(pl.read_parquet(path, columns=["bag", "rr"]), on="bag")
        rows = {}
        for (cell, name), h in g.sort("cell3", "literature").group_by("cell3", "lit_bin", maintain_order=True):
            got = evaluate.interval(h["design_weight"].to_numpy(), h["rr"].to_numpy(), h["cluster"].to_numpy(), rng, DRAWS)
            rows[f"{cell} | {name}"] = {"bags": h.height, "clusters": h["cluster"].n_unique(), "rr": [got["value"], got["lo"], got["hi"]]}
        report["baselines"][f"{system} | {arm}"] = rows
    if evaluate.FORWARD_V2.exists():
        f = pl.read_parquet(evaluate.FORWARD_V2).filter(pl.col("system") == "forward v2 as served").drop("class", "mol_id", "cluster").join(b.select("bag", "literature", "lit_bin", "cluster", "class"), on="bag")
        for (slice_, scope), g in f.sort("slice", "scope").group_by("slice", "scope", maintain_order=True):
            rows = {}
            for (name,), h in g.sort("literature").group_by("lit_bin", maintain_order=True):
                got = evaluate.interval(np.ones(h.height), h["rr"].to_numpy(), h["cluster"].to_numpy(), rng, DRAWS)
                pct = evaluate.interval(np.ones(h.height), h["percentile"].to_numpy(), h["cluster"].to_numpy(), rng, DRAWS)
                rows[name] = {"bags": h.height, "clusters": h["cluster"].n_unique(), "rr": [got["value"], got["lo"], got["hi"]], "percentile": [pct["value"], pct["lo"], pct["hi"]],
                              "median_list": float(h["n"].median())}
            x = np.log1p(np.maximum(g["literature"].to_numpy(), 0))
            ids, inverse = np.unique(g["cluster"].to_numpy(), return_inverse=True)
            trend = {}
            for m in ("rr", "percentile"):
                y = g[m].to_numpy()
                point = float(np.corrcoef(rank(x), rank(y))[0, 1])
                draws = []
                for _ in range(500):
                    take = np.repeat(np.arange(len(inverse)), np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[inverse])
                    draws.append(np.corrcoef(rank(x[take]), rank(y[take]))[0, 1])
                trend[m] = [point, float(np.nanquantile(draws, 0.025)), float(np.nanquantile(draws, 0.975))]
            report["forward"][f"{slice_} | {scope}"] = {"bags": g.height, "by_literature": rows, "spearman_with_literature": trend,
                                                        "spearman_list_size_with_literature": float(np.corrcoef(rank(x), rank(g["n"].to_numpy().astype(np.float64)))[0, 1])}
    (RUN / "panel_literature.json").write_text(json.dumps(report, indent=1))
    for title, rows in report["census"].items():
        print("==", title)
        for r in rows:
            print(" ", " | ".join(f"{k} {v}" for k, v in r.items()))
    for title, rows in report["baselines"].items():
        for label, r in rows.items():
            print(f"{title} | {label} | bags {r['bags']} cl {r['clusters']} rr {r['rr'][0]:.3f} [{r['rr'][1]:.3f},{r['rr'][2]:.3f}]")
    for title, got in report["forward"].items():
        print(f"forward v2 | {title} | bags {got['bags']} spearman rr {[round(v, 3) for v in got['spearman_with_literature']['rr']]} pct {[round(v, 3) for v in got['spearman_with_literature']['percentile']]} list size {got['spearman_list_size_with_literature']:.3f}")
        for label, r in got["by_literature"].items():
            print(f"forward v2 | {title} | {label} | bags {r['bags']} cl {r['clusters']} list {int(r['median_list'])} rr {r['rr'][0]:.3f} [{r['rr'][1]:.3f},{r['rr'][2]:.3f}] pct {r['percentile'][0]:.3f} [{r['percentile'][1]:.3f},{r['percentile'][2]:.3f}]")


if __name__ == "__main__":
    main()
