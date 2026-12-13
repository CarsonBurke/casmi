from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import linprog, nnls

from casmi.core.chem import metric_keys
from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import OUT, ROOT, component, panel, roster

HELD = ROOT / "runs/crossfit/heldout"
STAGED = ROOT / "data/tmp/v13_crossfit_20261212"
LABELS = OUT / "panel_labels_20261212_s1.parquet"
NOISE = 0.035
SEED = 20261212


def bags(table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    staged = pl.read_parquet(STAGED / "staged_bags.parquet", columns=["bag", "molecule_id", "batch", "design_weight", "w1", "k"]).join(
        table.select("bag", "cluster"), on="bag")
    labels = pl.read_parquet(LABELS, columns=["bag", "class", "cell", "domain"])
    t = table.with_columns(roster.cell(table)).filter(~pl.col("store_dropped"))
    public = t.filter(pl.col("domain") != "timstof")["mol_id"].unique()
    paired = t.filter((pl.col("domain") == "timstof") & pl.col("mol_id").is_in(public.implode())).group_by("cell").agg(pl.len().alias("available"))
    population = pl.read_parquet(panel.PANEL / "additions.parquet").select("bag", population="kind")
    out = staged.join(labels, on="bag").join(population, on="bag", how="left").with_columns(kind=pl.col("cell").str.split("|").list.get(1).replace({"synth": "other"})).join(paired, on="cell", how="left")
    one = pl.col("class") == 1
    weight = pl.when(one).then(pl.col("available") / pl.len().over(one, "cell")).when(pl.col("population").is_not_null()).then(1.0).otherwise("design_weight")
    return out.with_columns(design_weight=weight).drop("available")


def issued_from_csv(paths: list[Path]) -> pl.DataFrame:
    t = pl.concat([pl.read_csv(p, schema_overrides={"molecule_id": pl.String, "smiles": pl.String}) for p in paths])
    t = t.with_columns(pl.col("smiles").fill_null("").str.split(";")).explode("smiles", empty_as_null=False).with_columns(rank=pl.int_range(pl.len()).over("molecule_id"))
    smiles = t["smiles"].unique().to_list()
    keys = pl.DataFrame({"smiles": smiles, "key": [k.decode() or None for k in metric_keys(smiles, 4)]}, schema={"smiles": pl.String, "key": pl.String})
    return t.join(keys, on="smiles", how="left").select("molecule_id", "rank", "key")


def issued_paths(source: dict, arm: str) -> list[Path]:
    name = source.get("arms", {}).get(arm, arm)
    globs = [source["glob"]] if isinstance(source["glob"], str) else source["glob"]
    return sorted(p for g in globs for p in ROOT.glob(g.format(arm=name)))


def read_issued(source: dict, paths: list[Path]) -> pl.DataFrame:
    if source["kind"] == "csv":
        return issued_from_csv(paths)
    if source["kind"] == "ik14":
        return pl.concat([issued_from_ik14(p) for p in paths])
    return pl.concat([pl.read_parquet(p).select("molecule_id", "rank", "key") for p in paths])


def issued_from_ik14(path: Path) -> pl.DataFrame:
    s = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key", "train_ik14s"])
    own = s.select(pl.concat_list("key", "train_ik14s").alias("ik14"), "key").explode("ik14", empty_as_null=False).unique(["ik14", "key"])
    return pl.read_parquet(path).join(own, on="ik14", how="left").with_columns(pl.col("key").fill_null(pl.col("ik14"))).select("molecule_id", "rank", "key")


def judge(issued: pl.DataFrame, table: pl.DataFrame | None = None) -> pl.DataFrame:
    table = roster.load() if table is None else table
    b = bags(table)
    if issued.schema["key"] != table.schema["key"] or issued.schema["molecule_id"] != b.schema["molecule_id"]:
        raise TypeError(f"issued keys are {issued.schema['key']} / {issued.schema['molecule_id']}, roster keys are {table.schema['key']}")
    if not issued["molecule_id"].is_in(b["molecule_id"].implode()).any():
        raise ValueError("no issued molecule_id is on the panel")
    truth = b.select("bag", "molecule_id").join(table.select("bag", pl.col("key").alias("truth")), on="bag")
    ranked = issued.with_columns(place=pl.col("rank").rank("dense").over("molecule_id") - 1).filter(pl.col("place") < MAX_RANK)
    hit = ranked.join(truth, on="molecule_id").filter(pl.col("key") == pl.col("truth")).group_by("bag").agg(pl.col("place").min())
    if hit.is_empty():
        known = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["key"])["key"]
        if not ranked["key"].is_in(known.implode()).any():
            raise ValueError("issued keys match no truth and no catalogued structure; the keys are not metric keys")
    size = ranked.group_by("molecule_id").agg(pl.col("place").n_unique().alias("issued"))
    return (truth.join(hit, on="bag", how="left").join(size, on="molecule_id", how="left")
            .select("bag", rr=pl.when(pl.col("place").is_null()).then(0.0).otherwise(1.0 / (pl.col("place") + 1)), issued=pl.col("issued").fill_null(0)))


def canary(rr: pl.DataFrame, arm: str, table: pl.DataFrame | None = None) -> pl.DataFrame:
    masked = {"served": pl.lit(False), "class": pl.col("class") > 1, "all": pl.lit(True)}[arm]
    return bags(table).filter(masked).join(rr, on="bag").filter(pl.col("rr") > 0).select("bag", "molecule_id", "batch", "class", "cell", "rr")


def require_canary(system: str, arm: str, rr: pl.DataFrame, table: pl.DataFrame | None = None) -> None:
    alive = canary(rr, arm, table)
    if alive.height:
        raise SystemExit(f"{system} {arm}: a library-only search found {alive.height} truths whose references must all be removed, by class "
                         f"{dict(alive.group_by('class').len().sort('class').iter_rows())}, batches {sorted(alive['batch'].unique().to_list())}; the mask leaks")


CELLS = ("class1|np", "class1|other", "class2|np", "class2|other", "class3|np", "class3|other")
CLASS2_NP = ("split", "unpaired", "removed", "pooled")
CLASS3_NP = ("measured", "zero", "as_class3_other")
FITS = {"A": ("fitA",), "B": ("fitA", "fitB"), "own": ("own",), "A+analog": ("fitA", "analog")}
SLACK = 0.01
MIN_ESS = 50
MIN_CLUSTERS = 30


def cells(arm: pl.DataFrame, everything: pl.DataFrame | None, table: pl.DataFrame | None = None) -> pl.DataFrame:
    b = bags(table)
    tims = pl.col("domain") == "timstof"
    label = pl.format("class{}|{}", "class", "kind")
    one = b.join(arm, on="bag").with_columns(
        cell3=pl.when(tims).then(label).when((pl.col("class") == 3) & (pl.col("kind") == "np")).then(pl.lit("class3|np")).otherwise(pl.format("{}|public", label)))
    one = one.with_columns(cell3=pl.when(pl.col("population").is_not_null()).then(pl.format("{}|public", "population"))
                           .when(pl.col("cell3") == "class2|np").then(pl.lit("class2|np|unpaired")).otherwise("cell3"))
    if everything is not None:
        two = b.filter((pl.col("class") == 1) & (pl.col("kind") == "np")).join(everything, on="bag").with_columns(cell3=pl.lit("class2|np|removed"), design_weight=pl.lit(1.0))
        one = pl.concat([one, two.select(one.columns)])
    return one


def summarise(frame: pl.DataFrame, draws: int = 2000) -> dict:
    rng = np.random.default_rng(SEED)
    out = {}
    pooled = frame.filter(pl.col("cell3").str.starts_with("class2|np|")).with_columns(cell3=pl.lit("class2|np|pooled"), design_weight=pl.lit(1.0))
    for (cell,), g in pl.concat([frame, pooled]).group_by("cell3", maintain_order=True):
        w, rr, cluster = g["design_weight"].to_numpy(), g["rr"].to_numpy(), g["cluster"].to_numpy()
        ids, inverse = np.unique(cluster, return_inverse=True)
        num, den = np.bincount(inverse, w * rr), np.bincount(inverse, w)
        pick = rng.integers(0, len(ids), (draws, len(ids)))
        boot = num[pick].sum(1) / den[pick].sum(1)
        out[cell] = {"bags": g.height, "clusters": len(ids), "ess": float(w.sum() ** 2 / (w * w).sum()), "rr": float(num.sum() / den.sum()),
                     "found": float((w * (rr > 0)).sum() / w.sum()),
                     "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975)), "se": float(boot.std())}
    return out


def layout(class2: str) -> tuple[str, ...]:
    if class2 != "split":
        return CELLS
    return tuple(c for cell in CELLS for c in (("class2|np|unpaired", "class2|np|removed") if cell == "class2|np" else (cell,)))


def by_exposure(frame: pl.DataFrame, source: dict, table: pl.DataFrame) -> dict:
    seen = pl.read_parquet(ROOT / source["path"], columns=["mol_id", *source["columns"]])
    flags = [((pl.col(c).cast(pl.Int64) & component.TRAINED_BITS) > 0) if seen.schema[c] != pl.Boolean else pl.col(c) for c in source["columns"]]
    label = pl.concat_list([pl.when(f).then(pl.lit(c)) for f, c in zip(flags, source["columns"], strict=True)]).list.drop_nulls().list.join("+")
    seen = seen.select("mol_id", exposure=pl.when(label == "").then(pl.lit("none")).otherwise(label))
    frame = frame.join(table.select("bag", "mol_id"), on="bag").join(seen, on="mol_id", how="left").with_columns(pl.col("exposure").fill_null("none"))
    return {key: summarise(g) for (key,), g in frame.group_by("exposure", maintain_order=True)}


def vector(detail: dict, class2: str, class3: str) -> list[float]:
    value = {c: v["rr"] for c, v in detail.items()}
    if class2 != "split":
        value["class2|np"] = detail[f"class2|np|{class2}"]["rr"]
    value["class3|np"] = {"measured": detail["class3|np"]["rr"], "zero": 0.0, "as_class3_other": detail["class3|other"]["rr"]}[class3]
    return [value[c] for c in layout(class2)]


def simplex_fit(a: np.ndarray, y: np.ndarray, weight: float = 1e3) -> np.ndarray:
    w, _ = nnls(np.vstack([a, weight * np.ones(a.shape[1])]), np.concatenate([y, [weight]]))
    return w / w.sum()


def admissible(a: np.ndarray, y: np.ndarray, target: np.ndarray, slack: float) -> tuple[float, float]:
    n = a.shape[1]
    bound = np.abs(a @ simplex_fit(a, y) - y).max() + slack
    ends = []
    for sign in (1.0, -1.0):
        got = linprog(sign * target, A_ub=np.vstack([a, -a]), b_ub=np.concatenate([y + bound, bound - y]), A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[(0, 1)] * n)
        ends.append(float(target @ got.x) if got.success else float("nan"))
    return min(ends), max(ends)


def predict(matrix: dict[str, list[float]], public: dict[str, dict], roles: tuple[str, ...], names: tuple[str, ...] = CELLS) -> dict:
    fit = [n for n in matrix if {public[n]["role"], *public[n].get("also", ())} & set(roles)] if roles != ("own",) else [n for n in matrix if public[n].get("own")]
    held = [n for n in matrix if n not in fit]
    if len(fit) < 2:
        return {"fit": fit, "skipped": "fewer than two fitted systems present"}
    a, y = np.array([matrix[n] for n in fit]), np.array([public[n]["score"] for n in fit])
    w = simplex_fit(a, y)
    out = {"fit": fit, "weights": dict(zip(names, w.round(4).tolist(), strict=True)), "singular_values": np.linalg.svd(a, compute_uv=False).round(4).tolist(),
           "fit_residual": {n: float(a[i] @ w - y[i]) for i, n in enumerate(fit)},
           "weight_range": {c: [round(v, 3) for v in admissible(a, y, np.eye(len(names))[j], SLACK)] for j, c in enumerate(names)}, "held": {}}
    for n in held:
        row = np.array(matrix[n])
        lo, hi = admissible(a, y, row, SLACK)
        point = float(row @ w)
        out["held"][n] = {"public": public[n]["score"], "family": public[n]["family"], "predicted": point, "range": [lo, hi], "residual": point - public[n]["score"],
                          "within_noise": bool(lo - NOISE <= public[n]["score"] <= hi + NOISE), "point_within_noise": bool(abs(point - public[n]["score"]) <= NOISE),
                          "width": hi - lo, "decisive": bool(hi - lo <= 2 * NOISE)}
    families = {public[n]["family"] for n in fit}
    cross = {n: v for n, v in out["held"].items() if v["family"] not in families}
    out["cross_family"] = {"systems": sorted(cross), "families": sorted({v["family"] for v in cross.values()}),
                           "pass": int(sum(v["within_noise"] for v in cross.values())), "of": len(cross),
                           "point_pass": int(sum(v["point_within_noise"] for v in cross.values())),
                           "decisive": int(sum(v["decisive"] for v in cross.values())),
                           "decisive_pass": int(sum(v["decisive"] and v["within_noise"] for v in cross.values()))}
    if "release510" in out["held"] and roles == ("fitA",):
        discount = public["release510"]["score"] / out["held"]["release510"]["predicted"]
        out["learned_discount"] = {"fitted_on": "release510", "factor": discount, "held": {
            n: {"predicted": v["predicted"] * discount, "residual": v["predicted"] * discount - v["public"]}
            for n, v in out["held"].items() if public[n].get("learned") and n != "release510"}}
    return out


def leave_one_out(matrix: dict[str, list[float]], public: dict[str, dict]) -> dict:
    names = list(matrix)
    a, y = np.array([matrix[n] for n in names]), np.array([public[n]["score"] for n in names])
    out = {}
    for i, n in enumerate(names):
        keep = np.arange(len(names)) != i
        if keep.sum() >= 2:
            w = simplex_fit(a[keep], y[keep])
            out[n] = {"predicted": float(a[i] @ w), "residual": float(a[i] @ w - y[i])}
    return out


ARMS = ("served", "class", "all")


def write_rr(system: str, arm: str, issued: pl.DataFrame, public: dict, table: pl.DataFrame, wanted: pl.DataFrame, target: Path) -> None:
    absent = wanted.filter(~pl.col("molecule_id").is_in(issued["molecule_id"].implode()))
    if absent.height:
        print(f"{system} {arm}: not judged, {absent.height} of {wanted.height} panel molecules have no issued list (batches {sorted(absent['batch'].unique().to_list())})", flush=True)
        return
    got = judge(issued, table).join(wanted.select("bag"), on="bag", how="semi")
    if public[system].get("canary"):
        require_canary(system, arm, got, table)
    target.parent.mkdir(parents=True, exist_ok=True)
    got.write_parquet(target)
    print(system, arm, got.height, round(got["rr"].mean(), 4), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", type=Path, default=HELD / "public.json")
    parser.add_argument("--batches", type=int, nargs="+")
    args = parser.parse_args()
    public = json.loads(args.public.read_text())
    table = roster.load()
    panel_bags = bags(table)
    if args.batches is not None:
        panel_bags = panel_bags.filter(pl.col("batch").is_in(args.batches))
    tag = "all" if args.batches is None else "batches" + "".join(f"{b:02d}" for b in args.batches)
    rr_dir = HELD / "rr" / tag
    for name, entry in public.items():
        for arm in ARMS:
            target = rr_dir / f"{name}__{arm}.parquet"
            if "issued" not in entry:
                continue
            paths = issued_paths(entry["issued"], arm)
            if not paths:
                continue
            if target.exists() and target.stat().st_mtime >= max(p.stat().st_mtime for p in paths):
                continue
            target.unlink(missing_ok=True)
            write_rr(name, arm, read_issued(entry["issued"], paths), public, table, panel_bags, target)
    detail = {}
    for name in public:
        arm = rr_dir / f"{name}__class.parquet"
        everything = rr_dir / f"{name}__all.parquet"
        if not arm.exists() or not everything.exists():
            continue
        if public[name].get("canary"):
            require_canary(name, "class", pl.read_parquet(arm), table)
            require_canary(name, "all", pl.read_parquet(everything), table)
        detail[name] = summarise(cells(pl.read_parquet(arm), pl.read_parquet(everything), table))
    decoys = pl.read_parquet(HELD / "decoy_bags.parquet")["bag"]
    without, decoy, exposure, reach = {}, {}, {}, {}
    for name in detail:
        frame = cells(pl.read_parquet(rr_dir / f"{name}__class.parquet"), pl.read_parquet(rr_dir / f"{name}__all.parquet"), table)
        hit = frame.filter(pl.col("bag").is_in(decoys.implode()))
        without[name] = summarise(frame.filter(~pl.col("bag").is_in(decoys.implode())))
        if "reach" in public[name]:
            pool = {arm: pl.concat([pl.read_parquet(p) for p in issued_paths(public[name]["reach"], arm)]).join(panel_bags.select("bag", "molecule_id"), on="molecule_id")
                    .select("bag", rr=pl.col(public[name]["reach"]["column"]).cast(pl.Float64)) for arm in ("class", "all")}
            reach[name] = {c: v["rr"] for c, v in summarise(cells(pool["class"], pool["all"], table)).items()}
        if "exposure" in public[name]:
            exposure[name] = by_exposure(frame, public[name]["exposure"], table)
        decoy[name] = {cell: {"bags": g.height, "rr": float(g["rr"].mean()), "cell_rr": detail[name][cell]["rr"], "cell_lo": detail[name][cell]["lo"], "cell_hi": detail[name][cell]["hi"],
                              "outside_cell_interval": bool(not detail[name][cell]["lo"] <= g["rr"].mean() <= detail[name][cell]["hi"])}
                       for (cell,), g in hit.group_by("cell3", maintain_order=True)}
    weak = sorted({c for d in detail.values() for c, v in d.items() if v["ess"] < MIN_ESS or v["clusters"] < MIN_CLUSTERS})
    agreement = {}
    for name, d in detail.items():
        x, z = d["class2|np|unpaired"], d["class2|np|removed"]
        gap = z["rr"] - x["rr"]
        agreement[name] = {"unpaired": x["rr"], "removed": z["rr"], "difference": gap, "z": gap / max(float(np.hypot(x["se"], z["se"])), 1e-9)}
    out = {"systems": {n: {k: public[n].get(k) for k in ("score", "source", "family", "role", "arm", "convention", "confidence")} for n in detail},
           "detail": detail, "reach": reach, "detail_by_exposure": exposure, "detail_without_decoy_bags": without, "decoy_bags": decoy,
           "cells_that_cannot_support_a_claim": {"rule": f"effective sample size under {MIN_ESS} or fewer than {MIN_CLUSTERS} clusters", "cells": weak},
           "class2_np_agreement": agreement, "variants": {}}
    for class2 in CLASS2_NP:
        for class3 in CLASS3_NP:
            matrix = {n: vector(d, class2, class3) for n, d in detail.items()}
            out["variants"][f"class2np={class2},class3np={class3}"] = {name: predict(matrix, public, roles, layout(class2)) for name, roles in FITS.items()} | {
                "leave_one_out": leave_one_out(matrix, public)}
    (HELD / ("heldout.json" if args.batches is None else f"heldout_{tag}.json")).write_text(json.dumps(out, indent=1))
    for name, d in detail.items():
        print(name, public[name]["score"], {c: round(v["rr"], 3) for c, v in d.items() if not c.endswith("|public")})
    for name, split in exposure.items():
        for key, d in split.items():
            print(name, "exposure", key, {c: (v["bags"], round(v["rr"], 3)) for c, v in d.items() if not c.endswith("|public") and not c.endswith("|pooled")})
    for name, d in reach.items():
        print(name, "reach", {c: round(v, 3) for c, v in d.items()})
    for name, v in agreement.items():
        print(name, "class2|np unpaired", round(v["unpaired"], 3), "removed", round(v["removed"], 3), "z", round(v["z"], 1))
    print("cells that cannot support a per-cell claim:", weak)
    for name, d in decoy.items():
        flagged = {c: (v["bags"], round(v["rr"], 3), round(v["cell_rr"], 3)) for c, v in d.items() if v["outside_cell_interval"]}
        if flagged:
            print("decoy bags outside their cell interval:", name, flagged)
    for key, variant in out["variants"].items():
        for fit in FITS:
            v = variant[fit]
            if v.get("held"):
                print(key, fit, v["weights"], v["weight_range"], v["cross_family"])
                for n, h in v["held"].items():
                    print("  ", n, h["family"], "public", h["public"], "predicted", round(h["predicted"], 3), [round(x, 3) for x in h["range"]], "width", round(h["width"], 3), "residual", round(h["residual"], 3), "within noise", h["within_noise"], "point", h["point_within_noise"], "decisive", h["decisive"])

if __name__ == "__main__":
    main()
