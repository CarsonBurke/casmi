from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import component, folds, forward, panel, roster

HELD = panel.RUNS / "heldout"
RR = HELD / "rr/all"
FORWARD_V2 = panel.RUNS / "forward_clean/per_bag.parquet"
ISSUED_BASELINES = {"prior": "prior", "np-first": "np-prior", "library search": "libsearch", "analog": "analog"}
FORWARD_BASELINES = ("prior", "np-first", "random", "oracle")
ISSUED_ARMS = ("served", "class", "all")
MIN_ESS = 50
MIN_CLUSTERS = 30
SEED = 20261212


class Uncovered(ValueError):
    pass


class MissingBaseline(FileNotFoundError):
    pass


def bags(table: pl.DataFrame | None = None) -> pl.DataFrame:
    return panel.bags(table).with_columns(kind=pl.col("cell").str.split("|").list.get(1).replace({"synth": "other"}))


def labelled(b: pl.DataFrame) -> pl.DataFrame:
    label = pl.format("class{}|{}", "class", "kind")
    cell = (pl.when(pl.col("population") == panel.NOT_PUBCHEM).then(pl.lit("np not in PubChem|public"))
            .when(pl.col("population") == panel.PAIRED_OTHER).then(pl.lit("class1 np molecule|public"))
            .when((pl.col("domain") == "timstof") & (label == "class2|np")).then(pl.lit("class2|np|unpaired"))
            .when(pl.col("domain") == "timstof").then(label)
            .when((pl.col("class") == 3) & (pl.col("kind") == "np")).then(pl.lit("class3|np"))
            .otherwise(pl.format("{}|public", label)))
    return b.with_columns(cell3=cell)


def cells(arm: pl.DataFrame, everything: pl.DataFrame | None, table: pl.DataFrame | None = None) -> pl.DataFrame:
    b = bags(table)
    one = labelled(b).join(arm, on="bag")
    if everything is not None:
        two = b.filter((pl.col("class") == 1) & (pl.col("kind") == "np") & (pl.col("domain") == "timstof")).join(everything, on="bag").with_columns(
            cell3=pl.lit("class2|np|removed"), design_weight=pl.lit(1.0))
        one = pl.concat([one, two.select(one.columns)])
    return one


def interval(weight: np.ndarray, value: np.ndarray, cluster: np.ndarray, rng: np.random.Generator, draws: int) -> dict:
    ids, inverse = np.unique(cluster, return_inverse=True)
    num, den = np.bincount(inverse, weight * value), np.bincount(inverse, weight)
    pick = rng.integers(0, len(ids), (draws, len(ids)))
    boot = num[pick].sum(1) / den[pick].sum(1)
    return {"value": float(num.sum() / den.sum()), "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975)), "se": float(boot.std())}


def size(g: pl.DataFrame) -> dict:
    w = g["design_weight"].to_numpy()
    _, inverse = np.unique(g["cluster"].to_numpy(), return_inverse=True)
    per = np.bincount(inverse, w)
    ess = float(per.sum() ** 2 / (per * per).sum())
    return {"bags": g.height, "clusters": len(per), "ess_bags": float(w.sum() ** 2 / (w * w).sum()), "ess": ess,
            "supports_a_claim": bool(ess >= MIN_ESS and len(per) >= MIN_CLUSTERS)}


def summarise(frame: pl.DataFrame, draws: int = 2000) -> dict:
    rng = np.random.default_rng(SEED)
    out = {}
    pooled = frame.filter(pl.col("cell3").str.starts_with("class2|np|")).with_columns(cell3=pl.lit("class2|np|pooled"), design_weight=pl.lit(1.0))
    for (cell,), g in pl.concat([frame, pooled]).group_by("cell3", maintain_order=True):
        w, rr = g["design_weight"].to_numpy(), g["rr"].to_numpy()
        got = interval(w, rr, g["cluster"].to_numpy(), rng, draws)
        out[cell] = size(g) | {
            "rr": got["value"], "found": float((w * (rr > 0)).sum() / w.sum()), "lo": got["lo"], "hi": got["hi"], "se": got["se"]}
    return out


def rr_of_lists(issued: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    ranked = issued.with_columns(place=pl.col("rank").rank("dense").over("bag") - 1).filter(pl.col("place") < MAX_RANK)
    hit = ranked.join(truth.select("bag", "truth"), on="bag").filter(pl.col("key") == pl.col("truth")).group_by("bag").agg(pl.col("place").min())
    count = ranked.group_by("bag").agg(pl.col("place").n_unique().alias("issued"))
    return truth.select("bag").join(hit, on="bag", how="left").join(count, on="bag", how="left").select(
        "bag", rr=pl.when(pl.col("place").is_null()).then(0.0).otherwise(1.0 / (pl.col("place") + 1)), issued=pl.col("issued").fill_null(0))


def guard(components: Mapping[int, component.Component], judged: pl.DataFrame) -> dict:
    f = folds.load().sort("mol_id")
    fold, buffer = f["fold"].to_numpy(), f["buffer"].to_numpy()
    out = {}
    for k, c in sorted(components.items()):
        component.check_generation(c, require=True)
        assert len(c.trained) == len(fold), f"{c.name}: trained mask covers {len(c.trained)} molecules, the fold file {len(fold)}"
        outside = c.trained & ~folds.fit_mask(fold, buffer, (k,))
        inside = {"trained_in_judged_fold": int((outside & (fold == k)).sum()), "trained_in_buffer": int((outside & (fold != k)).sum())}
        if outside.any() and not c.exposed:
            raise component.Exposed(f"{c.name}: trained on {int((outside & (fold == k)).sum())} molecules of judged fold {k} and "
                                    f"{int((outside & (fold != k)).sum())} inside its buffer, and the component is not marked exposed")
        molecules = judged.filter(pl.col("fold") == k)["mol_id"].to_numpy()
        out[str(k)] = inside | {"component": c.name, "role": c.role, "exposed": c.exposed, "trained_molecules": int(c.trained.sum()), "bags": len(molecules),
                       "column": component.column(c, molecules, component.exposure(c.trained)) if len(molecules) else "clean"}
    return out


def judged_bags(components: Mapping[int, component.Component], covered: pl.Series, table: pl.DataFrame | None, partial: bool,
                batches: list[int] | None = None) -> tuple[pl.DataFrame, dict]:
    b = labelled(bags(table)).filter(pl.col("fold").is_in(list(components)))
    if batches is not None:
        b = b.filter(pl.col("batch").is_in(batches))
    stray = covered.unique().filter(~covered.unique().is_in(b["bag"].implode()))
    if stray.len():
        raise Uncovered(f"{stray.len()} bags are not panel bags of folds {sorted(components)}")
    missing = b.filter(~pl.col("bag").is_in(covered.unique().implode()))
    if missing.height and not partial:
        raise Uncovered(f"{missing.height} of {b.height} panel bags of folds {sorted(components)} have no answer, by cell "
                        f"{dict(missing.group_by('cell3').len().sort('cell3').iter_rows())}; pass partial=True to judge the covered bags only")
    return b.filter(pl.col("bag").is_in(covered.unique().implode())), dict(missing.group_by("cell3").len().sort("cell3").iter_rows())


def beside(g: pl.DataFrame, names: list[str], rng: np.random.Generator, draws: int, value: str = "rr") -> dict:
    w, cluster, own = g["design_weight"].to_numpy(), g["cluster"].to_numpy(), g[value].to_numpy()
    out = {}
    for name in names:
        have = g[name].is_not_null().to_numpy()
        if not have.any():
            continue
        other = g[name].to_numpy()[have]
        out[name] = {"bags": int(have.sum()), "rr": interval(w[have], other, cluster[have], rng, draws),
                     "component_minus": interval(w[have], own[have] - other, cluster[have], rng, draws)}
    return out


def judge_lists(components: Mapping[int, component.Component], issued: pl.DataFrame, arm: str = "class", table: pl.DataFrame | None = None,
                partial: bool = False, answered: pl.Series | None = None, draws: int = 2000) -> dict:
    if arm not in ISSUED_ARMS:
        raise ValueError(f"arm {arm!r} is not one of {ISSUED_ARMS}")
    if any(c.role == "forward" for c in components.values()):
        raise ValueError("a forward component issues no lists; use judge_scores")
    table = roster.load() if table is None else table
    if issued.schema["key"] != table.schema["key"]:
        raise TypeError(f"issued keys are {issued.schema['key']}, roster keys are {table.schema['key']}")
    if not issued.select("bag", "rank").is_unique().all() or issued.group_by("bag").len()["len"].max() > MAX_RANK:
        raise ValueError(f"issued lists need one key per rank and at most {MAX_RANK} ranks per bag")
    covered = issued["bag"] if answered is None else answered
    if not issued["bag"].is_in(covered.implode()).all():
        raise Uncovered("a list was issued for a bag outside the answered set")
    b, unanswered = judged_bags(components, covered, table, partial, None if panel.ARMS[arm] is None else panel.arm_batches(arm))
    truth = b.select("bag").join(table.select("bag", pl.col("key").alias("truth")), on="bag")
    frame = b.join(rr_of_lists(issued.select("bag", "rank", "key"), truth), on="bag")
    names = []
    for name, system in ISSUED_BASELINES.items():
        path = RR / f"{system}__{arm}.parquet"
        if not path.exists():
            raise MissingBaseline(f"{path}: run scripts/crossfit/heldout.py after the weight-free systems")
        frame = frame.join(pl.read_parquet(path).select("bag", pl.col("rr").alias(name)), on="bag", how="left")
        names.append(name)
    rng = np.random.default_rng(SEED)
    out = {"role": "issued", "panel": panel.PANEL.name, "fold_generation": folds.generation(), "arm": arm, "folds": guard(components, b), "bags": frame.height,
           "panel_bags_unanswered": unanswered, "cells": {}}
    for (cell,), g in frame.sort("cell3").group_by("cell3", maintain_order=True):
        w, rr = g["design_weight"].to_numpy(), g["rr"].to_numpy()
        out["cells"][cell] = size(g) | {"component": interval(w, rr, g["cluster"].to_numpy(), rng, draws), "found": float((w * (rr > 0)).sum() / w.sum()),
                                        "baselines": beside(g, names, rng, draws)}
    out["cells_that_cannot_support_a_claim"] = sorted(c for c, v in out["cells"].items() if not v["supports_a_claim"])
    return out


def judge_scores(components: Mapping[int, component.Component], scores: pl.DataFrame, table: pl.DataFrame | None = None, partial: bool = False,
                 lists_path: Path = forward.LISTS, draws: int = 2000) -> dict:
    if any(c.role != "forward" for c in components.values()):
        raise ValueError("judge_scores takes forward components; use judge_lists for issued lists")
    table = roster.load() if table is None else table
    if not scores.select("bag", "row").is_unique().all() or not scores["score"].cast(pl.Float64).is_finite().all():
        raise ValueError("scores need one finite value per (bag, row)")
    b, unanswered = judged_bags(components, scores["bag"], table, partial)
    lists = forward.published(lists_path, b["bag"])
    unscored = lists.join(scores.select("bag", "row"), on=["bag", "row"], how="anti")
    unlisted = b.filter(~pl.col("bag").is_in(lists["bag"].unique().implode())).height
    if (unscored.height or unlisted) and not partial:
        raise Uncovered(f"{unscored.height} published rows of {unscored['bag'].n_unique()} judged bags carry no score ({int(unscored['extra'].sum())} of them truths outside "
                        f"the catalogue window) and {unlisted} judged bags have no published list; pass partial=True to judge the bags whose scope is fully scored")
    own = forward.per_bag(lists, scores)
    controls = {name: forward.per_bag(lists, s).select("bag", "scope", pl.col("rr").alias(name)) for name, s in forward.base_scores(lists).items()}
    if lists_path == forward.LISTS:
        if not forward.CONTROLS.exists() or forward.CONTROLS.with_suffix(".json").read_text() != forward.LISTS.with_suffix(".json").read_text():
            raise MissingBaseline(f"{forward.CONTROLS} is missing or was computed on other lists: run python -m casmi.pipeline.crossfit.forward controls")
        stored = pl.read_parquet(forward.CONTROLS).filter(pl.col("system").is_in(["random", "oracle"])).pivot("system", index=["bag", "scope"], values="rr")
        controls |= {name: stored.select("bag", "scope", name) for name in ("random", "oracle")}
    frame = own.join(b, on="bag")
    for extra in controls.values():
        frame = frame.join(extra, on=["bag", "scope"], how="left")
    served = None
    if FORWARD_V2.exists():
        served = pl.read_parquet(FORWARD_V2).filter((pl.col("system") == "forward v2 as served") & ~pl.col("trained")).select("bag", "scope", pl.col("rr").alias("forward v2 untrained slice"))
        frame = frame.join(served, on=["bag", "scope"], how="left")
    names = [n for n in (*FORWARD_BASELINES, "forward v2 untrained slice") if n in frame.columns]
    rng = np.random.default_rng(SEED)
    measured = own.join(b.select("bag", "cell3"), on="bag")
    out = {"role": "forward", "panel": panel.PANEL.name, "fold_generation": folds.generation(), "folds": guard(components, b), "bags": b.height,
           "panel_bags_unanswered": unanswered,
           "judged_bags_not_measured": {scope: dict(b.join(g.select("bag"), on="bag", how="anti").group_by("cell3").len().sort("cell3").iter_rows())
                                        for (scope,), g in measured.sort("scope").group_by("scope", maintain_order=True)}, "scopes": {}}
    for (scope,), s in frame.sort("scope", "cell3").group_by("scope", maintain_order=True):
        per = {}
        for (cell,), g in s.group_by("cell3", maintain_order=True):
            w, cluster = g["design_weight"].to_numpy(), g["cluster"].to_numpy()
            per[cell] = size(g) | {"median_list": float(g["n"].median()), "component": interval(w, g["rr"].to_numpy(), cluster, rng, draws),
                                   "top1": interval(w, g["top1"].to_numpy(), cluster, rng, draws), "baselines": beside(g, names, rng, draws)}
        out["scopes"][scope] = per
    if served is not None:
        level = served.join(labelled(bags(table)), on="bag")
        out["forward_v2_untrained_slice_all_folds"] = {
            f"{scope}|{cell}": size(g) | {"rr": interval(g["design_weight"].to_numpy(), g["forward v2 untrained slice"].to_numpy(), g["cluster"].to_numpy(), rng, draws)}
            for (scope, cell), g in level.sort("scope", "cell3").group_by("scope", "cell3", maintain_order=True)}
    out["cells_that_cannot_support_a_claim"] = sorted({c for per in out["scopes"].values() for c, v in per.items() if not v["supports_a_claim"]})
    return out


def lines(report: dict) -> list[str]:
    def show(v: dict) -> str:
        return f"{v['value']:.3f} [{v['lo']:.3f},{v['hi']:.3f}]"

    out = []
    for scope, per in (report["scopes"].items() if report["role"] == "forward" else [("", report["cells"])]):
        for cell, v in per.items():
            others = "; ".join(f"{n} {show(x['rr'])} delta {show(x['component_minus'])} ({x['bags']})" for n, x in v["baselines"].items())
            out.append(f"{scope + ' ' if scope else ''}{cell}: {v['bags']} bags / {v['clusters']} clusters, ESS {v['ess']:.0f}{'' if v['supports_a_claim'] else ' (no per-cell claim)'}: "
                       f"component {show(v['component'])}; {others}")
    return out
