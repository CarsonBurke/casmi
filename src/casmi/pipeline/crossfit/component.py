from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import folds, judge, roster

ROLES = ("retrieval", "generation", "forward", "inverse", "ranking", "end_to_end")
EXPOSURE = ("trained", "relative", "unseen")


class Exposed(ValueError):
    pass


class FoldGenerationMismatch(ValueError):
    pass


@dataclass(frozen=True)
class Component:
    name: str
    role: str
    trained: np.ndarray
    exposed: bool = False
    fold_generation: str | None = None

    def __post_init__(self):
        assert self.role in ROLES, self.role
        assert self.trained.dtype == bool


def check_generation(component: Component, expected: str | None = None, require: bool = False) -> None:
    target = folds.generation() if expected is None else expected
    if component.fold_generation is None:
        if require:
            raise FoldGenerationMismatch(f"{component.name}: fold_generation is required to judge in-fold against generation {target!r}")
        return
    if component.fold_generation != target:
        raise FoldGenerationMismatch(f"{component.name}: trained under fold generation {component.fold_generation!r}, active generation is {target!r}")


@dataclass(frozen=True)
class Scores:
    bag: np.ndarray
    listed: np.ndarray
    better: np.ndarray
    tied: np.ndarray
    size: np.ndarray


def exposure(trained: np.ndarray, relations: dict | None = None, table: pl.DataFrame | None = None) -> np.ndarray:
    relations = folds.relations() if relations is None else relations
    table = folds.load().sort("mol_id") if table is None else table
    family = table["family"].to_numpy()
    near = np.isin(family, family[trained])
    for a, b in (("morgan_a", "morgan_b"), ("alias_a", "alias_b")):
        near[relations[a][trained[relations[b]]]] = True
        near[relations[b][trained[relations[a]]]] = True
    return np.where(trained, 0, np.where(near, 1, 2))


def column(component: Component, molecules: np.ndarray, level: np.ndarray) -> str:
    touched = bool((level[molecules] < 2).any())
    if touched and not component.exposed:
        raise Exposed(f"{component.name}: {int((level[molecules] == 0).sum())} judged molecules trained on, "
                      f"{int((level[molecules] == 1).sum())} related to trained ones, and the component is not marked exposed")
    return "exposed" if touched else "clean"


def metrics(role: str, s: Scores, budget: int = MAX_RANK) -> dict[str, np.ndarray]:
    rr = judge.rr_of(s.better, s.tied, s.listed)
    reach = s.listed.astype(np.float64)
    within = (s.listed & (s.better + s.tied < budget)).astype(np.float64)
    if role in ("retrieval", "generation"):
        return {"reach": reach, "reach_at_budget": within, "size": s.size.astype(np.float64), "ceiling": reach}
    return {"rr": rr, "rr_given_listed": np.where(s.listed, rr, np.nan), "top1": (s.listed & (s.better == 0) & (s.tied == 0)).astype(np.float64),
            "reach_at_budget": within, "ceiling": within if role == "end_to_end" else reach}


def report(component: Component, s: Scores, table: pl.DataFrame | None = None, draws: int = 2048) -> dict:
    check_generation(component)
    table = roster.load() if table is None else table
    t = table.with_columns(roster.cell(table))[s.bag]
    level = exposure(component.trained)
    mol = t["mol_id"].to_numpy()
    name = column(component, mol, level)
    cells, clusters = t["cell"].to_numpy(), t["cluster"].to_numpy()
    out: dict = {"component": component.name, "role": component.role, "column": name, "bags": len(s.bag), "metrics": {}, "by_exposure": {}}
    for metric, value in metrics(component.role, s).items():
        keep = np.isfinite(value)
        scale = max(1.0, float(np.nanmax(value))) if keep.any() else 1.0
        got = judge.headline(clusters[keep], cells[keep], {name: value[keep] / scale}, {}, draws=draws)["cells"]
        out["metrics"][metric] = {c: {"bags": v["bags"], "clusters": v["clusters"], name: [x * scale for x in v["rr"][name]]} for c, v in got.items()}
    first = next(iter(metrics(component.role, s).values()))
    for i, label in enumerate(EXPOSURE):
        mask = (level[mol] == i) & np.isfinite(first)
        if mask.any():
            got = judge.headline(clusters[mask], cells[mask], {label: np.clip(first[mask], 0, 1)}, {}, draws=draws)["cells"]
            out["by_exposure"][label] = {c: {"bags": v["bags"], "value": v["rr"][label]} for c, v in got.items()}
    return out


def transfer_mask(table: pl.DataFrame, fit: np.ndarray, cell: str = "present|np|timstof") -> np.ndarray:
    t = table.with_columns(roster.cell(table))
    kind = cell.split("|")[1]
    drop = t.filter((pl.col("domain") == cell.split("|")[2]) & (pl.col("cell").str.split("|").list.get(1) == kind))["mol_id"].to_numpy()
    out = fit.copy()
    out[drop] = False
    return out


SIMILARITY_BINS = (0.0, 0.4, 0.55, 0.65, 0.8, 1.0001)


def issued_scores(table: pl.DataFrame, bags: np.ndarray, keys: list[list[str]], budget: int = MAX_RANK) -> Scores:
    truth = table["key"].to_numpy()[bags]
    better = np.zeros(len(bags), np.int64)
    listed = np.zeros(len(bags), bool)
    size = np.zeros(len(bags), np.int64)
    for i, (own, answers) in enumerate(zip(truth.tolist(), keys, strict=True)):
        distinct = list(dict.fromkeys(answers))[:budget]
        size[i] = len(distinct)
        if own in distinct:
            listed[i], better[i] = True, distinct.index(own)
    return Scores(bags, listed, better, np.zeros(len(bags), np.int64), size)


def judge_issued(component: Component, fold: int, bags: np.ndarray, keys: list[list[str]], reference: np.ndarray | None = None,
                 table: pl.DataFrame | None = None, draws: int = 2048) -> dict:
    check_generation(component, require=not component.exposed)
    table = roster.load() if table is None else table
    bags = np.asarray(bags, np.int64)
    assert len(np.unique(bags)) == len(bags) == len(keys)
    assert (table["fold"].to_numpy()[bags] == fold).all(), "bags outside the judged fold"
    assert not table["store_dropped"].to_numpy()[bags].any()
    s = issued_scores(table, bags, keys)
    out = judge_scored(component, bags, judge.rr_of(s.better, s.tied, s.listed), table, draws, s)
    out["fold"] = fold
    if reference is not None:
        rr = judge.rr_of(s.better, s.tied, s.listed)
        via = np.asarray(reference, bool)
        out["reference_rows"] = {"share_of_bags": float(via.mean()), "rr_from_reference_rows": float((rr * via).mean()), "rr_without_them": float((rr * ~via).mean())}
    return out


def judge_scored(component: Component, bags: np.ndarray, rr: np.ndarray, table: pl.DataFrame | None = None, draws: int = 2048,
                 scores: Scores | None = None) -> dict:
    check_generation(component)
    table = roster.load() if table is None else table
    bags = np.asarray(bags, np.int64)
    rr = np.asarray(rr, np.float64)
    assert len(np.unique(bags)) == len(bags) == len(rr)
    t = table.with_columns(roster.cell(table))[bags]
    mol = t["mol_id"].to_numpy()
    cells, clusters = t["cell"].to_numpy(), t["cluster"].to_numpy()
    level = exposure(component.trained)
    if scores is None:
        name = column(component, mol, level)
        got = judge.headline(clusters, cells, {name: rr}, {}, draws=draws)["cells"]
        out: dict = {"component": component.name, "role": component.role, "column": name, "bags": len(bags),
                     "metrics": {"rr": {c: {"bags": v["bags"], "clusters": v["clusters"], name: v["rr"][name]} for c, v in got.items()}}, "by_exposure": {}}
        for i, label in enumerate(EXPOSURE):
            mask = level[mol] == i
            if mask.any():
                got = judge.headline(clusters[mask], cells[mask], {label: rr[mask]}, {}, draws=draws)["cells"]
                out["by_exposure"][label] = {c: {"bags": v["bags"], "value": v["rr"][label]} for c, v in got.items()}
    else:
        out = report(component, scores, table, draws)
    near = folds.nearest().sort("mol_id")
    out["by_nearest_training_molecule"] = {}
    for name in ("nearest_outside_fold", "nearest_in_fit"):
        value = near[name].to_numpy()[mol]
        curve = {}
        for lo, hi in zip(SIMILARITY_BINS[:-1], SIMILARITY_BINS[1:], strict=True):
            mask = (value >= lo) & (value < hi)
            if mask.any():
                got = judge.headline(clusters[mask], cells[mask], {"rr": rr[mask]}, {}, draws=draws)["cells"]
                curve[f"{lo:.2f}-{min(hi, 1):.2f}"] = {c: {"bags": v["bags"], "rr": v["rr"]["rr"]} for c, v in got.items()}
        out["by_nearest_training_molecule"][name] = curve
    return out


EXPOSURE_BITS = {"measured": 1, "simulated": 2, "structure": 4, "library": 8, "catalogue": 16, "fitted_query": 32}
TRAINED_BITS = 47


def from_exposure_table(
    path,
    column: str,
    role: str,
    exposed: bool = False,
    name: str | None = None,
    bits: int = TRAINED_BITS,
    fold_generation: str | None = None,
) -> Component:
    table = pl.read_parquet(path, columns=["mol_id", column]).sort("mol_id")
    assert table["mol_id"].to_numpy().tolist() == list(range(table.height))
    return Component(name or column, role, (table[column].to_numpy().astype(np.int64) & bits) > 0, exposed, fold_generation=fold_generation)
