from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import folds, judge, roster
from casmi.core.metric import MAX_RANK

ROLES = ("retrieval", "generation", "forward", "inverse", "ranking", "end_to_end")
EXPOSURE = ("trained", "relative", "unseen")


class Exposed(ValueError):
    pass


@dataclass(frozen=True)
class Component:
    name: str
    role: str
    trained: np.ndarray
    exposed: bool = False

    def __post_init__(self):
        assert self.role in ROLES, self.role
        assert self.trained.dtype == bool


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
