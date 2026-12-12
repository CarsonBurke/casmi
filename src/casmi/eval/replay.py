"""Judge a frozen candidate census, separately from retrieval or fitting.

Use raw drawing keys only to bind predictions. Use the evaluator's canonical keys
and external truth for scoring. No truth-conditioned deletion or inferred roster.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.transfer import checked
from casmi.metric import grouped_rr


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def roster(data: Path) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    panel = pl.read_parquet(
        checked(
            data / "tmp/reach_vs_order_20261211/panel.parquet",
            "6acb7db99139e5f9200b355815ad34049c2a2025f18db1eb78febda11d14e6c6",
        ),
        columns=["uid", "family", "truth_key", "v13_cls", "masked_c3"],
    ).sort("uid")
    meta = json.loads(
        checked(
            data / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json",
            "6195be3350d09e12755e8d7b317d111873b0a8e9a69a6e4825752beb9e5d228b",
        ).read_text()
    )
    attrs = pl.read_parquet(
        checked(
            data / "cache/realistic_present_panel_v1.parquet",
            "65a463a3e79e44182e29c835d4dae2ce38611e5d7e097d9c95a1f3ba41d2bf17",
        ),
        columns=["query_id", "truth_in_np_db", "truth_has_lit", "max_tan_to_lib"],
    ).unique()
    panel = panel.join(
        attrs, left_on="uid", right_on="query_id", how="left", validate="1:1", maintain_order="left"
    )
    ids = panel["uid"].to_list()
    for col, key in [("truth_key", "truth_key_by_uid"), ("family", "uid_to_family")]:
        require(dict(zip(ids, panel[col], strict=True)) == meta[key], f"panel {col} mismatch")
    require(panel.height == 1012 and panel["truth_key"].n_unique() == 954, "incomplete panel")
    require(
        panel.select("truth_key", "family").n_unique() == panel["truth_key"].n_unique(),
        "same truth in multiple bootstrap families",
    )
    folds = pl.Series("fold", [meta["uid_to_fold"][u] for u in ids])
    for col in ("truth_key", "family"):
        require(
            panel.with_columns(folds).group_by(col).agg(pl.col("fold").n_unique())["fold"].max() == 1,
            "family or alias split across folds",
        )

    def subset(name):
        return np.isin(ids, meta["slices_uids"][name])

    cls = panel["v13_cls"].to_numpy()
    c3 = panel["masked_c3"].to_numpy()
    member = cls != "C3"
    require(
        panel.filter(pl.Series(member | c3))["truth_key"].n_unique() == int((member | c3).sum()) == 845,
        "exact comparison repeats a molecule",
    )
    np_db = panel["truth_in_np_db"].fill_null(False).to_numpy() & ~c3
    lit = panel["truth_has_lit"].fill_null(False).to_numpy()
    cells = {
        "np250": subset("timstof_np_250"),
        "np_lowlit": np_db & ~lit,
        "np_highlit": np_db & lit,
        "pub": subset("writer_unexposed_pub"),
        "e180": subset("e180_clean"),
        "heavy550_notwin": subset("non_mh_and_heavy550")
        & (panel["max_tan_to_lib"].fill_null(0).to_numpy() < 0.99),
        "c3": c3,
        "v13_C1": cls == "C1",
        "v13_C2": cls == "C2",
        "v13_C2_np": (cls == "C2") & np_db,
        "v13_C2_nonnp": (cls == "C2") & ~np_db,
        "v13_C1C2": member,
        "v13_C3": ~member,
        "all": np.ones(len(ids), bool),
    }
    return panel, cells


@dataclass
class Judge:
    ids: pl.DataFrame
    starts: np.ndarray
    truth: np.ndarray
    keys: np.ndarray

    @classmethod
    def build(cls, panel: pl.DataFrame, census: pl.DataFrame):
        """census includes every proposed row. Each uid must have a record, even on failure."""
        keys = ["uid", "metric_key"]
        require(
            panel.height
            and panel["uid"].n_unique() == panel.height
            and all(
                not panel[col].null_count() and not (panel[col] == "").any() for col in ("uid", "truth_key")
            ),
            "ambiguous roster",
        )
        require(not any(census.select(*keys, "mk").null_count().row(0)), "missing candidate identity")
        require(not any((census[c] == "").any() for c in [*keys, "mk"]), "empty identity")
        require(census.select(keys).n_unique() == census.height, "duplicate source rows")
        rows = census.select(*keys, "mk").sort(keys)
        sizes = rows.group_by("uid", maintain_order=True).len()
        require(sizes["uid"].equals(panel["uid"]), "wrong or incomplete query roster")
        starts = sizes["len"].to_numpy().cumsum(dtype=np.int64)
        truth = rows["mk"].to_numpy() == np.repeat(panel["truth_key"].to_numpy(), sizes["len"].to_numpy())
        return cls(rows.select(keys), np.r_[0, starts[:-1]], truth, rows["mk"].to_numpy())

    def bind(self, scores: pl.DataFrame, names: list[str]) -> dict[str, np.ndarray]:
        ordered = scores.select("uid", "metric_key", *names).sort("uid", "metric_key")
        require(
            ordered.select("uid", "metric_key").equals(self.ids), "different candidates or duplicate scores"
        )
        return {k: self.rr(ordered[k].to_numpy()) for k in names}

    def rr(self, score: np.ndarray) -> np.ndarray:
        require(score.shape == self.truth.shape and np.isfinite(score).all(), "missing or invalid score")
        return np.nan_to_num(grouped_rr(self.starts, self.truth, score, keys=self.keys), nan=0.0)


def paired(
    families: np.ndarray,
    cells: Mapping[str, np.ndarray],
    rr: Mapping[str, np.ndarray],
    contrasts: list[tuple[str, str]],
    draws: int = 4096,
    *,
    interactions: tuple[tuple[str, str, str, str], ...] = (),
) -> dict:
    """One family draw across all arms and cells. Re-normalize each component before mixing."""
    names = list(rr)
    values = np.column_stack(list(rr.values()))
    require(np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1, "invalid RR")
    _, groups = np.unique(families, return_inverse=True)
    n = int(groups.max() + 1)
    require(len(groups) == len(values), "different result and family rosters")
    rng = np.random.default_rng(20261211)
    # Reuse the same multiplicities for duplicates and every contrast.
    counts = rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    metrics = {}
    for key, mask in cells.items():
        by_family = np.zeros((n, len(names) + 1))
        np.add.at(by_family, groups[mask], np.c_[values[mask], np.ones(mask.sum())])
        sums = np.vstack([by_family.sum(axis=0), counts @ by_family])
        require((sums[:, -1] > 0).all(), f"empty bootstrap cell {key}")
        metrics[key] = sums[:, :-1] / sums[:, -1:]
    for suffix, cell in [("exact", "c3"), ("v13cond", "v13_C3")]:
        metrics[suffix] = 0.85 * metrics["v13_C1C2"] + 0.15 * metrics[cell]
    if "arm_a_members" in metrics:
        metrics["arm_a_sensitivity"] = 0.85 * metrics["arm_a_members"] + 0.15 * metrics["arm_a_masked"]
    result = {
        "n_families": n,
        "counts": {k: int(v.sum()) for k, v in cells.items()},
        "scores": {},
        "contrasts": {},
    }
    for k, x in metrics.items():
        result["scores"][k] = dict(zip(names, x[0].tolist(), strict=True))
    tests = {f"{a} - {b}": [(a, b)] for a, b in contrasts}
    for a, b, c, d in interactions:
        tests[f"({a} - {b}) - ({c} - {d})"] = [(a, b), (d, c)]
    for label, pairs in tests.items():
        result["contrasts"][label] = {}
        for k, x in metrics.items():
            dx = sum(x[:, names.index(a)] - x[:, names.index(b)] for a, b in pairs)
            rec = {"delta": float(dx[0]), "ci95": np.quantile(dx[1:], [0.025, 0.975]).tolist()}
            if k == "exact":
                tail = 0.025 / len(tests)
                rec["simultaneous95"] = np.quantile(dx[1:], [tail, 1 - tail]).tolist()
            result["contrasts"][label][k] = rec
    return result
