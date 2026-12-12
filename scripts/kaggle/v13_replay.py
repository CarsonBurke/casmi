"""Opt-in corrected v13 archive reader for the H1 and NP500 D1 comparisons.

Use panel("h1") or panel("np500") with the 37902 bundle, and forward5=True
with its parent. Historical D1 replay and the live GPU code are separate.
No fit, model execution, key computation or archive mutation occurs here.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.specworld.data import check_unsealed

POLICY = "v13-d1-tc-tta-v1"
TAPES = {
    "h1": ("f96c2425d4eb11858c116b328026f2eeca8c4db3180649316c27eadd46839de9", 154, 9310),
    "np500": ("128db591111f9d0cfefce780c104c1f86798677e3b1d57275fe5d309f8cf3cc0", 500, 3784),
}
TREECROSS = {"tc_rag": "tc_tta_rag", "tc_rag_stock": "tc_tta_stock"}
REQUIRED = (
    "tc_rag",
    "tc_v3_norag",
    "e2e_score",
    "e2e_tta_score",
    "e2e_tta_stock",
    "e2e_v2_score",
    "e2e_p_absent",
    "fwd45_ll",
    "fwd45_tta_ll",
    "fwd45_stock_ll",
    "fwd6_lce_bilat",
    "fwd6_stock_bilat",
)
FWD5 = ("fwd5_lce_bilat", "fwd5_stock_bilat")
KEYS = ["qid", "ik14"]


def require_scores(slots, names):
    """A partial archive may have nulls but never silently lose an entire engine."""
    for name in names:
        require(name in slots.columns, f"missing score {name}")
        require(slots.schema[name].is_float() and slots[name].is_finite().any(), f"no finite {name}")


def attach_treecross(slots: pl.DataFrame, path: Path) -> pl.DataFrame:
    """Attach exactly two values per observed key within the production top-64 union."""
    from casmi.v8_unify.serve_engines import select_top64_union

    source = pl.scan_parquet(check_unsealed(path))
    schema = source.collect_schema()
    for name in (*KEYS, *TREECROSS):
        require(name in schema, f"TreeCross export lacks {name}")
    require(schema["qid"].is_integer() and schema["ik14"] == pl.String, "invalid TreeCross keys")
    require(all(schema[c].is_float() for c in TREECROSS), "invalid TreeCross score type")
    require(set(TREECROSS.values()).isdisjoint(slots.columns), "ambiguous TreeCross overlay")
    tape = source.select(
        pl.col("qid").cast(pl.Int64),
        "ik14",
        *(pl.col(src).cast(pl.Float64).alias(dst) for src, dst in TREECROSS.items()),
    ).collect()
    require(tape.height > 0 and not any(tape.null_count().row(0)), "empty or null TreeCross export")
    require(not tape.select(KEYS).is_duplicated().any(), "duplicate TreeCross key")
    require(all(tape[c].is_finite().all() for c in TREECROSS.values()), "nonfinite TreeCross export")
    union = select_top64_union(slots, k=64)
    observed = tape.join(union, on=KEYS, how="semi")
    require(len(observed) > 0, "TreeCross has no observed union rows")
    return slots.join(observed, on=KEYS, how="left", validate="1:1", maintain_order="left")


def panel(name: str, *, forward5: bool = False):
    """Read a corrected historical comparison using the original offers and all owners."""
    require(name in TAPES, "expected H1 or NP500")
    from scripts.kaggle import refit_v13_ko as d1
    from scripts.v13_gate.fit_eval_v13_v8contract_cleanlib import _attach_fwd_lce_col

    digest, n, matched = TAPES[name]
    p = d1.panel(name)
    require(len(p.owners) == n and p.owners["qid"].n_unique() == n, "owner drift")
    require(set(p.owners["qid"]) == set(p.slots["qid"]), "missing or foreign slot owner")
    raw = p.slots
    require(
        not any(c.startswith(("fwd5", "fwd_v5", "fwd_v13_family")) for c in raw.columns),
        "unexpected precombined Forward or stale v5",
    )
    if forward5:
        raw = _attach_fwd_lce_col(raw, d1.V12_CACHE / f"fwd5_lce_{name}.parquet", dst_prefix="fwd5")
        raw = d1._mask_scores_to_union64(raw, list(FWD5))
        require_scores(raw, FWD5)
    require_scores(raw, REQUIRED)
    path = d1.DATA / f"tmp/e2e_tta_20261129/export/treecross_tta/{name}-k128.parquet"
    slots = attach_treecross(raw, checked(path, digest))
    for score in TREECROSS.values():
        require(slots[score].is_finite().sum() == matched, f"coverage drift in {score}")
    return replace(p, slots=slots, attached_engines=(*p.attached_engines, "tc_tta"))


def support_signature(owner, finite):
    """All engines tied for a query's highest coverage are exempt from alignment."""
    counts = np.zeros((owner.max() + 1, finite.shape[1]), np.int64)
    np.add.at(counts, owner, finite)
    winners = counts == counts.max(axis=1, keepdims=True)
    return winners @ (1 << np.arange(finite.shape[1]))


def score_by_owner(module, slots, bundle, sf):
    """Compute owner-local scores in batches without changing the packaged scorer.

    The packaged reader selects the first maximum-coverage engine as a
    reference and exempts *all* engines tied with it. Owners with exactly
    the same tied winners keep those same winners when pooled. Preserve
    original row order and return (scores, number of distinct batches).
    Supply the matching frozen reader module and weights for each version.
    """
    physics = bundle.pure_physics
    require(len(slots) > 0 and not slots["qid"].null_count(), "missing owner")
    require(
        tuple(physics.engine_cols)
        == ("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd_v13_family"),
        "unexpected v13 engines",
    )
    require(
        physics.align_partial_coverage
        and not bundle.arm1_within_formula.score_written_hyp_phys
        and not bundle.arm1_within_formula.cross_formula_member,
        "unexpected v13 scoring policy",
    )
    module.validate_required_physics_engines(slots, physics)
    _, owner = np.unique(slots["qid"].to_numpy(), return_inverse=True)
    # Coverage is the same for the within-formula and query-level scores.
    # Both calls in Arm1 use listed rows only, including listed hypotheses.
    effective = module.add_bilat_forward_column(slots, group=["qid"])
    finite = np.isfinite(effective.select(*physics.engine_cols).to_numpy())
    finite[slots["written"].to_numpy()] = False
    del effective
    groups = support_signature(owner, finite)
    unique = np.unique(groups)
    result = np.empty(len(slots))
    for value in unique:
        mask = groups[owner] == value
        result[mask] = module.score_bundle(slots.filter(pl.Series(mask)), bundle, sf, arm="arm2")[0]
    require(np.isfinite(result).all(), "nonfinite isolated score")
    return result, len(unique)
