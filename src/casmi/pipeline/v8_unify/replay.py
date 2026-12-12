"""Exact literal v7-fix issuance replay, archived engine/plugin loading, and paired evaluation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from casmi import fusion
from casmi.absent import slotfill
from casmi.specworld.data import check_unsealed
from casmi.v8_unify import assert_no_forbidden_features

KEYS = ("qid", "ik14")
COMP_REL = Path("tmp/kaggle_v8_composition_20261128")
V7A_REL = Path("tmp/kaggle_v8_20261128/v7fix-slotfill-append")
SLOT_WEIGHTS_REL = Path("kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json")
REGISTRY_REL = Path("tmp/issued_cell_panel_20261129/owners.parquet")
BOARD_WEIGHTS_REL = Path("tmp/kaggle_v8_20261128/board_query_weights.parquet")
DISJOINT_RR_REL = Path("tmp/stage2_v6_20261127/control/rr-w1-disjoint-shelf.parquet")
NP500_TRUTH_REL = Path("bench/np-series/input-v1/answers.parquet")
NP500_SHELF_QUERIES_REL = Path("tmp/ranker_union_20261128/incumbent-plus/np500-shelf/queries.parquet")

# Standard SwapGuard caps (docs/lead.md)
SWAPGUARD_PERM_CAP = 0.100
SWAPGUARD_RHO_CAP = 0.250


@dataclass(frozen=True)
class EnginePlugin:
    """Drop-in score parquet specification for external or upcoming engines.

    Any upcoming engine (``Forward-TTA``, ``IonizeBayes``, ``Forward-v5``, ``SpecDuel``)
    exposes a parquet keyed uniquely on ``(qid, ik14)`` with one or more numeric score columns.
    """

    name: str
    paths: tuple[Path, ...]
    column_map: dict[str, str]
    higher_is_better: bool = True
    is_pure_physics: bool = True
    dedupe_strategy: str = "first"  # "first" (ordered priority across paths) or "max"
    replace_existing: bool = False  # False = coalesce new values over existing; True = overwrite column


@dataclass
class UnifiedPanel:
    """Exact v7-fix slot table bound to pre-writer s2, formulas, owners, and attached engines."""

    name: str
    slots: pl.DataFrame          # One row per v7-fix slot_fill row (listed + written)
    owners: pl.DataFrame         # One row per query (qid, family, truth_key, cls, ...)
    base_issued: pl.DataFrame    # Archived exact v7-fix base issued lists (qid, smiles: list[str])
    key_map: dict[str, str] = field(default_factory=dict)  # smiles -> metric_key cache
    attached_engines: tuple[str, ...] = ()


def resolve_metric_keys(
    smiles: Sequence[str],
    cache: dict[str, str] | None = None,
    *,
    workers: int = 1,
) -> dict[str, str]:
    """Resolve unique SMILES -> metric_key using persistent casmi.cache when available."""
    out = {} if cache is None else cache
    missing = sorted({s for s in smiles if s and s not in out})
    if not missing:
        return out
    try:
        from casmi.eval.candidates import metric_keys as cached_metric_keys

        table = cached_metric_keys(missing, workers)
        for sm, key in table.select("smiles", "key").iter_rows():
            out[sm] = key or ""
    except Exception:
        from casmi.chem import metric_key as _metric_key_single

        for sm in missing:
            out[sm] = _metric_key_single(sm) or ""
    return out


def issue_top25_from_scores(
    slots: pl.DataFrame,
    scores: np.ndarray,
    key_map: dict[str, str] | None = None,
    *,
    k: int = 25,
    head_limit: int = 60,
    workers: int = 1,
    active_qids: Sequence[int] | None = None,
    upstream_processed_qids: Sequence[int] | None = None,
) -> tuple[pl.DataFrame, dict[str, str]]:
    """Exact literal top-k distinct metric_key issuance from per-row final scores.

    Matches v7-fix's ``top_answers`` deterministic tiebreak: ``(score DESC, ik14 ASC)``
    with first-seen distinct ``metric_key`` deduplication up to ``k`` items.
    Sanitizes IEEE ``NaN`` to ``null`` before descending sort (Polars sorts ``NaN``
    above ``+inf`` otherwise) and escalates ``head_limit`` if duplicate keys leave < k items.

    When ``upstream_processed_qids`` is supplied, ONLY queries proven to have entered and
    completed upstream Stage-B processing are emitted with an empty ``[]`` SMILES list when
    they have 0 valid nominees; any active query absent from ``upstream_processed_qids`` is
    NEVER padded (preserving upstream-dropped queries so fail-closed publishers reject them!).
    """
    if len(scores) != slots.height:
        raise ValueError(f"scores length {len(scores)} != slots height {slots.height}")
    arr = np.asarray(scores, dtype=np.float64)
    km_out: dict[str, str] = {} if key_map is None else key_map
    picked_map: dict[int, list[str]] = {}
    if slots.height > 0:
        scored = slots.select("qid", "ik14", "smiles").with_columns(
            pl.Series("__score", arr).fill_nan(None)
        )
        sorted_all = scored.sort(["qid", "__score", "ik14"], descending=[False, True, False], nulls_last=True)

        def _pick_from_head(sub: pl.DataFrame, km: dict[str, str]) -> tuple[dict[int, list[str]], dict[str, str]]:
            km = resolve_metric_keys(sub["smiles"].to_list(), km, workers=workers)
            local_map: dict[int, list[str]] = {}
            for (qid,), grp in sub.group_by("qid", maintain_order=True):
                seen: set[str] = set()
                picked: list[str] = []
                for sm in grp["smiles"].to_list():
                    if not sm:
                        continue
                    mk = km.get(sm, "")
                    if not mk or mk in seen:
                        continue
                    seen.add(mk)
                    picked.append(sm)
                    if len(picked) == k:
                        break
                local_map[int(qid)] = picked
            return local_map, km

        head = sorted_all.group_by("qid", maintain_order=True).head(head_limit)
        picked_map, km_out = _pick_from_head(head, km_out)
        # Escalate any query that got < k distinct keys while having > head_limit rows
        q_counts = dict(sorted_all.group_by("qid").len().iter_rows())
        short_qids = [q for q, lst in picked_map.items() if len(lst) < k and q_counts.get(q, 0) > head_limit]
        if short_qids:
            more = sorted_all.filter(pl.col("qid").is_in(short_qids))
            extra_map, km_out = _pick_from_head(more, km_out)
            picked_map.update(extra_map)
    if upstream_processed_qids is not None:
        up_set = {int(q) for q in upstream_processed_qids}
        pad_targets = (
            [int(aq) for aq in active_qids if int(aq) in up_set]
            if active_qids is not None
            else sorted(up_set)
        )
        for pq in pad_targets:
            picked_map.setdefault(pq, [])
    elif active_qids is not None:
        for aq in active_qids:
            picked_map.setdefault(int(aq), [])
    qids_out = sorted(picked_map.keys())
    lists_out = [picked_map[q] for q in qids_out]
    return (
        pl.DataFrame(
            {"qid": qids_out, "smiles": lists_out},
            schema={"qid": pl.Int64, "smiles": pl.List(pl.String)},
        ),
        km_out,
    )


def eval_issued_rr(
    issued: pl.DataFrame,
    owners: pl.DataFrame,
    key_map: dict[str, str] | None = None,
    *,
    k: int = 25,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, str]]:
    """Compute exact per-owner issued RR@k and 1-based rank (0 = miss) from literal SMILES lists."""
    all_smiles = [s for row in issued["smiles"].to_list() for s in row if s]
    key_map = resolve_metric_keys(all_smiles, key_map, workers=workers)
    joined = owners.select("qid", "truth_key").join(
        issued.with_columns(pl.col("qid").cast(pl.Int64)),
        on="qid",
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    rr = np.zeros(joined.height, dtype=np.float64)
    ranks = np.zeros(joined.height, dtype=np.int32)
    for idx, (tk, sm_list) in enumerate(joined.select("truth_key", "smiles").iter_rows()):
        if not sm_list or not tk:
            continue
        seen: list[str] = []
        seen_set: set[str] = set()
        for sm in sm_list:
            if not sm:
                continue
            mk = key_map.get(sm, "")
            if mk and mk not in seen_set:
                seen_set.add(mk)
                seen.append(mk)
                if len(seen) == k:
                    break
        if tk in seen_set:
            pos = seen.index(tk) + 1
            ranks[idx] = pos
            rr[idx] = 1.0 / pos
    return rr, ranks, key_map


def replay_v7fix_baseline(slots: pl.DataFrame, weights_path: Path) -> np.ndarray:
    """Run exact v7-fix deployed ``slotfill.serve`` on a slot_fill table and return final score vector."""
    w = slotfill.Weights.load(check_unsealed(weights_path))
    out = slotfill.serve(slots, w)
    # Restore original row order of `slots` via (qid, ik14)
    ordered = slots.select(*KEYS).join(
        out.select(*KEYS, "slot_fill"), on=list(KEYS), how="left", validate="1:1", maintain_order="left"
    )
    return ordered["slot_fill"].to_numpy()


def within_formula_reorder_slots(
    slots: pl.DataFrame,
    within_scores: np.ndarray,
    *,
    rank_cols: Sequence[str] = ("release", "s"),
    member_only: bool = False,
    group: Sequence[str] = ("qid", "formula"),
) -> pl.DataFrame:
    """Replace v7-fix's ``z(s2) + 2*z(c2_q)`` within each ``group`` of listed rows.

    Preserves the exact multiset of ``rank_cols`` values (and therefore exact slot positions!)
    within every ``group`` (default ``("qid", "formula")``; or ``("qid",)`` for cross-formula
    member reordering) on listed rows (or listed member rows if ``member_only``), handing those
    values out in descending order of ``within_scores``. Written rows (and hypotheses when
    ``member_only=True``) keep their exact ``release`` and ``s`` values unchanged.
    """
    if len(within_scores) != slots.height:
        raise ValueError("within_scores length mismatch")
    mask = (~slots["written"]).to_numpy()
    if member_only:
        mask = mask & slots["member"].to_numpy()
    grp = list(group)
    sel_cols = list(dict.fromkeys(["qid", "ik14", "formula", *grp, *rank_cols]))
    sub = slots.filter(pl.Series(mask)).select(*sel_cols).with_columns(
        pl.Series("__wscore", np.asarray(within_scores, dtype=np.float64)[mask])
    )
    if sub.is_empty():
        return slots
    re = fusion.reordered(sub, list(rank_cols), ["__wscore"] * len(rank_cols), group=grp)
    updates = []
    for col in rank_cols:
        arr = slots[col].to_numpy().astype(np.float64, copy=True)
        arr[mask] = re[col].to_numpy()
        updates.append(pl.Series(col, arr))
    return slots.with_columns(updates)


def apply_plugins(
    slots: pl.DataFrame,
    plugins: Sequence[EnginePlugin],
) -> tuple[pl.DataFrame, list[str]]:
    """Attach external score parquets safely onto a slot table by ``(qid, ik14)``.

    Enforces:
      - ``check_unsealed`` on every path (never touches H2),
      - strict zero ``pc_sids`` on every plugin file,
      - unique ``(qid, ik14)`` keys per plugin,
      - left-join preserving exact ``slots`` row order and height.
    """
    df = slots
    attached: list[str] = []
    base_keys = slots.select(KEYS)
    for plugin in plugins:
        frames: list[pl.DataFrame] = []
        for prio, raw_path in enumerate(plugin.paths):
            p = check_unsealed(Path(raw_path))
            if not p.is_file():
                continue
            lf = pl.scan_parquet(p)
            schema_cols = lf.collect_schema().names()
            assert_no_forbidden_features(schema_cols, context=f"plugin:{plugin.name}:{p.name}")
            wanted_pairs: list[tuple[str, str]] = []
            seen_dst: set[str] = set()
            for src_col, dst_col in plugin.column_map.items():
                if src_col in schema_cols and dst_col not in seen_dst:
                    wanted_pairs.append((src_col, dst_col))
                    seen_dst.add(dst_col)
            if not wanted_pairs or "qid" not in schema_cols or "ik14" not in schema_cols:
                continue
            sign = 1.0 if plugin.higher_is_better else -1.0
            part = (
                lf.select(
                    pl.col("qid").cast(pl.Int64),
                    pl.col("ik14").cast(pl.String),
                    *[(pl.col(s).cast(pl.Float64).fill_nan(None) * sign).alias(d) for s, d in wanted_pairs],
                )
                .join(base_keys.lazy(), on=list(KEYS), how="semi")
                .with_columns(pl.lit(prio).alias("__prio"))
                .collect()
            )
            frames.append(part)
        if not frames:
            continue
        merged = pl.concat(frames, how="diagonal_relaxed")
        value_cols = [c for c in merged.columns if c not in (*KEYS, "__prio")]
        if plugin.dedupe_strategy == "max":
            merged = merged.group_by(list(KEYS)).agg([pl.col(c).max() for c in value_cols])
        else:
            # Per-column priority-ordered coalesce (first non-null in priority order wins!)
            merged = (
                merged.sort("__prio", maintain_order=True)
                .group_by(list(KEYS))
                .agg([pl.col(c).drop_nulls().first().alias(c) for c in value_cols])
            )
        overlap = [c for c in value_cols if c in df.columns]
        if overlap and plugin.replace_existing:
            df = df.drop(overlap)
            df = df.join(merged, on=list(KEYS), how="left", validate="1:1", maintain_order="left")
        elif overlap:
            renamed = merged.rename({c: f"__new_{c}" for c in overlap})
            df = df.join(renamed, on=list(KEYS), how="left", validate="1:1", maintain_order="left")
            df = df.with_columns(
                [pl.coalesce([pl.col(f"__new_{c}"), pl.col(c)]).alias(c) for c in overlap]
            ).drop([f"__new_{c}" for c in overlap])
        else:
            df = df.join(merged, on=list(KEYS), how="left", validate="1:1", maintain_order="left")
        attached.append(plugin.name)
    return df, attached


def default_archived_plugins(data: Path, panel: str) -> list[EnginePlugin]:
    """Return all already-archived zero-leakage engine score parquets for W1, H1, or NP500."""
    comp = data / COMP_REL
    if panel == "w1":
        return [
            EnginePlugin(
                name="e2e_v10_2",
                paths=(data / "tmp/e2e_v10_2_20261127/eval/w1.parquet",),
                column_map={
                    "score": "e2e_score",
                    "ll_weighted": "e2e_ll",
                    "r_iso": "e2e_r_iso",
                    "p_absent": "e2e_p_absent",
                    "score_norag": "e2e_norag",
                },
            ),
            EnginePlugin(
                name="treecross_v7b",
                paths=tuple(comp / f"w1-features/lane-{n}/treecross_rag.parquet" for n in range(7)),
                column_map={
                    "treecross_rag": "tc_rag",
                    "tc_norag": "tc_norag",
                    "tc_bi": "tc_bi",
                },
            ),
            EnginePlugin(
                name="forward_v4_0",
                paths=(data / "tmp/codex_fwd_cascade_20261127/held-scores/w1.parquet",),
                column_map={
                    "forward_v3_ll": "fwd40_ll",
                    "mean_explained": "fwd40_expl",
                    "scan_count": "n_scans",
                },
            ),
            EnginePlugin(
                name="forward_v4_4",
                paths=(data / "tmp/codex_fwd_v44_exact_dag_20261127/held-scores/w1.parquet",),
                column_map={"forward_v3_ll": "fwd44_ll", "mean_explained": "fwd44_expl"},
            ),
            EnginePlugin(
                name="forward_v4_5",
                paths=(data / "tmp/codex_fwd_v45_hybrid_dag_20261127/held-scores/w1.parquet",),
                column_map={"forward_v3_ll": "fwd45_ll", "mean_explained": "fwd45_expl"},
            ),
            EnginePlugin(
                name="writer_v5",
                paths=(data / "tmp/writer_analog_20261124/eval/analog_v5_24k/panels/analog_mixed/w1_all_q.parquet",),
                column_map={"q": "w5_q"},
                is_pure_physics=False,
            ),
        ]
    if panel == "h1":
        return [
            EnginePlugin(
                name="e2e_v10_2",
                paths=(
                    comp / "readers/h1/k128-parity/score/e2e_v10_2.parquet",
                    data / "tmp/e2e_v10_2_20261127/eval/h1-k128.parquet",
                ),
                column_map={
                    "e2e_v10_2": "e2e_score",
                    "score": "e2e_score",
                    "e2e_norag": "e2e_norag",
                    "score_norag": "e2e_norag",
                    "e2e_p_absent": "e2e_p_absent",
                    "p_absent": "e2e_p_absent",
                },
            ),
            EnginePlugin(
                name="treecross_v7b",
                paths=(
                    comp / "readers/h1/k128-parity/score/treecross_rag.parquet",
                    data / "tmp/gemini_20261125/frontier_v7b/tc_v7b_view/gate/h1_k128.parquet",
                ),
                column_map={
                    "treecross_rag": "tc_rag",
                    "tc_rag_score": "tc_rag",
                    "tc_score": "tc_rag",
                    "tc_norag": "tc_norag",
                    "tc_bi": "tc_bi",
                },
            ),
            EnginePlugin(
                name="forward_v4_0",
                paths=(data / "tmp/codex_fwd_cascade_20261127/held-scores/h1-k128.parquet",),
                column_map={
                    "forward_v3_ll": "fwd40_ll",
                    "mean_explained": "fwd40_expl",
                    "scan_count": "n_scans",
                },
            ),
            EnginePlugin(
                name="forward_v4_0_absent",
                paths=(data / "tmp/lead/unexp_absent_20261127/absent_h1-k128.parquet",),
                column_map={
                    "unmatched_sum": "fwd40_unm_sum",
                    "unmatched_max": "fwd40_unm_max",
                },
            ),
            EnginePlugin(
                name="forward_v4_4",
                paths=(data / "tmp/codex_fwd_v44_exact_dag_20261127/held-scores/h1-k128.parquet",),
                column_map={"forward_v3_ll": "fwd44_ll", "mean_explained": "fwd44_expl"},
            ),
            EnginePlugin(
                name="forward_v4_5",
                paths=(data / "tmp/codex_fwd_v45_hybrid_dag_20261127/held-scores/h1-k128.parquet",),
                column_map={"forward_v3_ll": "fwd45_ll", "mean_explained": "fwd45_expl"},
            ),
            EnginePlugin(
                name="writer_v5",
                paths=(data / "tmp/writer_analog_20261124/eval/analog_v5_24k/panels/analog_mixed/h1.parquet",),
                column_map={"writer_canon": "w5_q", "writer_pmi": "w5_pmi", "writer_prior": "w5_prior"},
                is_pure_physics=False,
            ),
        ]
    if panel == "np500":
        return [
            EnginePlugin(
                name="e2e_v10_2",
                paths=(
                    data / "tmp/e2e_v10_2_20261127/eval/np500-k128.parquet",
                    data / "tmp/e2e_v10_2_20261127/eval/np500-table-k64.parquet",
                ),
                column_map={
                    "score": "e2e_score",
                    "ll_weighted": "e2e_ll",
                    "r_iso": "e2e_r_iso",
                    "p_absent": "e2e_p_absent",
                    "score_norag": "e2e_norag",
                },
            ),
            EnginePlugin(
                name="treecross_v7b",
                paths=(data / "tmp/gemini_20261125/frontier_v7b/tc_v7b_view/gate/np500_table_k64.parquet",),
                column_map={"treecross_rag": "tc_rag", "tc_rag_score": "tc_rag", "tc_score": "tc_rag", "tc_norag": "tc_norag", "tc_bi": "tc_bi"},
            ),
            EnginePlugin(
                name="forward_v4_0",
                paths=(
                    data / "tmp/codex_fwd_cascade_20261127/held-scores/np500-k128.parquet",
                    data / "tmp/codex_fwd_cascade_20261127/held-scores/np500-table.parquet",
                ),
                column_map={
                    "forward_v3_ll": "fwd40_ll",
                    "mean_explained": "fwd40_expl",
                    "scan_count": "n_scans",
                },
            ),
            EnginePlugin(
                name="forward_v4_0_absent",
                paths=(
                    data / "tmp/lead/unexp_absent_20261127/absent_np500-k128.parquet",
                    data / "tmp/lead/unexp_absent_20261127/absent_np500-table.parquet",
                ),
                column_map={
                    "unmatched_sum": "fwd40_unm_sum",
                    "unmatched_max": "fwd40_unm_max",
                },
            ),
            EnginePlugin(
                name="forward_v4_4",
                paths=(
                    data / "tmp/codex_fwd_v44_exact_dag_20261127/held-scores/np500-k128.parquet",
                    data / "tmp/codex_fwd_v44_exact_dag_20261127/held-scores/np500-table.parquet",
                ),
                column_map={"forward_v3_ll": "fwd44_ll", "mean_explained": "fwd44_expl"},
            ),
            EnginePlugin(
                name="forward_v4_5",
                paths=(
                    data / "tmp/codex_fwd_v45_hybrid_dag_20261127/held-scores/np500-k128.parquet",
                    data / "tmp/codex_fwd_v45_hybrid_dag_20261127/held-scores/np500-table.parquet",
                ),
                column_map={"forward_v3_ll": "fwd45_ll", "mean_explained": "fwd45_expl"},
            ),
            EnginePlugin(
                name="writer_v5",
                paths=(data / "tmp/writer_analog_20261124/eval/analog_v5_24k/panels/analog_mixed/np500_db.parquet",),
                column_map={"writer_canon": "w5_q", "writer_pmi": "w5_pmi", "writer_prior": "w5_prior"},
                is_pure_physics=False,
            ),
        ]
    raise ValueError(f"unknown panel {panel!r}")


def _attach_served_formula_and_s2(
    slots: pl.DataFrame,
    listed_meta: pl.DataFrame,
    served_formulas: pl.DataFrame,
) -> pl.DataFrame:
    """Attach pre-writer ``s2`` and candidate ``formula`` onto every slot row."""
    joined = (
        slots.join(
            listed_meta.select("qid", "ik14", "formula", "s2"),
            on=list(KEYS),
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        .join(
            served_formulas.select("qid", served_formula="formula"),
            on="qid",
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .with_columns(
            formula=pl.when("written").then("served_formula").otherwise("formula"),
            pmi=pl.col("q") - pl.col("prior"),
            hyp=~pl.col("member") | pl.col("written"),
        )
    )
    if joined["formula"].null_count():
        raise ValueError(f"missing formula on {joined['formula'].null_count()} slot rows")
    if joined.filter(~pl.col("written"))["s2"].null_count():
        raise ValueError("missing pre-writer s2 on listed slot rows")
    return joined


def load_w1_held_panel(
    data: Path,
    *,
    extra_plugins: Sequence[EnginePlugin] = (),
    include_archived_plugins: bool = True,
) -> UnifiedPanel:
    """Load all 7 W1 lanes on the held-fold ``v7fix_oof`` parent with exact owners and weights."""
    comp = data / COMP_REL
    slot_parts, owner_parts, issued_parts = [], [], []
    registry = pl.read_parquet(check_unsealed(data / REGISTRY_REL)).filter(panel="W1").select(
        pl.col("qid").cast(pl.Int64), "truth_key", "pc_true", "catalogue_true",
    )
    disj_qids = pl.read_parquet(check_unsealed(data / DISJOINT_RR_REL), columns=["qid"]).with_columns(
        pl.col("qid").cast(pl.Int64), is_disjoint=pl.lit(True)
    )
    bw = pl.read_parquet(check_unsealed(data / BOARD_WEIGHTS_REL)).with_columns(pl.col("qid").cast(pl.Int64))
    bw_cols = [c for c in bw.columns if c != "qid" and c not in ("family", "cls")]

    for lane in range(7):
        work = comp / f"w1-refit-v2/writer-cpu/factorial/work/lane{lane}-v7fix_oof-actual"
        known = comp / f"w1-refit-v2/writer-cpu/issued/lane{lane}-v7fix_oof"
        raw = pl.read_parquet(check_unsealed(work / "slot_fill.parquet")).with_columns(
            pl.col("qid").cast(pl.Int64), lane=pl.lit(lane, pl.Int8)
        )
        assert_no_forbidden_features(raw.columns, context=f"w1-lane-{lane}-slot_fill")
        ctl = pl.read_parquet(check_unsealed(comp / f"w1-refit-v2/control-lane-{lane}.parquet")).with_columns(
            pl.col("qid").cast(pl.Int64)
        ).rename({"stage2_score": "s2"})
        s2_meta = pl.read_parquet(
            check_unsealed(comp / f"w1-comparator-v2/lane-{lane}/stage2.parquet"),
            columns=["qid", "ik14", "formula", "mono", "in_library"],
        ).with_columns(pl.col("qid").cast(pl.Int64))
        listed_meta = s2_meta.join(ctl, on=list(KEYS), how="inner", validate="1:1")
        flags = pl.read_parquet(check_unsealed(work / "flags.parquet"), columns=["qid", "formula"]).with_columns(
            pl.col("qid").cast(pl.Int64)
        )
        raw = _attach_served_formula_and_s2(raw, listed_meta, flags)
        raw = raw.join(
            s2_meta.select("qid", "ik14", "mono", "in_library"),
            on=list(KEYS),
            how="left",
            validate="1:1",
            maintain_order="left",
        ).with_columns(pl.col("in_library").fill_null(False))
        slot_parts.append(raw)

        rr = pl.read_parquet(check_unsealed(known / "rr.parquet")).with_columns(
            pl.col("qid").cast(pl.Int64), lane=pl.lit(lane, pl.Int8)
        )
        owner_parts.append(rr)
        iss = (
            pl.read_parquet(check_unsealed(known / "issued.parquet"), columns=["qid", "pos", "smiles"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .sort("qid", "pos")
            .group_by("qid", maintain_order=True)
            .agg("smiles")
        )
        issued_parts.append(iss)

    owners = (
        pl.concat(owner_parts)
        .rename({"rank": "archive_rank", "rr": "archive_rr"})
        .join(registry, on="qid", how="left", validate="1:1")
        .join(disj_qids, on="qid", how="left", validate="1:1")
        .join(bw.select("qid", *bw_cols), on="qid", how="left", validate="1:1")
        .with_columns(pl.col("is_disjoint").fill_null(False))
        .sort("qid")
    )
    # Keep only slots belonging to evaluated owners (prevents orphan qids receiving NaN OOF scores)
    slots = pl.concat(slot_parts).join(owners.select("qid"), on="qid", how="semi")
    base_issued = pl.concat(issued_parts).sort("qid")

    plugins: list[EnginePlugin] = []
    if include_archived_plugins:
        plugins.extend(default_archived_plugins(data, "w1"))
    plugins.extend(extra_plugins)
    slots, attached = apply_plugins(slots, plugins)
    assert_no_forbidden_features(slots.columns, context="w1-unified-slots")
    return UnifiedPanel("w1", slots, owners, base_issued, attached_engines=tuple(attached))


def load_h1_panel(
    data: Path,
    *,
    extra_plugins: Sequence[EnginePlugin] = (),
    include_archived_plugins: bool = True,
) -> UnifiedPanel:
    """Load exact H1 (154q) v7-fix slot table, pre-writer s2, owners, and archived physics tapes."""
    base = data / V7A_REL / "h1"
    plan = json.loads(check_unsealed(base / "plan.json").read_text())
    slots = pl.read_parquet(check_unsealed(base / "scores/base-slots.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    assert_no_forbidden_features(slots.columns, context="h1-base-slots")
    ranked_path = check_unsealed(Path(plan["ranked"]))
    ranked = pl.scan_parquet(ranked_path).with_columns(pl.col("qid").cast(pl.Int64))
    served_formulas = (
        ranked.group_by("qid")
        .agg(pl.col("formula").sort_by("score", "ik14", descending=[True, False]).first())
        .collect()
    )
    listed_keys = slots.filter(~pl.col("written")).select(KEYS).lazy()
    listed_meta = (
        ranked.select("qid", "ik14", "formula", s2="score")
        .join(listed_keys, on=list(KEYS), how="semi")
        .collect(engine="streaming")
    )
    slots = _attach_served_formula_and_s2(slots, listed_meta, served_formulas)
    # Attach mass (neutral precursor mass from formula/query) & direct-library flag (0 on H1)
    slots = slots.with_columns(in_library=pl.lit(False))

    registry = pl.read_parquet(check_unsealed(data / REGISTRY_REL))
    owners = (
        registry.filter(panel="H1")
        .select(
            pl.col("qid").cast(pl.Int64),
            "family",
            "cls",
            "truth_key",
            "pc_true",
            "catalogue_true",
            archive_rank="rank",
            archive_rr="issued_rr",
        )
        .sort("qid")
    )
    base_issued = pl.read_parquet(check_unsealed(base / "scores/base-issued.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    ).sort("qid")

    plugins: list[EnginePlugin] = []
    if include_archived_plugins:
        plugins.extend(default_archived_plugins(data, "h1"))
    plugins.extend(extra_plugins)
    slots, attached = apply_plugins(slots, plugins)
    assert_no_forbidden_features(slots.columns, context="h1-unified-slots")
    return UnifiedPanel("h1", slots, owners, base_issued, attached_engines=tuple(attached))


def load_np500_panel(
    data: Path,
    *,
    extra_plugins: Sequence[EnginePlugin] = (),
    include_archived_plugins: bool = True,
) -> UnifiedPanel:
    """Load exact NP500-right (500q) v7-fix slot table, pre-writer s2, owners, and archived tapes."""
    base = data / V7A_REL / "np500-right"
    plan = json.loads(check_unsealed(base / "plan.json").read_text())
    slots = pl.read_parquet(check_unsealed(base / "scores/base-slots.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    )
    assert_no_forbidden_features(slots.columns, context="np500-base-slots")
    ranked_path = check_unsealed(Path(plan["ranked"]))
    ranked = pl.scan_parquet(ranked_path).with_columns(pl.col("qid").cast(pl.Int64))
    served_formulas = (
        ranked.group_by("qid")
        .agg(pl.col("formula").sort_by("score", "ik14", descending=[True, False]).first())
        .collect()
    )
    listed_keys = slots.filter(~pl.col("written")).select(KEYS).lazy()
    listed_meta = (
        ranked.select("qid", "ik14", "formula", s2="score")
        .join(listed_keys, on=list(KEYS), how="semi")
        .collect(engine="streaming")
    )
    slots = _attach_served_formula_and_s2(slots, listed_meta, served_formulas)
    # Zero corpus-membership shortcut on NP500 (consistent with H1 and Kaggle serving)
    slots = slots.with_columns(in_library=pl.lit(False))

    blind_q = pl.read_parquet(check_unsealed(data / V7A_REL / "np500-blind/right/queries.parquet")).select(
        pl.col("qid").cast(pl.Int64), "molecule_id"
    )
    truth = pl.read_parquet(check_unsealed(data / NP500_TRUTH_REL), columns=["molecule_id", "key"]).rename(
        {"key": "truth_key"}
    )
    families = pl.read_parquet(
        check_unsealed(data / NP500_SHELF_QUERIES_REL), columns=["qid", "truth_key", "family"]
    ).with_columns(pl.col("qid").cast(pl.Int64))
    owners = (
        blind_q.join(truth, on="molecule_id", validate="1:1")
        .join(families, on=["qid", "truth_key"], validate="1:1")
        .with_columns(cls=pl.lit("C2"))
        .sort("qid")
    )
    base_issued = pl.read_parquet(check_unsealed(base / "scores/base-issued.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    ).sort("qid")

    plugins: list[EnginePlugin] = []
    if include_archived_plugins:
        plugins.extend(default_archived_plugins(data, "np500"))
    plugins.extend(extra_plugins)
    slots, attached = apply_plugins(slots, plugins)
    assert_no_forbidden_features(slots.columns, context="np500-unified-slots")
    return UnifiedPanel("np500", slots, owners, base_issued, attached_engines=tuple(attached))


def paired_family_bootstrap(
    base_rr: np.ndarray,
    arm_rr: np.ndarray,
    families: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    draws: int = 5000,
    seed: int = 0,
) -> dict[str, float | int | list[float]]:
    """Paired 95% family-cluster bootstrap for weighted or unweighted MRR deltas."""
    base_rr = np.asarray(base_rr, dtype=np.float64)
    arm_rr = np.asarray(arm_rr, dtype=np.float64)
    if len(base_rr) == 0:
        return {"queries": 0, "families": 0, "base": float("nan"), "arm": float("nan"), "delta": float("nan"), "ci95": [float("nan"), float("nan")]}
    w = np.ones(len(base_rr), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    w_sum = float(w.sum())
    if w_sum <= 0:
        raise ValueError("total weight must be positive")
    base_mean = float(np.dot(w, base_rr) / w_sum)
    arm_mean = float(np.dot(w, arm_rr) / w_sum)
    delta = arm_mean - base_mean

    _, codes = np.unique(families, return_inverse=True)
    n_fam = int(codes.max()) + 1
    fam_w = np.bincount(codes, weights=w, minlength=n_fam)
    fam_d = np.bincount(codes, weights=w * (arm_rr - base_rr), minlength=n_fam)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_fam, size=(draws, n_fam))
    boot_d = fam_d[idx].sum(axis=1) / np.maximum(fam_w[idx].sum(axis=1), 1e-30)
    lo, hi = np.quantile(boot_d, [0.025, 0.975]).tolist()
    diff = arm_rr - base_rr
    return {
        "queries": int(len(base_rr)),
        "families": n_fam,
        "base": base_mean,
        "arm": arm_mean,
        "delta": delta,
        "ci95": [float(lo), float(hi)],
        "rescues": int((diff > 0).sum()),
        "harms": int((diff < 0).sum()),
        "head_lost": int(((base_rr == 1.0) & (arm_rr < 1.0)).sum()),
        "head_gained": int(((base_rr < 1.0) & (arm_rr == 1.0)).sum()),
    }


def load_swapguard_tables(
    data: Path,
    *,
    extra_right_plugins: Sequence[EnginePlugin] = (),
    extra_perm_plugins: Sequence[EnginePlugin] = (),
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Load exact NP500 fixed-table right & perm panels (24,787 rows, 500 queries) for SwapGuard.

    Every pure-physics engine (E2E v10.2, TreeCross-v7b, Forward-v4.0/4.4/4.5, bilat_log /
    unmatched_sum) has 100% coverage on both right and perm tables.
    """
    diag = data / "tmp/stage2_v6_20261127/diagnostics"
    queries = pl.read_parquet(check_unsealed(diag / "np500-table-queries.parquet")).with_columns(
        pl.col("qid").cast(pl.Int64)
    ).sort("qid")

    def _build(tag: str, tc_name: str, extra: Sequence[EnginePlugin]) -> pl.DataFrame:
        base = (
            pl.read_parquet(check_unsealed(diag / f"{tag}.parquet"), columns=["qid", "ik14", "key", "is_true"])
            .with_columns(pl.col("qid").cast(pl.Int64))
            .sort("qid", "ik14")
        )
        plugins = [
            EnginePlugin(
                "e2e_v10_2",
                (data / f"tmp/e2e_v10_2_20261127/eval/{tag}-k64.parquet",),
                {"score": "e2e_score", "ll_weighted": "e2e_ll", "r_iso": "e2e_r_iso"},
            ),
            EnginePlugin(
                "treecross_v7b",
                (data / f"tmp/gemini_20261125/frontier_v7b/tc_v7b_view/gate/{tc_name}",),
                {"treecross_rag": "tc_rag", "tc_rag_score": "tc_rag", "tc_score": "tc_rag", "tc_norag": "tc_norag", "tc_bi": "tc_bi"},
            ),
            EnginePlugin(
                "forward_v4_0",
                (data / f"tmp/codex_fwd_cascade_20261127/held-scores/{tag}.parquet",),
                {"forward_v3_ll": "fwd40_ll", "mean_explained": "fwd40_expl"},
            ),
            EnginePlugin(
                "forward_v4_0_absent",
                (data / f"tmp/lead/unexp_absent_20261127/absent_{tag}.parquet",),
                {"unmatched_sum": "fwd40_unm_sum", "unmatched_max": "fwd40_unm_max"},
            ),
            EnginePlugin(
                "forward_v4_4",
                (data / f"tmp/codex_fwd_v44_exact_dag_20261127/held-scores/{tag}.parquet",),
                {"forward_v3_ll": "fwd44_ll", "mean_explained": "fwd44_expl"},
            ),
            EnginePlugin(
                "forward_v4_5",
                (data / f"tmp/codex_fwd_v45_hybrid_dag_20261127/held-scores/{tag}.parquet",),
                {"forward_v3_ll": "fwd45_ll", "mean_explained": "fwd45_expl"},
            ),
            *extra,
        ]
        out, _ = apply_plugins(base, plugins)
        assert_no_forbidden_features(out.columns, context=f"swapguard-{tag}")
        return out

    right = _build("np500-table", "np500_table_k64.parquet", extra_right_plugins)
    perm = _build("np500-table_perm", "np500_table_perm_k64.parquet", extra_perm_plugins)
    return right, perm, queries


def evaluate_swapguard(
    right_rows: pl.DataFrame,
    perm_rows: pl.DataFrame,
    queries: pl.DataFrame,
    right_scores: np.ndarray,
    perm_scores: np.ndarray,
) -> dict[str, float | bool]:
    """Evaluate strict pure-physics SwapGuard on NP500-table right vs perm."""
    from scripts.compset_align.read import _rhos
    from scripts.frontier_autopsy.ranking import Layout

    right_rr = Layout.from_rows(right_rows, queries).rr(right_scores)
    perm_rr = Layout.from_rows(perm_rows, queries).rr(perm_scores)
    right_df = right_rows.select("qid", "ik14", "key").with_columns(score=pl.Series(right_scores))
    perm_df = perm_rows.select("qid", "ik14", "key").with_columns(score=pl.Series(perm_scores))
    rho = _rhos(right_df, perm_df, ("score",), queries)[0]["score"]["median_rho"]
    right_mrr = float(right_rr.mean())
    perm_mrr = float(perm_rr.mean())
    passed = bool(perm_mrr <= SWAPGUARD_PERM_CAP and rho is not None and float(rho) <= SWAPGUARD_RHO_CAP)
    return {
        "right_mrr": right_mrr,
        "perm_mrr": perm_mrr,
        "median_rho": float(rho) if rho is not None else float("nan"),
        "perm_cap": SWAPGUARD_PERM_CAP,
        "rho_cap": SWAPGUARD_RHO_CAP,
        "passed": passed,
    }
