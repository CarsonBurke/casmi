"""Recover v13 Arm1 and Arm2 arrays from pinned W1 inputs, keeping labels outside the model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi.absent import slotfill
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.v8_unify.decision import centered_residual_within_group, load_bundle
from casmi.v8_unify.replay import EnginePlugin, apply_plugins
from scripts.discovery import historical_exposure_decision as hist
from scripts.discovery import incumbent_terms, incumbent_transfer
from scripts.discovery.historical_exposure_stats import ROOT, SHA

KEYS = ["qid", "ik14"]
REFIT = "ada1226292058969e388c1e245c1050f19bc685137531123e13c225a36d46aef"
PINS = {
    "e2e_v10_2_20261127/eval/w1": "7fa2e0b9997b0261c4779f26d76a16a9307a7e21ccefc889e903fee9fe66bd3b",
    "codex_fwd_v45_hybrid_dag_20261127/held-scores/w1": "0276da8cc299b4c23efbc23777995bf7160ed290cabb4f123415ace23e823e3b",
    "v8_release_20261129/export/forward_tta/v45/w1": "5d9188cc527a2c6f1639cc3078ef074fb3a4e309f8d8cdfe7c13b76485c855d9",
    "e2e_tta_20261129/export/treecross_tta/w1": "d43871784ac283b1d61085b3ef68382a55f88ae5577c5264f679147b4dae4e7b",
    "v11_unify_20261203/caches/e2ev2_w1_k96": "edb56eefacf676ae8052c364163d32c14b33a2ef31cc64de26787f86e824a7b1",
    "v11_unify_20261203/caches/tcv3_w1_k96": "394a6f7e1def68710b43cf2235cd6ccaca8b2b8bf2a430e5ee0f4bcffc0a7429",
    "v12_grand_20261204/e2ev2_stepped/e2ev2_step_w1_k96": "95e884c75c073ac8483d72eb77610416bbf7da56932f888a50934ea126f5a089",
    "v12_engines_20261203/fwd5_lce_w1_k96": "19edb4bfa9f0cd02c5eb7929e81fe5cb76a1accaf5047cb83bab5d9131419326",
    "forward_v6_20261204/eval_scores_v6b/fwd6_lce_w1_k96": "e4b3c26b99c00e134c2269b92743b19e8699b87bd2e4a0ec98aa4df3a50041cf",
    **{
        f"kaggle_v8_composition_20261128/w1-features/lane-{lane}/treecross_rag": pin
        for lane, pin in enumerate(
            (
                "fcf06a926aca7d94e40855b4e00305974ce94c712ec9c89065216738c9afb708",
                "347f0e87290e7b54d38d2eed3e1830bddb304934bf96a801022b291524982aab",
                "dd8802aa1ccffcc67a62ce974c38de47e5c99a20a021497632fd658a006c8262",
                "0696ca773eeaeb2f657d6ea3ce57fcda7f585418cb2158729e453a0ae84ea50f",
                "6fb6f531da4b075d99c4ee8b4a6bb6d33264aed1e2320de0c41f024bd88be4c1",
                "e9ab221c108a7214e62ebaae8badd30e663d1034b658673cfde5b64f8574083d",
                "859a5c6ad12e14fd4a37337cd60b7e9333d52f3b301f7dbe969c32631ebbf94f",
            )
        )
    },
}


def load_panel():
    p = pl.read_parquet(
        checked(ROOT / "ledger.parquet", SHA),
        columns=[
            "qid",
            "uid",
            "truth_key",
            "v13_raw_window",
            "merged_family",
            "masked_c3",
            "pool",
        ],
    ).sort("qid")
    audit = pl.read_parquet(checked(Path("data/tmp/decision_refit_20261211/audit.parquet"), REFIT))
    p = p.join(
        audit,
        on=["qid", "uid", "merged_family", "masked_c3", "pool"],
        how="left",
        maintain_order="left",
        validate="1:1",
    )
    require(
        p.height == 845
        and p["initial_odds"].is_finite().all()
        and not p["initial_odds"].null_count()
        and p["merged_family"].n_unique() == 581,
        "changed held control",
    )
    return p


def _engines(keys):
    def path(tag):
        return checked(Path("data/tmp", tag + ".parquet"), PINS[tag])

    plugins = [
        EnginePlugin("e2e", (path("e2e_v10_2_20261127/eval/w1"),), {"score": "e2e_score"}),
        EnginePlugin(
            "tc", tuple(path(k) for k in PINS if k.endswith("treecross_rag")), {"treecross_rag": "tc_rag"}
        ),
        EnginePlugin(
            "v45", (path("codex_fwd_v45_hybrid_dag_20261127/held-scores/w1"),), {"forward_v3_ll": "fwd45_ll"}
        ),
        EnginePlugin(
            "v45tta",
            (path("v8_release_20261129/export/forward_tta/v45/w1"),),
            {"fwd45_tta_ll": "fwd45_tta_ll", "fwd45_stock_ll": "fwd45_stock_ll"},
        ),
        EnginePlugin(
            "tctta",
            (path("e2e_tta_20261129/export/treecross_tta/w1"),),
            {"tc_rag": "tc_tta_rag", "tc_rag_stock": "tc_tta_stock"},
        ),
        EnginePlugin(
            "e2ev2", (path("v11_unify_20261203/caches/e2ev2_w1_k96"),), {"e2e_v2_score": "e2e_v2_score"}
        ),
        EnginePlugin(
            "tcv3",
            (path("v11_unify_20261203/caches/tcv3_w1_k96"),),
            {"tc_v3_norag": "tc_v3_norag", "tc_v3_rag": "tc_v3_rag"},
        ),
        EnginePlugin(
            "step",
            (path("v12_grand_20261204/e2ev2_stepped/e2ev2_step_w1_k96"),),
            {"e2e_v2_score": "step"},
            dedupe_strategy="max",
        ),
        EnginePlugin(
            "fwd5",
            (path("v12_engines_20261203/fwd5_lce_w1_k96"),),
            {"fwd5_lce_bilat": "fwd5_lce_bilat", "fwd5_stock_bilat": "fwd5_stock_bilat"},
            dedupe_strategy="max",
        ),
        EnginePlugin(
            "fwd6",
            (path("forward_v6_20261204/eval_scores_v6b/fwd6_lce_w1_k96"),),
            {"fwd5_lce_bilat": "fwd6_lce_bilat", "fwd5_stock_bilat": "fwd6_stock_bilat"},
            dedupe_strategy="max",
        ),
        EnginePlugin(
            "e2etta",
            (checked(Path("data/tmp/e2e_tta_20261129/export/e2e_tta/w1.parquet"), incumbent_terms.E2E),),
            {"score_fast": "e2e_tta_score", "score_stock": "e2e_tta_stock", "e2e_p_absent": "e2e_p_absent"},
        ),
    ]
    scores, attached = apply_plugins(keys, plugins)
    require(len(attached) == len(plugins), "incomplete W1 reader tape")
    return scores.with_columns(
        e2e_v2_score=pl.when(pl.col("step").is_finite())
        .then(pl.col("step"))
        .otherwise(pl.col("e2e_v2_score"))
    ).drop("step")


def offers(ids):
    # Union64 is decided before masking the raw precursor window. Restrict the
    # reader joins to its keys and never transfer owner-side labels to the model.
    wanted = pl.Series(ids, dtype=pl.Int64).implode()
    archive = incumbent_transfer
    parts = []
    for lane, (raw_sha, ctl_sha) in enumerate(zip(archive.LANES, incumbent_terms.CONTROL, strict=True)):
        raw = checked(archive.SLOTS / f"lane{lane}-v7fix_oof-actual/slot_fill.parquet", raw_sha)
        ctl = checked(archive.SLOTS.parents[2] / f"control-lane-{lane}.parquet", ctl_sha)
        slots = pl.scan_parquet(raw).filter(pl.col("qid").is_in(wanted)).drop("smiles")
        stage = pl.scan_parquet(ctl).filter(pl.col("qid").is_in(wanted)).select(*KEYS, s2="stage2_score")
        parts.append(slots.join(stage, on=KEYS, how="left", validate="1:1").collect())
    stage = pl.concat(parts)
    listed = stage.filter(~pl.col("written")).select(*KEYS, "s2", "release")
    require(listed["s2"].null_count() == 0, "missing held scores")
    keys = (
        pl.concat(
            [
                listed.sort(["qid", col, "ik14"], descending=[False, True, False], nulls_last=True)
                .group_by("qid", maintain_order=True)
                .head(64)
                .select(*KEYS)
                for col in ("s2", "release")
            ]
        )
        .unique()
        .sort(KEYS)
    )
    path = checked(archive.ROOT / "v13_slates.parquet", archive.SLATES)
    saved = (
        pl.scan_parquet(path)
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(wanted))
        .select(*KEYS, "formula", "written", "member", "mk", "score")
        .collect()
    )
    base = saved.drop("score", "mk").join(
        stage, on=[*KEYS, "written", "member"], how="left", maintain_order="left", validate="1:1"
    )
    require(
        base.height == 421417
        and base["release"].null_count() == 0
        and saved["mk"].n_unique() > 0
        and not saved.select(pl.struct("qid", "mk").is_duplicated().any()).item(),
        "different raw-window offers",
    )
    # The before-Arm1 gate reads these same two columns in _attach_served_formula_and_s2.
    # SlotFill's own later computation of PMI is too late for the gate.
    base = base.with_columns(pmi=pl.col("q") - pl.col("prior"), hyp=~pl.col("member") | pl.col("written"))
    return base.join(_engines(keys), on=KEYS, how="left", maintain_order="left", validate="1:1"), saved


def explain_level(mod, m, sf, arm1, h1):
    """Resolve every contribution to the pre-clip hypothesis level, before projecting onto logits."""
    frame = slotfill.features(mod.select(*slotfill.RAW, "s2", "__p_phys_q").with_row_index("idx"))
    h = frame.filter("hyp")
    x = slotfill.design(h, sf.names)
    values = x * np.asarray(sf.coef)[None, :]
    phys = centered_residual_within_group(h, "__p_phys_q", ref_col="s2", group=("qid",), clip_val=3.5)
    extra = np.column_stack(
        [
            arm1.hyp_f0_extra * x[:, sf.names.index("f0_gap")],
            arm1.hyp_f0_rank_extra * x[:, sf.names.index("f0_rank")],
            np.where(h["written"].to_numpy(), 0, arm1.hyp_phys_weight * phys),
        ]
    )
    values = np.column_stack([values, extra])
    names = [*sf.names, "extra_f0_gap", "extra_f0_rank", "extra_physics"]
    rows = h["idx"].to_numpy()
    error = np.max(np.abs(values.sum(1) - m[rows]))
    require(error < 1e-9, f"unexplained hypothesis weight {error}")
    inverse = np.full(mod.height, -1, dtype=np.int64)
    inverse[rows] = np.arange(len(rows))
    ok = h1 >= 0
    require((inverse[h1[ok]] >= 0).all(), "leader outside hypothesis rows")
    leaders = np.zeros((len(h1), len(names)))
    leaders[ok] = values[inverse[h1[ok]]]
    weights = [*sf.coef, arm1.hyp_f0_extra, arm1.hyp_f0_rank_extra, arm1.hyp_phys_weight]
    return dict(zip(names, weights, strict=True)), leaders, float(error)


def replay(panel):
    bundle = load_bundle(hist.bound(hist.HEAD))
    arm1 = bundle.arm1_within_formula
    arm2 = bundle.arm2_cross_channel
    sf = slotfill.Weights.load(hist.bound(hist.SLOTS))
    ids = panel["qid"].to_numpy()
    stage, saved = offers(ids)
    mod, sc1, m, _ = arm1.apply_to_slots(stage, sf)
    del stage
    arr = arm2._extract_channel_arrays(
        mod,
        sc1,
        m,
        arm2.pi_feature_names,
        anchor_col=arm2.anchor_col,
        use_post_slotfill_h1_rel=arm2.use_post_slotfill_h1_rel,
        top_k_sd=arm2.top_k_sd,
        member_gap_col=arm2.member_gap_col,
        e2e_only_p_absent=arm2.e2e_only_p_absent,
    )
    row = np.searchsorted(ids, arr["qid"])
    require(np.array_equal(ids[row], arr["qid"]), "foreign query")
    leaders = np.full((len(ids), 2), -1, dtype=np.int64)
    first = np.flatnonzero(arr["rank_ch"] == 1)
    leaders[row[first], arr["hyp"][first].astype(int)] = first
    coefficients, values, err = explain_level(mod, m, sf, arm1, leaders[:, 1])
    return arm2, mod, saved, arr, row, coefficients, values, err
