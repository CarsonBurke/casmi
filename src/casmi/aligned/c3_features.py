"""Shared exact-key C3 draw statistics for archival and live requests."""

from __future__ import annotations

import polars as pl

KEY = ["qid", "key"]
PROMPT = ["qid", "formula_order"]
ORDER = ["qid", "formula_order", "seq_logp", "draw_idx"]
DESCENDING = [False, False, True, False]


def draw_mass(draws: pl.DataFrame, group: list[str]) -> pl.DataFrame:
    """Exact-key empirical mass within a query or a formula prompt, before filtering copies."""
    return (
        draws.group_by(*group, "key").len(name="n_draws")
        .with_columns(share=pl.col("n_draws") / pl.col("n_draws").sum().over(group))
        .with_columns(entropy=-((pl.col("share") * pl.col("share").log()).sum().over(group)))
    )


def feature_table(
    draws: pl.DataFrame,
    posterior: pl.DataFrame,
    request: pl.DataFrame,
    incumbent: pl.DataFrame,
) -> pl.DataFrame:
    # Highest-scoring draw in the earliest available formula is the frozen policy's key representative.
    # Distinct draws, including repeated spellings and incumbent copies, determine empirical mass.
    keyed = draws.filter(pl.col("key").str.len_chars() == 14)
    keyed = (
        keyed.rename({"q": "seq_logp"})
        .join(posterior, on=PROMPT, how="left", validate="m:1")
        .with_columns(
            seq_logp_mean=pl.col("seq_logp") / pl.col("tokens_to_eos"),
            formula_logp=pl.col("formula_posterior").log(),
        )
        .with_columns(joint_logp=pl.col("formula_logp") + pl.col("seq_logp"))
    )
    if not keyed["formula_posterior"].is_between(0.0, 1.0, closed="right").fill_null(False).all():
        raise ValueError("missing or invalid signed posterior for a generated formula")
    reps = (
        keyed.sort(ORDER, descending=DESCENDING)
        .with_columns(joint_logp=pl.col("joint_logp").max().over(KEY))
        .unique(KEY, maintain_order=True)
        .join(incumbent, on=KEY, how="anti", maintain_order="left")
    )
    query_mass = draw_mass(keyed, ["qid"]).rename({
        "n_draws": "draw_count", "share": "draw_share", "entropy": "draw_entropy",
    })
    formula_mass = draw_mass(keyed, PROMPT).select(
        *PROMPT, "key", formula_draw_share=pl.col("share"), formula_draw_entropy=pl.col("entropy"),
    )
    return (
        reps.join(query_mass, on=KEY, validate="1:1", maintain_order="left")
        .join(formula_mass, on=[*PROMPT, "key"], validate="1:1", maintain_order="left")
        .join(request.select("qid", "p_absent"), on="qid", validate="m:1", maintain_order="left")
    )
