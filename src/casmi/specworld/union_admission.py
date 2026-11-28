"""Check fold and producer roles before packing union-ranker examples."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import polars as pl

BASE_PRODUCERS = frozenset({
    "legacy-stage1", "substructure-v7", "c3-engines", "e2e-v10.2", "physics-v5",
    "forward-v4.0", "judge-v2", "absent-peaks", "legacy-stage2",
})


def selection_fold_for(folds: Iterable[int], held_fold: int) -> int:
    distinct = sorted(set(folds))
    if len(distinct) < 3 or held_fold not in distinct:
        raise ValueError("union ranker needs distinct fit, selection and out-of-fold roles")
    return distinct[(distinct.index(held_fold) + 1) % len(distinct)]


def admit_union_fold(
    roster: pl.DataFrame,
    issued: Mapping[str, pl.DataFrame],
    exposures: Mapping[str, pl.DataFrame],
    *,
    held_fold: int | None,
    selection_fold: int | None = None,
    required: frozenset[str] = BASE_PRODUCERS,
) -> None:
    """Validate producer roles for one outer ranker fold.

    The V4 roster has one qid per example and columns fold, group and family.
    Each producer issues (qid, checkpoint, swap_qid) on the whole roster,
    including queries with zero offers. A null swap_qid marks a query without
    an admitted physical partner. Exposure tables name a checkpoint's
    complete trained ancestry by (checkpoint, group, family). In a nested
    arm, reserve the outer holdout and plateau roles across every producer.
    A final producer-crossfit arm uses an independent bound plateau roster and
    supplies held_fold=None.
    """
    identities = ("group", "family")
    roles = roster.select("qid", "fold", *identities)
    if roles.is_empty() or roles.null_count().row(0) != (0,) * roles.width or roles["qid"].n_unique() != len(roles):
        raise ValueError("invalid V4 query roster")
    for identity in identities:
        if roles.select(pl.col("fold").n_unique().over(identity).max()).item() != 1:
            raise ValueError(f"the V4 {identity} spans ranker folds")
    folds = roles["fold"].unique()
    if held_fold is None:
        if selection_fold is None or selection_fold not in folds or len(folds) < 2:
            raise ValueError("crossfit requires an independent plateau fold")
        reserved = [selection_fold]
    else:
        reserved = [held_fold, selection_fold_for(folds, held_fold)]
    held = roles.filter(pl.col("fold").is_in(reserved))
    if set(issued) != set(exposures) or not required.issubset(issued):
        raise ValueError(f"missing union producer roles: {sorted(required - issued.keys())}")

    for name, tape in issued.items():
        provenance = tape.select("qid", "checkpoint", "swap_qid")
        fit = exposures[name].select("checkpoint", *identities).unique()
        if (len(provenance) != len(roles) or provenance["qid"].n_unique() != len(roles)
                or provenance["qid"].null_count() or provenance["checkpoint"].null_count()
                or any(fit.null_count().row(0))
                or not fit["checkpoint"].is_in(provenance["checkpoint"].unique().implode()).all()
                or not provenance["checkpoint"].is_in(fit["checkpoint"].unique().implode()).all()):
            raise ValueError(f"{name}: incomplete query issuance or producer ancestry")
        served = (provenance.join(roles, on="qid", how="inner", validate="1:1")
                  .join(roles.rename({col: f"swap_{col}" for col in roles.columns}),
                        on="swap_qid", how="left", validate="m:1"))
        invalid_swap = (pl.col("swap_fold").is_null() | (pl.col("fold") != pl.col("swap_fold"))
                        | (pl.col("qid") == pl.col("swap_qid")))
        for identity in identities:
            invalid_swap |= pl.col(identity) == pl.col(f"swap_{identity}")
        if len(served) != len(roles) or served.select((pl.col("swap_qid").is_not_null() & invalid_swap).any()).item():
            raise ValueError(f"{name}: invalid fixed-slate wrong-spectrum partners")
        for identity in identities:
            if (fit[identity].is_in(held[identity].unique().implode()).any()
                    or len(served.join(fit, on=["checkpoint", identity], how="semi"))
                    or len(served.join(fit.rename({identity: f"swap_{identity}"}),
                                       on=["checkpoint", f"swap_{identity}"], how="semi"))):
                raise ValueError(f"{name}: trained ancestry overlaps held, scored, or swapped {identity}")
