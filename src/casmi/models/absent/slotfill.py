"""Serve-time slot fill: refill the release's hypothesis slots in the order of a fitted linear score.

The release (.510) answers each query with an ordered list of rows. A row is a database **member** (a listed W1
candidate in PubChem, COCONUT or LOTUS) or a **hypothesis** (a listed edit product or other non-member, or one of
c2's inserted writes). Slot fill keeps which positions hold a member and which a hypothesis. It reorders only the
hypotheses among their own positions, by `score`: a fixed linear function of within-query evidence. Most of the
weight sits on scorers that did not propose the row: the forward model F0 and the series-held-out writer A′.

The weights come from `casmi.absent.place fit`, the gate model (`casmi.gate.model`) fitted on every bench-v3 dev
query. Its hypothesis logit is `theta_w . (x - wmu) / wsd` plus a per-query term, so within a query the order is
`coef . x` with `coef = theta_w / wsd`. That is all serving needs.

Input: one row per row of a query's released list (`RAW`):

    qid        the query
    release    the release's order, higher first (the answers table's score)
    written    an inserted c2 write
    member     a listed row in PubChem, COCONUT or LOTUS (False on writes)
    generated  a listed row that W1's generator made (an edit product; False on writes)
    s          W1's score fused with c2's q at weight 2 within formula (listed rows; null on writes)
    q          c2's teacher-forced log-likelihood under the row's formula (null where c2 did not read the row)
    prior      the same under the formula alone (null where not read)
    sampled    a write's log summed probability over its sampled spellings (null on listed rows)
    w_rank     a write's place by `sampled` among the query's written structures, from 1 (null on listed rows)
    f0         F0's log-likelihood summed over every acquisition of the query (null if one is unscored)
    a          A′'s teacher-forced log-likelihood (null where not read)

Missing evidence is part of the input. A feature that cannot be computed enters as 0, beside its `*_missing`
flag, as in the fit. Serving must leave a value null exactly where the fit's data had it null. On bench v3 that
means c2's prior and A′ on listed rows of the served formula (the formula of W1's first row) and on writes, and
null elsewhere.

    python -m casmi.absent.slotfill RAW.parquet WEIGHTS.json OUT.parquet
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

RAW = {"qid": pl.Int64, "release": pl.Float64, "written": pl.Boolean, "member": pl.Boolean, "generated": pl.Boolean,
       "s": pl.Float64, "q": pl.Float64, "prior": pl.Float64, "sampled": pl.Float64, "w_rank": pl.Float64,
       "f0": pl.Float64, "a": pl.Float64}


def _tied_keys(raw: pl.DataFrame, tied: pl.Expr, workers: int) -> pl.Series:
    """Resolve exact keys only where the earlier sort columns tie."""
    from casmi.eval.candidates import metric_keys

    keys = raw["ik14"]
    ties = raw.select(tied.fill_null(False)).to_series()
    if not ties.any():
        return keys
    smiles = raw["smiles"].filter(ties)
    table = metric_keys(smiles.to_list(), workers)
    if table["key"].null_count():
        raise ValueError("a tied slot-fill drawing has no metric key")
    resolved = pl.DataFrame({"smiles": smiles}).join(
        table, on="smiles", validate="m:1", maintain_order="left")["key"]
    if resolved.null_count():
        raise ValueError("a tied slot-fill drawing is missing its metric key")
    return keys.scatter(np.flatnonzero(ties.to_numpy()), resolved)


def features(raw: pl.DataFrame, *, tie_keys: pl.Series | None = None) -> pl.DataFrame:
    """`raw` (`RAW` and any other columns) sorted by query and release order, with `rank` (1-based place in the
    release), `hyp` and every hypothesis feature. Gaps are to the query's best row with that score, of any kind;
    ranks are logs of the 1-based rank among the query's rows with that score."""
    missing = set(RAW) - set(raw.columns)
    if missing:
        raise ValueError(f"slot fill input lacks {sorted(missing)}")
    e = raw.with_columns([pl.col(c).cast(t, strict=False) for c, t in RAW.items()])
    e = e.with_columns([pl.col(c).fill_nan(None) for c, t in RAW.items() if t == pl.Float64])
    e = e.with_columns(pmi=pl.col("q") - pl.col("prior"))
    tiebreak = ["__metric_key", "ik14"] if tie_keys is not None else []
    if tie_keys is not None:
        e = e.with_columns(tie_keys.alias("__metric_key"))
    e = e.sort("qid", "release", *tiebreak, descending=[False, True, *([False] * len(tiebreak))],
               maintain_order=True).with_columns(rank=pl.int_range(1, pl.len() + 1).over("qid"))

    def gap(c: str) -> pl.Expr:
        return pl.col(c) - pl.col(c).max().over("qid")

    def rank(c: str) -> pl.Expr:
        return pl.col(c).rank("min", descending=True).over("qid").cast(pl.Float64).log()

    listed = ~pl.col("written")
    result = e.with_columns(
        hyp=~pl.col("member") | pl.col("written"),
        is_write=pl.col("written").cast(pl.Float64), generated=pl.col("generated").cast(pl.Float64),
        q_gap=gap("q"), pmi_gap=gap("pmi"), f0_gap=gap("f0"), a_gap=gap("a"), f0_rank=rank("f0"), a_rank=rank("a"),
        sampled_gap=pl.when(pl.col("written")).then(pl.col("sampled") - pl.col("sampled").max().over("qid")),
        log_w_rank=pl.when(pl.col("written")).then(pl.col("w_rank").log()),
        s_gap=pl.when(listed).then(pl.col("s") - pl.col("s").filter(listed).max().over("qid")),
        log_rank_w1=pl.when(listed).then(pl.col("rank").cast(pl.Float64).log()),
        f0_missing=pl.col("f0").is_null().cast(pl.Float64), a_missing=pl.col("a").is_null().cast(pl.Float64),
        pmi_missing=pl.col("pmi").is_null().cast(pl.Float64),
    )
    return result.drop("__metric_key") if tiebreak else result


def design(frame: pl.DataFrame, names: tuple[str, ...]) -> np.ndarray:
    """The feature matrix the fit sees: a missing or non-finite value is 0."""
    return frame.select([pl.col(c).cast(pl.Float64).fill_nan(None).fill_null(0.0) for c in names]).to_numpy()


@dataclass(frozen=True)
class Weights:
    """A fitted slot-fill scorer: `coef` over the raw features `names` (`coef = theta_w / wsd`), with the fit's own
    standardisation kept so that the two forms can be checked against each other."""

    variant: str
    names: tuple[str, ...]
    coef: tuple[float, ...]
    theta_w: tuple[float, ...]
    wmu: tuple[float, ...]
    wsd: tuple[float, ...]
    l2: float
    provenance: dict

    @classmethod
    def of(cls, variant: str, names: tuple[str, ...], theta_w: np.ndarray, wmu: np.ndarray, wsd: np.ndarray,
           l2: float, provenance: dict) -> Weights:
        coef = theta_w / np.where(wsd > 0, wsd, 1.0)
        return cls(variant, tuple(names), *(tuple(map(float, v)) for v in (coef, theta_w, wmu, wsd)), float(l2),
                   provenance)

    @classmethod
    def load(cls, path: Path) -> Weights:
        d = json.loads(Path(path).read_text())
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n")


# The writer stage's arguments the features depend on (the shortlist, the fusion, and what is written and inserted)
STAGE = ("weight", "top", "draws", "insert", "bias")


def check_stage(w: Weights, arguments: dict) -> None:
    """Raise unless a writer release's `arguments` are the stage `w` was fitted under (`provenance["stage"]`)."""
    fitted = (w.provenance or {}).get("stage")
    if fitted is None or any(k not in fitted for k in STAGE):
        raise ValueError(f"the {w.variant} weights do not record the stage they were fitted under; refit them")
    differs = {k: (arguments.get(k), fitted[k]) for k in STAGE if arguments.get(k) is None or float(arguments[k]) != float(fitted[k])}
    if differs:
        raise ValueError(f"the release's stage differs from the slot fill's fit (release, fit): {differs}")


def score(frame: pl.DataFrame, w: Weights) -> np.ndarray:
    """The hypothesis score of every row of `features(...)` (meaningful on hypothesis rows only)."""
    return design(frame, w.names) @ np.asarray(w.coef)


def refill(qid: np.ndarray, release: np.ndarray, hyp: np.ndarray, m: np.ndarray, *,
           tie_keys: pl.Series | None = None) -> np.ndarray:
    """Refill each query's hypothesis positions by score descending, release descending, then metric key ascending.
    Missing scores sort last and ties without a supplied key keep their input order.
    Member rows and the set of values the hypotheses hold are unchanged."""
    h = pl.DataFrame({"i": np.flatnonzero(hyp), "qid": qid[hyp], "release": release[hyp],
                      "m": m[hyp]}).with_columns(pl.col("release", "m").fill_nan(None))
    tie = []
    if tie_keys is not None:
        h = h.with_columns(tie_keys.filter(pl.Series(hyp)).alias("key"))
        tie = ["key"]
    slots = h.sort("qid", "release", *tie, descending=[False, True, *([False] * len(tie))],
                   nulls_last=True, maintain_order=True)
    order = h.sort("qid", "m", "release", *tie, descending=[False, True, True, *([False] * len(tie))],
                   nulls_last=True, maintain_order=True)
    if not slots["qid"].equals(order["qid"]):
        raise AssertionError("refill: queries out of step")
    out = release.copy()
    out[order["i"].to_numpy()] = slots["release"].to_numpy()
    return out


def serve(raw: pl.DataFrame, w: Weights, *, metric_ties: bool = False, workers: int = 1) -> pl.DataFrame:
    """`raw` in release order with `slot_fill`, the new order (higher first; the release's values, permuted
    among each query's hypothesis rows), and the hypothesis score `m`.
    Use the supplied `metric_key` column to break ties after release score.
    With `metric_ties`, resolve keys from the drawings where needed if the column is absent.
    Evidence ranks retain the minimum-rank definition used by the fitted weights.
    """
    keys = raw.get_column("metric_key", default=None)
    if metric_ties and keys is None:
        release = pl.col("release").cast(pl.Float64, strict=False).fill_nan(None)
        keys = _tied_keys(raw, release.is_not_null() & (pl.len().over("qid", release) > 1), workers)
    f = features(raw, tie_keys=keys if metric_ties else None)
    hyp = f["hyp"].to_numpy()
    m = np.where(hyp, score(f, w), np.nan)
    keys = f.get_column("metric_key", default=None)
    if metric_ties and keys is None:
        tied = pl.col("hyp") & (pl.col("hyp").sum().over("qid", "release", "_hyp_score") > 1)
        keys = _tied_keys(f.with_columns(_hyp_score=pl.Series(m, nan_to_null=True)), tied, workers)
    filled = refill(f["qid"].to_numpy(), f["release"].to_numpy(), hyp, m, tie_keys=keys)
    return f.with_columns(m=pl.Series(m).fill_nan(None), slot_fill=pl.Series(filled))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("raw", type=Path, help="one row per released row: the `RAW` columns")
    ap.add_argument("weights", type=Path, help="`casmi.absent.place fit`'s weights.json")
    ap.add_argument("out", type=Path, help="the input in release order with slot_fill (higher first) and m")
    args = ap.parse_args()
    serve(pl.read_parquet(args.raw), Weights.load(args.weights)).write_parquet(args.out)


if __name__ == "__main__":
    main()
