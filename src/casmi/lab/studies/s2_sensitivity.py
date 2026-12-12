"""How much stage 2's headline moves when its forward inputs carry scoring jitter, and whether averaging
fits on jittered inputs (a bagged stage 2) is steadier and better.

Re-scoring one forward checkpoint changed `fwd_ll` by bf16 rounding alone (median |delta| 0.001) and the
stage-2 headline by 0.0075 (ABLATIONS.md, "Stage-2 sensitivity to its inputs"); one pair says little
about the spread. Here stage 2 (`casmi.rank.fit_oof`, as `casmi.rank --rerank`) is fitted `--fits` times;
fit 0 on the inputs as they are, fit k on the forward columns plus jitter drawn from the observed
re-scoring differences (`--jitter-from A B`: two score tables of the same checkpoint), independently per
column and fit. Reported: each fit's headline, their spread, and the headline of the fits' mean score
(per candidate, out of fold, as is and with truths cleared).

A bag can be split across processes: `--only K...` fits just those, consuming the same RNG index
draws as a full run. Realized jitter also depends on the delta table's join order; each model fit binds
its realized draws and refuses partial resume if they differ. `--fits-dir` keeps each fit's out-of-fold
scores and each fit's reusable inference ensemble (`models/fitK/`), and reuses scores already there;
a last call with every fit present writes the summary and `--out`. Receipt-matching scores-only caches
are reused with missing inference artifacts reported; they never trigger an automatic refit. Older
source receipts remain incompatible: this does not migrate frozen historical caches.
The fits directory's receipt (`casmi.receipt`: every input's content, the fold map, the settings that change
a fit, the code) must match the current one, so a bag never mixes fits of different definitions; `--fits`
and `--only` only select work and may change. Folds come from `--fold-map`, else from the `--rerank` table
(`casmi.rank.ranked_folds`); `--out` carries them and a receipt, as `casmi.rank`'s does.

    python -m casmi.studies.s2_sensitivity --rerank data/eval_v2/ranked_v3_frag_hn_nosid.parquet \\
        --scores ... --jitter-from data/eval_v2/scores/fwd_v2.parquet data/eval_v2/scores/fwd_v2_pk.parquet
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import polars as pl

from casmi.data.splits import CLASS_MIX
from casmi.eval.report import NON_NP_SHARE, OBSCURITY, report, truth_popularity
from casmi.queries import read_queries
from casmi.rank import (
    KEYS,
    PARAMS,
    ROOT,
    above_stage1,
    aligned,
    contenders,
    features,
    fit_oof,
    importance,
    load_scores,
    parse_mix,
    ranked_folds,
    read_fold_map,
    read_pool,
    shortlist_view,
    stage2_shortlist,
    write_ranked,
)
from casmi.ranker_artifact import MANIFEST, RankerArtifact
from casmi.receipt import frame_digest, receipt, require

# The forward model's per-candidate scores, where re-scoring jitter enters (`comb_readout` reads its densities too).
JITTERED = ("fwd_ll", "fwd_readout", "comb_readout")


def rescoring_deltas(a: Path, b: Path) -> np.ndarray:
    """`fwd_ll` differences between two score tables of the same checkpoint, where both are scored."""
    d = (pl.read_parquet(a, columns=[*KEYS, "fwd_ll"])
         .join(pl.read_parquet(b, columns=[*KEYS, "fwd_ll"]), on=KEYS, suffix="_b")
         .select(pl.col("fwd_ll_b") - pl.col("fwd_ll")).to_series().drop_nulls().drop_nans())
    return d.to_numpy()


def headline(full: pl.DataFrame, short: np.ndarray, oof: np.ndarray, oof_non_np: np.ndarray,
             queries: pl.DataFrame, bounds: dict[str, float] | None = None) -> float:
    """Stage 2's headline on `full` (or its `shortlist_view`, with that view's `bounds`)."""
    cands = above_stage1(full, short, oof, oof_non_np, bounds)
    return report(contenders(cands, ["rank_score", "rank_score_non_np"]), queries, "rank_score", OBSCURITY)[1]


def _scores(oof: np.ndarray, non_np: np.ndarray, rows: int) -> tuple[np.ndarray, np.ndarray]:
    for name, values in (("oof", oof), ("oof_non_np", non_np)):
        if (values.shape != (rows,) or not np.issubdtype(values.dtype, np.floating)
                or not np.isfinite(values).all()):
            raise ValueError(f"invalid {name} scores: need {rows} finite floating-point values")
    return oof, non_np


def load_fit(path: Path, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Read a complete score pair; corrupt/partial scores never participate in a bag."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != {"oof", "oof_non_np"}:
                raise ValueError("expected oof and oof_non_np arrays")
            return _scores(saved["oof"], saved["oof_non_np"], rows)
    except (OSError, ValueError, EOFError, BadZipFile) as e:
        raise ValueError(f"invalid saved fit {path}: {e}") from e


def save_fit(path: Path, oof: np.ndarray, non_np: np.ndarray, rows: int) -> None:
    """Publish both validated score arrays atomically after fitting has exported its weights."""
    _scores(oof, non_np, rows)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            np.savez(file, oof=oof, oof_non_np=non_np)
            file.flush()
            os.fsync(file.fileno())
        staged.replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        staged.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval_v2/pool.parquet")
    ap.add_argument("--rerank", type=Path, required=True)
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--train-pools", nargs="*", default=["np=1", "pub=1"])
    ap.add_argument("--non-np-share", type=float, default=NON_NP_SHARE)
    ap.add_argument("--class-mix", nargs=3, default=[f"{c}={v:g}" for c, v in CLASS_MIX.items()])
    ap.add_argument("--hard-neg", type=int, default=500)
    ap.add_argument("--hard-by", default="joint_mean")
    ap.add_argument("--jitter-from", type=Path, nargs=2, required=True)
    ap.add_argument("--fits", type=int, default=8)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-map", type=Path, default=None,
                    help="(qid, fold) parquet fixing each query's fold (default: the --rerank table's split)")
    ap.add_argument("--out", type=Path, default=None, help="parquet of the fits' mean stage-2 score (qid, ik14, ...)")
    ap.add_argument("--only", type=int, nargs="+", default=None, help="fit just these (of range(--fits))")
    ap.add_argument("--fits-dir", type=Path, default=None, help="each fit's out-of-fold scores, kept and reused")
    ap.add_argument("--importance", action="store_true",
                    help="also keep each fit's feature importance (`casmi.rank.importance`) in --fits-dir")
    args = ap.parse_args()
    if args.fits < 1 or (args.only is not None and any(k not in range(args.fits) for k in args.only)):
        ap.error("--fits must be positive and --only indices must be in range(--fits)")
    t0 = time.perf_counter()

    queries = read_queries(args.queries)
    full, short = stage2_shortlist(args.pool, args.rerank, args.top)
    rows = np.flatnonzero(short)
    cands = read_pool(args.pool, rows=rows)
    for spec in args.scores:
        cands = aligned(cands, load_scores(spec, full.select(KEYS), rows))
    popularity = truth_popularity(full)
    view, view_short, bounds = shortlist_view(full, short)  # what each fit's headline reads
    pools = {p: float(w) for p, w in (s.split("=") for s in args.train_pools)}
    mix = parse_mix(args.class_mix)
    deltas = rescoring_deltas(*args.jitter_from)
    cols = [c for c in JITTERED if c in cands.columns]
    print(f"{cands.height} shortlist rows; jitter on {cols} from {len(deltas)} re-scoring deltas "
          f"(median |delta| {np.median(np.abs(deltas)):.5f}, sd {deltas.std():.5f})", flush=True)

    folds = read_fold_map(args.fold_map) if args.fold_map is not None else ranked_folds(args.rerank, args.folds)
    todo = set(range(args.fits) if args.only is None else args.only)
    made = None
    if args.fits_dir is not None or args.out is not None:
        inputs = {"pool": args.pool, "rerank": args.rerank, "queries": args.queries,
                  "scores": [s.rpartition("=")[2] for s in args.scores], "jitter_from": args.jitter_from}
        config = {**{k: v for k, v in vars(args).items()
                     if k not in ("pool", "rerank", "queries", "scores", "jitter_from", "fold_map", "fits_dir", "out",
                                  "fits", "only", "importance")},
                  "score_names": [s.rpartition("=")[0] for s in args.scores], "num_threads": PARAMS["num_threads"]}
        made = receipt(inputs, config, {"folds": folds})
    if args.fits_dir is not None:
        if not (args.fits_dir / "receipt.json").exists() and any(args.fits_dir.glob("fit*.npz")):
            raise ValueError(f"{args.fits_dir} holds fits without a receipt; fit into a new directory")
        require(args.fits_dir / "receipt.json", made)
        with (args.fits_dir / "receipt.json").open("rb") as file:
            os.fsync(file.fileno())
        directory = os.open(args.fits_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    rng = np.random.default_rng(0)
    sums, sums_non_np, heads = np.zeros(cands.height), np.zeros(cands.height), []
    for k in range(args.fits):
        # Every fit after the first draws its jitter, in order, whether fitted here or not.
        jitter = [pl.Series(rng.choice(deltas, cands.height)) for _ in cols] if k else []
        saved = None if args.fits_dir is None else args.fits_dir / f"fit{k}.npz"
        model_dir = None if args.fits_dir is None else args.fits_dir / "models" / f"fit{k}"
        if saved is not None and saved.exists():
            oof, oof_non_np = load_fit(saved, cands.height)
            if not (model_dir / MANIFEST).is_file():
                print(f"fit {k}: cached OOF reused; inference weights unavailable (no refit)", flush=True)
        elif k in todo:
            fit = cands.with_columns(pl.col(c) + j for c, j in zip(cols, jitter, strict=True)) if k else cands
            # A Polars join's delta order is not a provenance guarantee. Bind the realized draws
            # without changing their historical assignment or allowing partial retries to mix them.
            fit_made = None if made is None else {
                **made, "config": {**made["config"], "fit_index": k},
                "tables": {**made["tables"], "jitter": frame_digest(pl.DataFrame(dict(zip(cols, jitter, strict=True))))
                           if k else None}}
            artifact = None if model_dir is None else RankerArtifact(
                model_dir, fit_made, args.folds, features(fit.head(0))[1])
            oof, oof_non_np, boosters = fit_oof(fit, queries, folds=args.folds, max_neg=2000, pools=pools,
                                         non_np_share=args.non_np_share, hard_neg=args.hard_neg, hard_by=args.hard_by,
                                         popularity=popularity, class_mix=mix, fold_map=folds, artifact=artifact)
            if saved is not None:
                save_fit(saved, oof, oof_non_np, cands.height)
                if args.importance:
                    importance(boosters).write_parquet(args.fits_dir / f"fit{k}_importance.parquet")
        else:
            continue
        sums += oof
        sums_non_np += oof_non_np
        heads.append(headline(view, view_short, oof, oof_non_np, queries, bounds))
        mean = headline(view, view_short, sums / len(heads), sums_non_np / len(heads), queries, bounds)
        print(f"fit {k}{' (as is)' if not k else ''}: headline {heads[-1]:.4f}; mean of {len(heads)} fits {mean:.4f}; "
              f"{time.perf_counter() - t0:.0f} s", flush=True)

    if len(heads) < args.fits:
        print(f"{len(heads)} of {args.fits} fits present; the summary waits for the rest")
        return
    h = np.array(heads)
    print(f"single fits: mean {h.mean():.4f}, sd {h.std(ddof=1):.4f}, range {h.min():.4f}..{h.max():.4f}; "
          f"as is {h[0]:.4f}; mean of {args.fits} fits {mean:.4f}")
    if args.out is not None:
        write_ranked(above_stage1(full, short, sums / args.fits, sums_non_np / args.fits), folds, args.folds,
                     args.out, {**made, "config": {**made["config"], "fits": args.fits}})


if __name__ == "__main__":
    main()
