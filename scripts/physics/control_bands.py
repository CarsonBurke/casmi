"""Read truth/rival margins on exact held-out control drawings by origin and similarity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import morgan_cache, pack_morgan
from casmi.receipt import file_digest
from scripts.physics.read_control import KEY

ARMS = {
    "aligned": "independent_fragment",
    "sham": "independent_fragment_sham",
    "token": "independent_token_only",
}
ORIGIN = {
    "blind_catalogue": "catalogue", "oracle_seed_edit": "generated", "judge_search": "generated",
    "c2_own": "c2-written", "c5_own": "c5-written",
}


def band_read(roster_path, fit, out, arms=ARMS, molecule_reference=None):
    roster = pl.read_parquet(roster_path).sort(KEY)
    if roster.select(KEY).is_duplicated().any():
        raise ValueError("Control drawing identities must be unique")
    fp = morgan_cache()
    known = fp.found(roster["smiles"]).height
    rows = fp.rows(roster["smiles"], workers=2, chunk=16, commit_rows=256)
    idx, _, off = fp.arrays()
    bits = pack_morgan(idx, off, rows)
    truth_idx = np.flatnonzero(roster["is_true"].to_numpy())
    qids = roster["qid"].to_numpy()
    if len(truth_idx) != len(np.unique(qids)) or len(qids) == 0:
        raise ValueError("Need one exact truth drawing per nonempty control list")
    owner_idx = truth_idx[np.searchsorted(qids[truth_idx], qids)]
    inter = np.bitwise_count(bits & bits[owner_idx]).sum(1)
    union = np.bitwise_count(bits | bits[owner_idx]).sum(1)
    data = roster.select(*KEY, "channel", "is_true").with_columns(
        tanimoto=pl.Series(np.divide(inter, union, where=union > 0, out=np.full(len(bits), np.nan)))
    )
    if molecule_reference is None:
        paths = [fit / "arms" / f"{arm}.parquet" for arm in arms.values()]
    else:
        paths = [molecule_reference / "arms" / "independent_fragment.parquet",
                 fit / "arms" / "independent_fragment_molecule.parquet",
                 molecule_reference / "arms" / "independent_token_only.parquet"]
        arms = ("aligned", "molecule", "token")
    for name, path in zip(arms, paths, strict=True):
        score = pl.read_parquet(path).sort(KEY)
        if not score.select(KEY).equals(data.select(KEY)) or not score["score"].is_finite().fill_null(False).all():
            raise ValueError("Origin band comparisons require fully matched candidate lists")
        delta = score["score"].to_numpy() - score["score"].to_numpy()[owner_idx]
        data = data.with_columns(pl.Series(name, (delta < 0) + .5 * (delta == 0)))
    data = data.filter(~pl.col("is_true")).with_columns(
        origin=pl.col("channel").replace_strict(ORIGIN),
        band=pl.when(~pl.col("tanimoto").is_finite()).then(pl.lit("unknown"))
        .when(pl.col("tanimoto") < .5).then(pl.lit("<.5"))
        .when(pl.col("tanimoto") < .7).then(pl.lit(".5–.7")).otherwise(pl.lit("≥.7")),
    )
    cells = data.group_by("origin", "band").agg(pair_count=pl.len(), bags=pl.col("qid").n_unique(),
                                                **{name: pl.col(name).mean() for name in arms})
    left, right, *_ = arms
    cells = cells.with_columns((pl.col(left) - pl.col(right)).alias(f"{left}_minus_{right}")).sort("origin", "band")
    cells.write_csv(out / "origin_bands.tsv", separator="\t")
    return {"cells": cells.to_dicts(), "fingerprint_cache": fp.root.name, "known_before": known,
            "resolved_drawings": roster["smiles"].n_unique(), "inputs": {str(p): file_digest(p) for p in (roster_path, *paths)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("roster", "fit", "out"):
        parser.add_argument(key, type=Path)
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--peak-cap", action="store_true", help="Compare the two capped Judge arms")
    compare.add_argument("--full-peak", action="store_true", help="Compare full and capped pooled Judge arms")
    compare.add_argument("--molecule-reference", type=Path, help="Compare the molecule-only fit to frozen aligned and token arms")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        arms = {"peak128": "independent_fragment_peak128", "peak64": "independent_fragment_peak64"} if args.peak_cap else ARMS
        if args.full_peak:
            arms = {"full": "independent_fragment_pooled_full", "peak128": "independent_fragment_pooled128"}
        result = band_read(args.roster, args.fit, args.out, arms, args.molecule_reference)
    result.update(scope=scope.report(), main=usage.process())
    (args.out / "usage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
