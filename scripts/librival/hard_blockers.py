"""Mine reference-blind ranked alternatives in guarded libmatch training contrasts.

The inverse-only nomination archive provides the top database rivals per physical
corpus owner in the serving mass window. Reference acquisitions and labels from
the guarded opportunity table determine which of these negatives have an exactly
matched positive, as in the original LR fit. The miner supplies no LR features.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from zlib import crc32

import numpy as np
import polars as pl
from opportunities import metadata, structures, training_guard

from casmi import usage
from casmi.receipt import file_digest

SOURCE = "decoys/mined.parquet"
OWNER_RANKS = "decoys/mined_owners.parquet"
ANCHOR_KEY = ("anchor_id", "key_id")
MINE_KEY = ("mol_id", "key_id", "formula")


def candidate_aliases(owners: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    """Library-published standard and canonical spellings, dropping ambiguous assignments."""
    identified = owners.join(keys.select("key", "key_id"), on="key", validate="m:1")
    aliases = pl.concat([
        identified.select("key_id", alias=pl.col("key")),
        identified.select("key_id", alias=pl.col("train_ik14s"))
        .explode("alias"),
    ]).drop_nulls()
    return (aliases.group_by("alias")
            .agg(pl.col("key_id").first(), pl.col("key_id").n_unique().alias("identities"))
            .filter(pl.col("identities") == 1)
            .select("alias", pl.col("key_id").cast(pl.Int32)))


def guarded_rows(data: Path, path: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Verify exact owner/key/rival identities and reapply the full clean guard."""
    frame = pl.read_parquet(path)
    attrs = metadata(data)
    owners, keys = structures(data)
    bad_key, bad_scan = training_guard(data, keys, owners, attrs)
    owner_key = owners.join(keys.select("key", "key_id"), on="key", validate="m:1").sort("mol_id")
    if not np.array_equal(owner_key["mol_id"].to_numpy(), np.arange(len(owner_key))):
        raise ValueError("library mol_id binding is not dense")
    anchors, candidates, qrows, rrows = (
        frame[name].to_numpy() for name in ("anchor_id", "key_id", "qrow", "rrow")
    )
    qmol, rmol = attrs["mol_id"][qrows], attrs["mol_id"][rrows]
    owner_ids = owner_key["key_id"].to_numpy()
    if (not np.array_equal(anchors, owner_ids[qmol]) or not np.array_equal(candidates, owner_ids[rmol])
            or not np.array_equal(frame["truth"].to_numpy(), anchors == candidates)):
        raise ValueError("candidate/query ordinals disagree with physical reference store identities")
    if (bad_key[anchors] | bad_key[candidates] | bad_scan[qrows] | bad_scan[rrows]).any():
        raise ValueError("training opportunities contain held keys or physical scan/mirror rows")
    return frame.with_columns(pl.Series("mol_id", qmol).cast(pl.UInt32)), keys


def nominate(
    frame: pl.DataFrame, aliases: pl.DataFrame, source: Path, owner_ranks: Path,
) -> tuple[pl.DataFrame, dict]:
    """Project two small key sets into the existing top-48 miner and retain observed matches."""
    requests = frame.filter(~pl.col("truth")).select(*MINE_KEY).unique()
    owner_id = requests["mol_id"].unique()
    aliases = aliases.filter(pl.col("key_id").is_in(requests["key_id"].unique().implode()))
    scored = (
        pl.scan_parquet(source)
        .filter(pl.col("mol_id").is_in(owner_id.implode()), pl.col("key").is_in(aliases["alias"].implode()))
        .select("mol_id", "formula", alias=pl.col("key"), mine_rank=pl.col("rank"))
        .collect(engine="streaming")
        .join(aliases, on="alias", validate="m:1")
        .join(requests, on=list(MINE_KEY), how="semi")
        .group_by(*MINE_KEY).agg(pl.col("mine_rank").min())
    )
    ranks = pl.read_parquet(owner_ranks, columns=["mol_id", "own_rank"])
    eligible = scored.join(ranks, on="mol_id", validate="m:1", how="left")
    report = {
        "eligible_owners": len(owner_id),
        "mine_owner_coverage": ranks.filter(pl.col("mol_id").is_in(owner_id.implode())).height,
        "eligible_distinct_owner_rival_pairs": len(requests),
        "nominated_distinct_owner_rival_pairs": len(eligible),
        "nominated_owners": eligible["mol_id"].n_unique(),
        "strictly_above_truth_pairs": eligible.filter(pl.col("mine_rank") < pl.col("own_rank")).height,
    }
    return eligible.sort(*MINE_KEY), report


def select_contrasts(frame: pl.DataFrame, eligible: pl.DataFrame) -> pl.DataFrame:
    """Retain nominated negatives and their original match controls, preserving input order."""
    marked = frame.join(eligible.select(*MINE_KEY, "mine_rank"), on=list(MINE_KEY),
                        how="left", validate="m:1", maintain_order="left")
    keep = marked.filter(
        (pl.col("mine_rank").is_not_null() & ~pl.col("truth")).any().over("contrast")
        & (pl.col("truth") | pl.col("mine_rank").is_not_null())
    )
    if keep.is_empty():
        return frame.head(0).drop("mol_id")
    anchors = keep.filter(pl.col("truth")).group_by("anchor_id").len("n_contrasts")
    return (keep.join(anchors, on="anchor_id", validate="m:1", maintain_order="left")
            .with_columns(weight=0.5 / (pl.col("n_contrasts") * pl.len().over("contrast", "truth")))
            .drop("mol_id", "mine_rank", "n_contrasts"))


def coverage(frame: pl.DataFrame) -> dict:
    formula = frame["formula"].unique().sort().to_list()
    partitions = {name: 0 for name in ("test", "calibration", "fit")}
    for f in formula:
        fold = crc32(f.encode()) % 10
        partitions[("test", "calibration")[fold] if fold < 2 else "fit"] += 1
    neg = frame.filter(~pl.col("truth"))
    return {
        "opportunities": len(frame), "negatives": len(neg), "positives": len(frame) - len(neg),
        "anchor_rival_pairs": neg.select(*ANCHOR_KEY).n_unique(),
        "contrasts": frame["contrast"].n_unique(), "anchors": frame["anchor_id"].n_unique(),
        "formulas": len(formula), "formulas_by_partition": partitions,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--opportunities", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    with usage.Scope(whole=True) as scope:
        frame, keys = guarded_rows(a.data, a.opportunities)
        # Preserve both key forms to handle older nominations without canonical tautomer IDs.
        library = a.data / "library/structures.parquet"
        owners = pl.read_parquet(library, columns=["key", "train_ik14s"])
        aliases = candidate_aliases(owners, keys)
        eligible, nomination = nominate(frame, aliases, a.data / SOURCE, a.data / OWNER_RANKS)
        selected = select_contrasts(frame, eligible)
        report = {
            "scope": "W1 v3_frag inverse spectral-embedding nominations in archived 10-ppm database window",
            "archive_limitations": "Historical miner can see the guarded training anchor itself. "
                                  "It nominates candidates only and provides no LR feature.",
            "nomination": nomination, "baseline": coverage(frame), "selected": coverage(selected),
            "inputs": {str(p): file_digest(p) for p in (
                a.opportunities, a.data / SOURCE, a.data / OWNER_RANKS, library, Path(__file__),
            )},
        }
        a.out.mkdir(parents=True, exist_ok=True)
        eligible.write_parquet(a.out / "eligible_nominations.parquet")
        selected.write_parquet(a.out / "train_opportunities.parquet")
    report.update(usage=scope.report(), process=usage.process())
    if scope.path is not None:
        report["io_stat"] = (scope.path / "io.stat").read_text()
    (a.out / "hard_blockers.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
