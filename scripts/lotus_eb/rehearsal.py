"""Label-free census inputs from the frozen public placeholder replay."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from casmi import receipt
from casmi.queries import read_queries

TEST = Path("raw/competition/test.parquet")
QUERIES = Path("roster/v2/test/queries.parquet")
WRITER = Path("tmp/kaggle_20261122/v7_out/writer")
RANKED = WRITER / "ranked.parquet"
PLAIN = WRITER / "plain.csv"
SIGNED = {
    TEST: {"sha256": "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0", "bytes": 4_848_729},
    QUERIES: {"sha256": "5d659084f7194472105f3d9117493e000b8be31595257d9b31efab5db765125d", "bytes": 6_564},
    RANKED: {"sha256": "5834278f3b9cde1911babb8f14ff004904cbf2ee467f6de1a4778967d6a2cb46", "bytes": 6_058_737},
    PLAIN: {"sha256": "6bbe9cc7552b7dbd12e883c699bb0b24b7dcb04098e72052ca22960472790d9b", "bytes": 423_011},
}
HIGH_CONFIDENCE_GAP = 2.0


def anchors(data: Path) -> tuple[pl.DataFrame, dict, list[Path]]:
    """Select top-1 predictions by archived score gap, for descriptive use."""
    sources = [data / name for name in SIGNED]
    for path, expected in zip(sources, SIGNED.values(), strict=True):
        if receipt.file_digest(path) != expected:
            raise ValueError(f"frozen public rehearsal input changed: {path}")

    public = pl.read_parquet(data / TEST, columns=["molecule_id", "spectrum_id"]).with_row_index("scan")
    queries = read_queries(data / QUERIES).select("qid", "molecule_id", "spectra").sort("qid")
    scans = queries.select(pl.col("spectra").alias("scan"), "molecule_id").explode("scan").sort("scan")
    if (public.height != 1213 or public["spectrum_id"].n_unique() != public.height or queries.height != 400
            or queries["molecule_id"].n_unique() != queries.height
            or not scans.equals(public.select("scan", "molecule_id"))):
        raise ValueError("the rehearsal query tape does not partition the public spectral rows")

    ranked = pl.read_parquet(data / RANKED, columns=["qid", "ik14", "smiles", "score"])
    if (ranked.height != 200_000 or ranked.select(pl.struct("qid", "ik14").is_duplicated().any()).item()
            or not ranked["score"].is_finite().fill_null(False).all()
            or not ranked["ik14"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()):
        raise ValueError("invalid public rehearsal candidate tape")
    top = (
        ranked.sort("qid", "score", "ik14", descending=[False, True, False])
        .group_by("qid")
        .agg(
            pl.col("ik14").first(),
            pl.col("smiles").first(),
            rows=pl.len(),
            gap=pl.col("score").first() - pl.col("score").get(1),
        )
        .sort("qid")
    )
    if not top["qid"].equals(queries["qid"]) or not (top["rows"] == 500).all():
        raise ValueError("the public rehearsal ranking is missing query slates")

    plain = pl.read_csv(data / PLAIN, columns=["molecule_id", "smiles"]).select(
        "molecule_id", first=pl.col("smiles").str.split(";").list.first(),
    )
    matched = top.join(queries.select("qid", "molecule_id"), on="qid", validate="1:1").join(
        plain, on="molecule_id", validate="1:1"
    )
    if (plain.height != queries.height or matched.height != queries.height
            or not (matched["smiles"] == matched["first"]).fill_null(False).all()):
        raise ValueError("the rehearsal query ordinals do not reproduce the archived plain predictions")

    admitted = top.filter(pl.col("gap") >= HIGH_CONFIDENCE_GAP).select("qid", "ik14", key=pl.col("ik14"))
    report = {
        "scans": public.height,
        "queries": queries.height,
        "ranked_rows": ranked.height,
        "plain_top1_parity_queries": matched.height,
        "gap_definition": "archived W1 v7 pre-writer score difference between first two distinct ik14",
        "gap_units": "native ranker points",
        "gap_threshold_inclusive": HIGH_CONFIDENCE_GAP,
        "gap_quantiles": {str(q): top["gap"].quantile(q, interpolation="linear") for q in (.25, .5, .75, .9)},
        "anchors": admitted.height,
        "anchor_unique_ik14": admitted["ik14"].n_unique(),
        "key_kind": "archived raw ik14, for taxonomy census only",
        "scope": "public placeholder, descriptive only",
        "exposure": "all public placeholder scans copy Enveda-180 records; the archived scorer is in-sample",
    }
    return admitted, report, sources
