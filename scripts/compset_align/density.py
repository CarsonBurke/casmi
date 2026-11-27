"""Diagnose candidate-side support density without changing any score."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from casmi import receipt, usage
from casmi.forward.refit import signed
from scripts.compset_align.geometry import TwoCut
from scripts.compset_align.run import PANELS, ROOT
from scripts.multistep_tic.inputs import geometry, lanes

ARMS = ("tight_raw", "tight_linear_raw", "continuous_raw", "competitive_raw", "spread_raw", "odds_raw")
ID = ("qid", "ik14")


def counts_for_lane(lane, base: Path):
    name = lane.panel.name
    manifest = base / f"{name}.json"
    bound = json.loads(manifest.read_text())
    scores_path = signed(base / f"{name}-scores.parquet", bound["inputs"]["scores"])
    rows = lane.panel.rows.select(*ID, "key", "row", "ok")
    scores = pl.read_parquet(scores_path, columns=[*ID, *ARMS])
    if not rows.select(ID).sort(ID).equals(scores.select(ID).sort(ID)):
        raise ValueError("density diagnostic and scores have different candidate rows")
    items = rows.filter(pl.col("ok") & (pl.col("row") >= 0)).select("row").unique().sort("row")
    count = np.array([len(TwoCut.from_store(lane.pack, i).mass) for i in items["row"]], dtype=np.int32)
    bound = (rows.join(items.with_columns(pl.Series("count", count)), on="row", how="inner", validate="m:1")
             .join(scores, on=ID, validate="1:1")
             .with_columns(pl.coalesce("key", pl.concat_str(pl.lit("!"), "ik14")).alias("key"))
             .group_by("qid", "key")
             .agg(pl.col("count").max(), *(pl.when(pl.col(a).is_finite()).then(pl.col(a)).max().alias(a)
                                           for a in ARMS)))
    return bound, [manifest, scores_path]


def rho_at_density(rows: pl.DataFrame) -> pl.DataFrame:
    records = []
    for group in rows.partition_by("qid"):
        # Distinct drawings may differ between lanes for one normalized
        # key. A physical count comparison only uses reasons common to both.
        same = group.filter(pl.col("count") == pl.col("count_swap"))
        for arm in ARMS:
            other = arm + "_swap"
            selected = same.filter(pl.col(arm).is_finite(), pl.col(other).is_finite())
            if selected.height < 3 or min(selected[c].n_unique() for c in ("count", arm, other)) < 2:
                continue
            ranks = rankdata(selected.select(arm, other, "count").to_numpy(), axis=0)
            matrix = np.corrcoef(ranks.T)
            xy, xz, yz = matrix[0, 1], matrix[0, 2], matrix[1, 2]
            z = np.sqrt(max((1. - xz * xz) * (1. - yz * yz), 0.))
            records.append({"qid": group["qid"][0], "arm": arm, "right_swap": float(xy),
                            "right_count": float(xz), "swap_count": float(yz),
                            "partial": float((xy - xz * yz) / z) if z > 1.e-12 else None})
    return pl.DataFrame(records)


def main():
    data = Path("data").resolve()
    base = data / ROOT / "geometry"
    out = data / ROOT / "density"
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    tables = {}
    with usage.Scope() as measured:
        for panel in lanes(data, set(PANELS[:2])):
            lane = geometry(panel, data)
            tables[panel.name], paths = counts_for_lane(lane, base)
            sources.extend([*lane.manifest, *paths])
        joined = tables[PANELS[0]].join(tables[PANELS[1]], on=("qid", "key"), validate="1:1", suffix="_swap")
        statistics = rho_at_density(joined)
        output = out / "queries.parquet"
        statistics.write_parquet(output)
        summary = (statistics.group_by("arm").agg(n=pl.len(), n_partial=pl.col("partial").count(),
                                                  **{c: pl.col(c).median() for c in (
                                                      "right_swap", "right_count", "swap_count", "partial",
                                                  )}).sort("arm").to_dicts())
    seal = receipt.receipt({"signed_inputs": sorted(set(sources)), "output": output},
                           {"matched_keys": joined.height,
                            "same_count_keys": joined.filter(pl.col("count") == pl.col("count_swap")).height,
                            "summary": summary})
    receipt.write(out / "report.json", seal | {"usage": measured.report()})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
