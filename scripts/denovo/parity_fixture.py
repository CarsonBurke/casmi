"""Publish the 18 saved D7 path and acquisition witnesses without model reads."""

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.aligned.holdout import queries
from casmi.aligned.pack import WriterPack
from casmi.usage import Scope, process
from scripts.denovo.canonical_parity import cohort
from scripts.denovo.td_decode import A_HASH, digest


def build(data, out):
    pack_path = data / "aligned/wpack2"
    holdout = data / "aligned/holdouts/novel_z.parquet"
    corpus = data / "corpus/spectra_store/meta.parquet"
    pack = WriterPack(pack_path)
    base, tapes = cohort(data, pack)
    cases = base.select("qid", "spelling_row", "formula").with_columns(
        tokens=pl.Series([path.tolist() for path in tapes]),
    ).join(queries(pack, holdout).select("qid", "mol", "spectra"), on="qid", validate="1:1")
    positions = pl.read_parquet(out / "positions.parquet").filter(pl.col("precision") == "fp32").sort("qid", "position")
    pos_tokens = positions.group_by("qid").agg("token")
    checked = cases.join(pos_tokens, on="qid", validate="1:1")
    if checked.height != 18 or any(path[1:] != saved for path, saved in checked.select("tokens", "token").iter_rows()):
        raise ValueError("Saved chosen positions disagree with the packed spelling")
    selected = cases.select("qid", pack_row="spectra").explode("pack_row", empty_as_null=True).with_row_index("order")
    scans = (
        pl.scan_parquet(pack_path / "spectra.parquet").with_row_index("pack_row").select(
            pl.col("pack_row").cast(pl.Int64), spectrum_row=pl.col("spec_id").cast(pl.UInt32),
        ).join(selected.lazy(), on="pack_row", how="inner")
    )
    physical = (
        pl.scan_parquet(corpus).with_row_index("spectrum_row").select("spectrum_row", "spec_id", "mol_id")
        .join(scans, on="spectrum_row", how="inner").collect(engine="streaming")
    )
    if (physical.height != selected.height or physical["order"].n_unique() != selected.height
            or physical.filter(pl.col("qid") != pl.col("mol_id")).height):
        raise ValueError("Cannot uniquely bind the molecule's ordered physical acquisitions")
    bags = physical.sort("order").group_by("qid").agg("spectrum_row", "spec_id")
    scores = pl.read_parquet(out / "paths.parquet").filter(pl.col("precision") == "fp32").select(
        "qid", cpu_fp32_incremental="incremental", cpu_fp32_masked_teacher="d1_teacher",
        cpu_fp32_unmasked_teacher="native_q", historical_D1_cuda_bf16_masked=-pl.col("sample"),
    )
    cases = cases.rename({"spectra": "pack_spectrum_rows"}).join(bags, on="qid", validate="1:1").join(
        scores, on="qid", validate="1:1",
    ).sort("qid")
    cases = cases.with_columns(formula_counts=pl.Series(pack.m_formula[cases["mol"].to_numpy()]))
    cases.write_parquet(out / "fixture.parquet")
    return {
        "paths": cases.height, "physical_scans": physical.height, "checkpoint_sha256": A_HASH,
        "formula_and_tokens_pack": str(pack_path), "holdout_sha256": digest(holdout),
        "fixture_sha256": digest(out / "fixture.parquet"), "corpus_meta_sha256": digest(corpus),
        "pack_spectra_sha256": digest(pack_path / "spectra.parquet"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with Scope(interval=.1) as usage:
        info = build(args.data, args.out)
    info.update(scope=usage.report(), process=process(), gpu_s=0)
    (args.out / "fixture.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
