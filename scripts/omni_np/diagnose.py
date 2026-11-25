"""Explain the sealed Omni fit's cross-panel differences using signed draws and saved scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import COCONUT, LOTUS
from scripts.omni_np.evaluate import (H1, H1_DOMINANT_ADDUCTS, ID, SIMDATA, frozen_panel, h1_groups,
                                      h1_query_conditions, query_rr, score_path, summaries)


def support(data: Path, members: Path, plan: Path, *, expected_scans: int = 888_231,
            expected_draws: int | None = 629_341) -> tuple[dict, list[Path]]:
    meta = data / "corpus/spectra_store/meta.parquet"
    structures = data / "corpus/structures.parquet"
    anchors = data / "e2s/isomers/anchors/own.npy"
    flags = data / "e2s/isomers/flags.npy"
    scans = (pl.read_parquet(members, columns=["mol_id", "spectra"])
             .explode("spectra", empty_as_null=False)
             .with_columns(pl.col("mol_id", "spectra").cast(pl.UInt32)))
    if scans["spectra"].n_unique() != len(scans):
        raise ValueError("a physical fit scan has more than one owner")
    chemistry = pl.read_parquet(structures, columns=["mol_id", "mass"]).sort("mol_id")
    own = np.load(anchors, mmap_mode="r")
    catalogue = np.load(flags, mmap_mode="r")
    if len(own) != len(chemistry) or not np.array_equal(chemistry["mol_id"].to_numpy(), np.arange(len(own))):
        raise ValueError("NP membership addresses another owner ledger")
    chemistry = chemistry.with_columns(np_member=(own >= 0) & ((catalogue[np.maximum(own, 0)] & (COCONUT | LOTUS)) != 0))
    photos = pl.read_parquet(meta, columns=["mol_id", "lib", "adduct", "domain", "n_peaks"]).with_row_index("spectra")
    scans = scans.join(photos, on=["mol_id", "spectra"], validate="1:1").join(chemistry, on="mol_id", validate="m:1")
    if len(scans) != expected_scans:
        raise ValueError("the independent training support no longer matches the sealed fit")
    scans = scans.with_columns(
        source=pl.when(pl.col("lib") == "enveda-180").then(pl.lit("e180"))
        .when("np_member").then(pl.lit("public-NP")).otherwise(pl.lit("public-other")),
        mass_band=pl.when(pl.col("mass") >= 650).then(pl.lit(">=650"))
        .when(pl.col("mass") >= 550).then(pl.lit("550-650")).otherwise(pl.lit("<550")),
        minor=~pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS),
    )
    with np.load(plan, allow_pickle=False) as planned:
        draws = np.r_[planned["nll.spec"], planned["rank.spec"]]
        bags = np.r_[np.diff(planned["nll.spec_off"]), np.diff(planned["rank.spec_off"])]
    samples = pl.DataFrame({"spectra": draws.astype(np.uint32), "bag_scans": np.repeat(bags, bags)})
    sampled = samples.join(scans, on="spectra", validate="m:1")
    if len(sampled) != len(draws) or (expected_draws is not None and len(draws) != expected_draws):
        raise ValueError("fit plan draws differ from the signed scan roster")
    order = ["source", "mass_band", "minor"]
    counts = (scans.group_by(order).agg(physical=pl.len(), owners=pl.col("mol_id").n_unique())
              .join(sampled.group_by(order).agg(draws=pl.len(), distinct_drawn=pl.col("spectra").n_unique(),
                                               at_least_three=(pl.col("bag_scans") >= 3).sum()), on=order, how="left", validate="1:1")
              .sort(order))
    by_adduct = (sampled.group_by("source", "mass_band", "adduct").agg(draws=pl.len(), owners=pl.col("mol_id").n_unique())
                 .sort("source", "mass_band", "adduct"))
    return {"available_and_drawn": counts.to_dicts(), "adduct_draws": by_adduct.to_dicts(), "train_draws": len(draws),
            "physical": len(scans), "singleton_bags": int((bags == 1).sum()),
            "multiscan_bags_ge3": int((bags >= 3).sum()), "bags": len(bags)}, [
                members, plan, meta, structures, anchors, flags,
            ]


def h1(data: Path, pack: Path, checkpoint: Path, *, name: str = "omni-np", label: str = "v1") -> tuple[dict, list[Path]]:
    frozen, frozen_q = frozen_panel(data / SIMDATA / "h1-compact")
    candidates = pl.read_parquet(frozen).select(*ID, "smiles", "mkey", "is_true")
    archived = data / H1 / "stage2/3308800-0.parquet"
    old = pl.read_parquet(archived, columns=[*ID, "smiles", "formula", "query_mass", "omni_total", "omni_ll", "omni_r_cell"])
    scores, binding = score_path(pack, name, checkpoint)
    new = pl.read_parquet(scores, columns=[*ID, "score", "ll", "r_cell"]).rename(
        {"score": label, "ll": f"{label}_ll", "r_cell": f"{label}_r"}
    )
    rows = candidates.join(old, on=[*ID, "smiles"], validate="1:1").join(new, on=ID, validate="1:1")
    if len(rows) != len(candidates) or len(rows) != 76_600:
        raise ValueError("H1 score rows do not span the frozen physical slate")
    source = data / H1 / "tree/data/test/spectra_store/meta.parquet"
    scans = pl.read_parquet(source, columns=["mol_id", "adduct"])
    q = h1_query_conditions(pl.read_parquet(frozen_q), scans, old).with_columns(n_scans=pl.col("spectra").list.len())
    q = q.with_columns(minor=~pl.col("adduct").is_in(H1_DOMINANT_ADDUCTS))
    groups = h1_groups(q) | {
        f"{mass}/{adduct}": ((pl.col("query_mass") >= 550) == heavy) & (pl.col("minor") == minor)
        for mass, heavy in (("heavy", True), ("light", False))
        for adduct, minor in (("minor", True), ("proton", False))
    }
    cols = ("omni_total", label, "omni_ll", f"{label}_ll", "omni_r_cell", f"{label}_r")
    comparisons = ((label, "omni_total"), (f"{label}_ll", "omni_ll"), (f"{label}_r", "omni_r_cell"))
    right = rows.join(rows.filter("is_true").select("qid", "formula").unique(), on=["qid", "formula"], how="semi")
    return {label: summaries(query_rr(q, slate, cols), groups, cols, comparisons)
            for label, slate in (("full", rows), ("truth_formula", right))}, [
                frozen, frozen_q, archived, scores, binding, source,
            ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with usage.Scope() as scope:
        fit, one = support(Path("data"), args.base / "fit-v3/members.parquet", args.plan)
        external, two = h1(Path("data"), args.base / "eval/h1", args.checkpoint)
        log_path = args.checkpoint.with_name("log.jsonl")
        log = [json.loads(line) for line in log_path.read_text().splitlines()]
        blocks = [log[i:i + 40] for i in range(0, len(log) - 1, 40)]
        response = {"fit": fit, "h1": external, "training": [
            {"steps": [block[0]["step"], block[-1]["step"]], "ce": float(np.mean([r["ce"] for r in block])),
             "nll": float(np.mean([r["nll"] for r in block])), "top1": float(np.mean([r["train_top1"] for r in block]))}
            for block in blocks
        ]}
        response["inputs"] = {str(path): receipt.file_digest(path) for path in [*one, *two, log_path, args.checkpoint]}
    response["usage"] = scope.report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, response)


if __name__ == "__main__":
    main()
