"""Complete a canonical C2 read with separately traced traversal rows. Score fixed-denominator tied RR@25."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import expected_rr
from casmi.receipt import file_digest
from scripts.hardneg import judge


def denominator(side):
    cert = json.loads((side / "side.json").read_text())
    path = side / "blind/denominator.parquet"
    if file_digest(path) != cert["files"]["blind/denominator.parquet"]:
        raise ValueError("independent owner denominator changed")
    return pl.read_parquet(path)


def layout(side, fill=None):
    """Rows are in physical graph order. Every alternate spelling keeps its emitted drawing and graph SID."""
    blind = side / "blind"
    manifest = json.loads((side / "side.json").read_text())
    path = blind / "graph_pairs.parquet"
    if file_digest(path) != manifest["files"]["blind/graph_pairs.parquet"]:
        raise ValueError("source graph roster changed")
    graphs = pl.read_parquet(path)
    primary = judge._read_binding(blind)
    base = pl.read_parquet(blind / "pairs.parquet").select(*judge.PHYSICAL, "hypothesis", "feature_row")
    off = np.load(blind / "read/tok_off.npy")
    terms = np.load(blind / "read/tok.npy", mmap_mode="r")
    q = -np.add.reduceat(terms[:, 0].astype(np.float64), off[:-1])
    base = base.with_columns(score=pl.Series(q), scored_smiles=pl.col("smiles"))
    rows = graphs.drop("feature_row").join(
        base, on=[*judge.PHYSICAL, "hypothesis"], how="left", validate="1:1", maintain_order="left"
    )
    if rows["feature_row"].is_not_null().sum() != len(base):
        raise ValueError("canonical physical order changed")
    if fill is None:
        return rows
    cert = json.loads((fill / "manifest.json").read_text())
    if cert["inputs"]["source"] != file_digest(path):
        raise ValueError("fill was prepared for a different original graph roster")
    probe = fill / "encodings.parquet"
    if cert["files"]["encodings.parquet"] != file_digest(probe):
        raise ValueError("frozen fill protocol changed")
    native = fill / "native"
    binding = judge._read_binding(native)
    for field in ("checkpoint_sha256", "device", "runtime"):
        if binding[field] != primary[field]:
            raise ValueError(f"fill has different {field}")
    ordered = (
        pl.read_parquet(native / "pairs.parquet")
        .select(*judge.IDENTITY, "issued_smiles", scored_smiles="smiles", hypothesis="hypothesis")
        .with_row_index("fill_index")
    )
    aliases = (
        pl.read_parquet(probe)
        .select(*judge.PHYSICAL, "scored_smiles", "policy", "graph_sid", "hypothesis")
        .rename({"smiles": "issued_smiles"})
    )
    if ordered.join(aliases.select(ordered.columns[1:]), on=ordered.columns[1:], how="anti").height or len(
        aliases
    ) != len(ordered):
        raise ValueError("supplemental row does not have the signed physical drawing and lexical path")
    foff = np.load(native / "read/tok_off.npy")
    fterms = np.load(native / "read/tok.npy", mmap_mode="r")
    fq = -np.add.reduceat(fterms[:, 0].astype(np.float64), foff[:-1])
    patch = (
        ordered.with_columns(fill_score=pl.Series(fq), fill_row=pl.col("fill_index") + len(base))
        .join(aliases, on=[*judge.IDENTITY, "issued_smiles", "scored_smiles", "hypothesis"], validate="1:1")
        .rename({"issued_smiles": "smiles", "scored_smiles": "alternate_smiles"})
    )
    out = rows.join(
        patch.select(
            *judge.PHYSICAL, "hypothesis", "graph_sid", "alternate_smiles", "policy", "fill_row", "fill_score"
        ),
        on=[*judge.PHYSICAL, "hypothesis", "graph_sid"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    if out.filter(pl.col("fill_row").is_not_null() & pl.col("feature_row").is_not_null()).height or out[
        "fill_row"
    ].is_not_null().sum() != len(ordered):
        raise ValueError("supplement must fill exactly the original missing physical rows")
    return out.with_columns(
        score=pl.coalesce("score", "fill_score"),
        scored_smiles=pl.coalesce("scored_smiles", "alternate_smiles"),
        feature_row=pl.coalesce("feature_row", "fill_row"),
    )


def filled_pair_table(side, fill, device="cpu"):
    """Actual native Judge input. Rows remain one per metric key. Alternate token rows follow the primary table."""
    import torch
    from casmi.aligned.head import PairTable

    rows = layout(side, fill)
    _, primary = judge.pair_table(side / "blind")
    _, aux = judge.pair_table(fill / "native")
    table = PairTable(
        torch.cat([primary.tokens, aux.tokens]).to(device),
        torch.cat([primary.terms, aux.terms]).to(device),
        torch.cat([primary.off, aux.off[1:] + primary.off[-1]]).to(device),
    )
    den = denominator(side)
    possible = den.filter(
        (pl.col("hits") == 1)
        & (pl.col("eligible_keys") >= 2)
        & (pl.col("unkeyed") == 0)
        & (pl.col("unavailable_graphs") == 0)
        & (pl.col("c2_status") == "decoded")
    ).select("bag_id")
    rows = (
        rows.join(possible, on="bag_id", how="semi")
        .filter(
            pl.col("feature_row").is_not_null().all().over("bag_id")
            & pl.col("score").is_finite().fill_null(False).all().over("bag_id")
        )
        .sort(*judge.IDENTITY)
        .with_columns(strict_eligible=pl.lit(True))
    )
    return rows, table


def per_bag(rows, den):
    """A truth never issued scores zero. Unreadable rivals tie the truth under the signed competition rule."""
    scored = rows.with_columns(pl.col("score").fill_nan(None))
    truths = scored.filter("is_true").select("bag_id", truth="score", hit=pl.lit(True))
    rivals = (
        scored.join(truths, on="bag_id")
        .filter(~pl.col("is_true"))
        .group_by("bag_id")
        .agg(
            better=(pl.col("score") > pl.col("truth")).fill_null(False).sum(),
            tied=((pl.col("score") == pl.col("truth")).fill_null(False) | pl.col("score").is_null()).sum(),
            unread=pl.col("score").is_null().sum(),
        )
    )
    out = (
        den.select("bag_id", "e180", "fold")
        .join(truths, on="bag_id", how="left")
        .join(rivals, on="bag_id", how="left")
        .with_columns(pl.col("better", "tied", "unread").fill_null(0), pl.col("hit").fill_null(False))
        .sort("bag_id")
    )
    rr = expected_rr(out["better"].to_numpy(), out["tied"].to_numpy())
    return out.with_columns(rr25=pl.Series(np.where(out["truth"].is_not_null(), rr, 0.0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("side", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--fill", type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    den = denominator(args.side)
    canonical = layout(args.side)
    base = per_bag(canonical, den)
    report = {
        "owners": len(base),
        "score": "frozen native C2 negative sum of conditional token NLL, oracle-formula TRAIN owners",
        "unhit": (~base["hit"]).sum(),
        "unscored_issued_truth": base.filter(pl.col("hit") & pl.col("truth").is_null()).height,
        "unread_rivals_all": canonical.filter(
            ~pl.col("is_true") & ~pl.col("score").is_finite().fill_null(False)
        ).height,
        "canonical_tied_rr25": base["rr25"].mean(),
        "unread_rivals_on_hit_bags": base["unread"].sum(),
        "graph": file_digest(args.side / "blind/graph_pairs.parquet"),
        "native": file_digest(args.side / "blind/read/read.json"),
    }
    if args.fill is not None:
        rows = layout(args.side, args.fill)
        filled = per_bag(rows, den)
        eligibility, table = filled_pair_table(args.side, args.fill)
        report.update(
            filled_rr25=filled["rr25"].mean(),
            training_pairs=len(eligibility),
            training_bags=eligibility["bag_id"].n_unique(),
            physical_feature_rows=table.pairs,
            fill_native=file_digest(args.fill / "native/read/read.json"),
        )
        base = base.join(
            filled.select("bag_id", fill_rr25="rr25", fill_better="better", fill_tied="tied"),
            on="bag_id",
            validate="1:1",
        )
        delta = base["fill_rr25"] - base["rr25"]
        report.update(
            paired_delta=delta.mean(),
            better=(delta > 0).sum(),
            worse=(delta < 0).sum(),
            same=(delta == 0).sum(),
        )
        rows.select(
            *judge.PHYSICAL,
            "scored_smiles",
            "graph_sid",
            "hypothesis",
            "kind",
            "is_true",
            "feature_row",
            "policy",
        ).write_parquet(args.out / "feature_rows.parquet")
    base.write_parquet(args.out / "owners.parquet")
    report["rows"] = file_digest(args.out / "owners.parquet")
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
