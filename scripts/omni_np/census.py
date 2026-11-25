"""Audit the physical fit scans and rival supply before an Omni NP refit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.forward.refit import signed
from scripts.simdata.prepare import GUARD_FORMAT, key_union

GROUPS = "e2s/kgroups"
POOL = "e2s/kmine2/pool.parquet"
CURRENT_W1 = "eval_lists/v1/queries.parquet"
OWNER_META = "corpus/spectra_store/meta.parquet"
OWNERS = "corpus/structures.parquet"
NOVEL = "aligned/holdouts/novel_z.parquet"
FLAGS = "e2s/isomers/flags.npy"
ANCHORS = "e2s/isomers/anchors/own.npy"


def rows_for_owner(queries: pl.DataFrame, column: str, owners: np.ndarray) -> np.ndarray:
    pairs = queries.select("mol_id", column).explode(column, empty_as_null=False)
    rows = pairs[column].to_numpy()
    if (np.any(rows < 0) or np.any(rows >= len(owners))
            or not np.array_equal(owners[rows], pairs["mol_id"].to_numpy())):
        raise ValueError(f"{column}: released scan indices belong to a different corpus or owner")
    return rows


def census(data: Path, guard: Path) -> tuple[dict, dict]:
    manifest_path = guard / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != GUARD_FORMAT:
        raise ValueError("need the current acquisition-copy embargo")
    for name, digest in manifest["inputs"].items():
        signed(data / name, digest)
    bound = {name: signed(guard / name, manifest["outputs"][name]) for name in
             ("fit-scans.npy", "held-owners.npy", "outer-keys.parquet", "synthetic-excluded-keys.parquet")}
    outer = pl.read_parquet(bound["outer-keys.parquet"])["metric_key"]
    blocked = pl.read_parquet(bound["synthetic-excluded-keys.parquet"])["metric_key"]
    if len(key_union(blocked, outer)) != len(blocked):
        raise ValueError("negative guard omits protected metric keys")

    scans = pl.read_parquet(data / OWNER_META, columns=["mol_id", "lib", "n_peaks"])
    owners = scans["mol_id"].to_numpy()
    allowed = np.zeros(len(scans), bool)
    fit = np.load(bound["fit-scans.npy"], allow_pickle=False)
    if len(fit) != manifest["fit_scans"] or np.any(np.diff(fit) <= 0) or fit[0] < 0 or fit[-1] >= len(scans):
        raise ValueError("invalid fit scan roster")
    allowed[fit] = True
    held = np.load(bound["held-owners.npy"], allow_pickle=False)
    if np.isin(owners[fit], held).any():
        raise ValueError("held measured owner appears in the fit")
    w1 = pl.read_parquet(data / CURRENT_W1).sort("qid")
    dev = pl.read_parquet(data / "splits/queries.parquet")
    if len(w1) != 2750 or not np.array_equal(w1["qid"], np.arange(2750)) or not w1.select(dev.columns).equals(dev):
        raise ValueError("current W1 changes the registered dev roster")
    w1_counts = {}
    for col in ("spectra", "q_spectra"):
        rows = rows_for_owner(w1, col, owners)
        if allowed[rows].any():
            raise ValueError(f"current W1 {col} crosses the fit embargo")
        w1_counts[col] = len(rows)

    members_file = data / GROUPS / "members.parquet"
    members = pl.read_parquet(members_file)
    spec = rows_for_owner(members, "spectra", owners)
    flags = np.load(data / FLAGS, mmap_mode="r")
    anchor = np.load(data / ANCHORS, mmap_mode="r")
    member_id = members["mol_id"].to_numpy()
    a = anchor[member_id]
    marked = (a >= 0) & ((flags[np.maximum(a, 0)] & (COCONUT | LOTUS)) != 0)
    mass = pl.read_parquet(data / OWNERS, columns=["mol_id", "mass"]).cast({"mol_id": pl.Int64})
    members = (members.with_columns(np_member=pl.Series(marked)).join(mass, on="mol_id", validate="1:1")
               .with_columns(mass_band=(pl.when(pl.col("mass") >= 650).then(pl.lit(">=650"))
                                        .when(pl.col("mass") >= 500).then(pl.lit("500-650")).otherwise(pl.lit("<500")))))
    terms = (members.select("mol_id", "group", "e180", "np_member", "mass_band", "spectra")
             .explode("spectra", empty_as_null=False))
    term_rows = terms["spectra"].to_numpy()
    kept = terms.filter(pl.Series(allowed[term_rows]))
    positive = (kept.group_by("e180", "np_member", "mass_band").agg(
        scans=pl.len(), owners=pl.col("mol_id").n_unique()).sort("e180", "np_member", "mass_band"))

    distinct = kept.select("group", "mol_id").unique()
    linked = distinct.group_by("group").len().filter(pl.col("len") >= 2)["group"]
    clean_z = (pl.read_parquet(data / NOVEL).filter((pl.col("kind") == "structure") &
                                                   (pl.col("cell") == "z") & ~pl.col("series_train"))["mol_id"].unique())
    z_legacy = members.filter(pl.col("mol_id").is_in(clean_z.implode()) & (pl.col("spectra").list.len() > 0))
    if kept["mol_id"].is_in(clean_z.implode()).any():
        raise ValueError("an eligible clean-z owner survives")
    rivals = (pl.scan_parquet(data / POOL).select("group", "key", "owner", "src", "prow")
              .filter(pl.col("group").is_in(linked.implode())).collect(engine="streaming"))
    p = rivals["prow"].to_numpy()
    if p.max(initial=-1) >= len(flags):
        raise ValueError("negative pool addresses a different database row range")
    np_rivals = (p >= 0) & ((flags[np.maximum(p, 0)] & (COCONUT | LOTUS)) != 0)
    rivals = rivals.with_columns(np_catalogue_row=pl.Series(np_rivals),
                                 veto=pl.col("key").is_in(blocked.implode()).fill_null(True) |
                                 pl.col("owner").is_in(pl.Series(held).implode()))
    rival_source = (rivals.group_by("src").agg(pl.len().alias("rows"), veto_rows=pl.col("veto").sum(),
                                             np_catalogue_rows=pl.col("np_catalogue_row").sum()).sort("src"))
    supply = (rivals.filter(~pl.col("veto")).group_by("group").agg(
        rows=pl.len(), np_catalogue_rows=pl.col("np_catalogue_row").sum()))
    summary = {"w1_scans": w1_counts, "legacy_scans": len(spec), "eligible_scans": len(kept),
               "legacy_owners": terms["mol_id"].n_unique(), "eligible_owners": kept["mol_id"].n_unique(),
               "clean_z_legacy_owners": len(z_legacy), "clean_z_metadata_owners": len(clean_z),
               "legacy_e180_scan_share": float(terms["e180"].mean()),
               "eligible_e180_scan_share": float(kept["e180"].mean()), "positive": positive.to_dicts(),
               "rival_source": rival_source.to_dicts(), "multi_owner_groups": len(linked),
               "groups_without_pool_np": len(linked) - len(supply.filter(pl.col("np_catalogue_rows") > 0)),
               "rival_scope": "preliminary stored-key and source-owner check; drawing and series audit pending"}
    inputs = {"guard": receipt.file_digest(manifest_path)} | {
        name: receipt.file_digest(data / name) for name in (POOL, CURRENT_W1, f"{GROUPS}/members.parquet", FLAGS)}
    return summary, inputs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--guard", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        summary, inputs = census(args.data, args.guard)
        receipt.write(args.out, summary | {"inputs": inputs, "usage": scope.report()})


if __name__ == "__main__":
    main()
