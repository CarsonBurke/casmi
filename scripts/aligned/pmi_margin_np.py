"""Seal NP-matched writer menus using certified C2 tokens and direct switch drawings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.pack import WriterPack, key_ids
from casmi.forward.refit import signed
from scripts.aligned.pmi_margin_batches import prepare
from scripts.aligned.pmi_margin_fit import audit_keys, checked_pack, embargo_keys
from scripts.aligned.pmi_margin_pack import DATA, PACK, V4, WRITER, admit_sources, cached_drawings, read
from scripts.omni_np.fitrows import ISOMERS, membership

S3 = DATA / "tmp/iso_unified_20261124"
STRICT = S3 / "lists-s3-strict/manifest.json"
STRICT_SHA = "68ba373a4c60f6c3f67cc4e81f1ed8c681ae01d49ebebf2ad4f615018efb3710"
GUARD = DATA / "tmp/simdata_20261124/guard-v2/manifest.json"
PARENT = WRITER / "runs/analog_v4_24k/best.pt"


def np_owners(owners: pl.DataFrame) -> tuple[pl.DataFrame, list[Path]]:
    corpus = read(V4 / "corpus/manifest.json")
    guard = signed(GUARD, corpus["inputs"]["guard"])
    array_inputs = [signed(DATA / p, corpus["inputs"][str(p)])
                    for p in (ISOMERS / "anchors/manifest.json", ISOMERS / "flags.npy", ISOMERS / "meta.json")]
    anchor_rows = DATA / ISOMERS / "anchors/own.npy"
    signed(anchor_rows, read(V4 / "rivals/manifest.json")["inputs"][str(anchor_rows)])
    return owners.filter(pl.Series(membership(DATA, read(guard), owners))), [guard, *array_inputs, anchor_rows]


def registered_switches(owners: pl.DataFrame, pack: WriterPack, embargo: np.ndarray) -> tuple[pl.DataFrame, list[Path]]:
    if receipt.file_digest(STRICT)["sha256"] != STRICT_SHA:
        raise ValueError("the registered strict switch witness changed")
    strict = read(STRICT)
    edit = strict["stats"]["edit_guard"]
    if edit["missing_drawings"] or edit["unknown_cut_drawings"]:
        raise ValueError("the registered switch series screen has unclassified drawings")
    rival_sources = read(V4 / "rivals/manifest.json")["inputs"]
    geometry = strict["inputs"]["edit_series"]
    if len(geometry) != 45 or any(rival_sources.get(f"data/{name}") != stamp for name, stamp in geometry.items()):
        raise ValueError("switch-series and V4 embargo geometries differ")

    def strict_table(name: str) -> Path:
        return signed(STRICT.parent / name, strict["outputs"][name])

    bp = strict_table("bags.parquet")
    lp = strict_table("lists_s3.parquet")
    mp = signed(S3 / "switch-pack/manifest.json", strict["inputs"]["edit_extension"])
    ep = signed(mp.parent / "edit-proof.parquet", read(mp)["outputs"]["edit-proof.parquet"])
    bags = (pl.scan_parquet(bp).filter(pl.col("split") == "fit")
            .select("bag_id", "mol_id", "truth_key", formula="truth_formula")
            .join(owners.lazy().select("mol_id", "formula", truth_key="key"),
                  on=["mol_id", "truth_key", "formula"], how="semi"))
    direct = (pl.scan_parquet(lp).filter(pl.col("origin") == "switch1")
              .select("bag_id", "row", "key", "formula")
              .join(bags, on=["bag_id", "formula"], validate="m:1")
              .join(pl.scan_parquet(ep).select("bag_id", "mol_id", "truth_key", "row", "key", "formula", "smiles"),
                    on=["bag_id", "mol_id", "truth_key", "row", "key", "formula"], validate="1:1")
              .select("mol_id", "row", "key", "smiles")
              .unique(["mol_id", "key"], keep="first").sort("mol_id", "row", "key").collect())
    direct = direct.filter(~pl.Series(np.isin(key_ids(direct["key"]), embargo)))
    records = []
    for row in direct.iter_rows(named=True):
        smiles = row.pop("smiles")
        encoded = pack.vocab.encode(smiles)
        if encoded is not None and 2 < len(encoded):
            records.append(row | {"np_member": False, "tokens": encoded[1:-1].tolist()})
    return pl.DataFrame(records), [STRICT, bp, lp, mp, ep]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest, bundle = args.out / "admission.json", args.out / "fit.npz"
    if manifest.exists() or bundle.exists():
        raise FileExistsError(args.out)
    with usage.Scope() as scope:
        pack = WriterPack(PACK)
        owners, slates, donors, sources = admit_sources(pack)
        owners, membership_sources = np_owners(owners)
        embargo = embargo_keys()
        owners = owners.filter(~pl.Series(np.isin(key_ids(owners["key"]), embargo)))
        edits, edit_sources = registered_switches(owners, pack, embargo)
        owners = owners.join(edits.select("mol_id").unique(), on="mol_id", how="semi")
        groups = owners.group_by("group").len().filter(pl.col("len") >= 2).select("group")
        slates = slates.filter(pl.col("np_member") & ~pl.col("measured")).join(groups, on="group", how="semi")
        slates = slates.filter(~pl.Series(np.isin(key_ids(slates["key"]), embargo)))
        candidates, token_sources = cached_drawings(slates, pack)
        candidates = candidates.join(owners.select("group", "formula").unique(),
                                     on=["group", "formula"], how="semi")
        switches = {mol: rows.drop("mol_id").to_dicts() for (mol,), rows in edits.group_by("mol_id", maintain_order=True)}
        census = {
            "np_owners_with_switch": len(owners), "registered_switch_drawings": len(edits),
            "np_pair_groups_before_ion_matching": len(groups), "bound_catalogue_np_drawings": len(candidates),
            "np_groups_with_catalogue_tokens": candidates["group"].n_unique(),
        }
        print(json.dumps(census), flush=True)
        with bundle.open("xb") as out:
            try:
                packed, bundle_inputs = prepare(pack, owners, candidates, donors, PARENT,
                                                WRITER / "analog_store_v4_clean", out, switches=switches)
            except BaseException:
                bundle.unlink()
                raise
        files = {
            "sources": [*sources, *membership_sources, *edit_sources, *token_sources, PACK / "fit_guard.json"],
            "bundle_sources": [*bundle_inputs, *(PACK / f"{name}.npy" for name in
                               ("m_sp", "sp_off", "sp_tok", "m_formula", "s_adduct", "s_ce", "s_pmz",
                                "peak_off", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind"))],
            "bundle": bundle,
        }
        report = receipt.receipt(files, census | {"bundle": packed})
        staged = args.out / ".admission.json"
        try:
            receipt.write(staged, report)
            _, arrays = checked_pack(bundle, staged, PARENT, "v2")
            audit = audit_keys(bundle, arrays["keys"])
        except BaseException:
            bundle.unlink()
            raise
        finally:
            staged.unlink(missing_ok=True)
    receipt.write(manifest, report | {"usage": scope.report(), "realized_key_audit": audit})
    print(json.dumps(report["config"] | {"realized_key_audit": audit}), flush=True)


if __name__ == "__main__":
    main()
