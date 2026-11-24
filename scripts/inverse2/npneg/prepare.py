"""Bind a one-epoch rival plan to existing, audited inverse decoy rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.config import apply_overrides
from casmi.inverse.provenance import exclusion_shortfall, file_digest, negative_exclusion_masks
from casmi.inverse.train import (
    DECOY, GENERATED, HARD, OWNER, ROOT, TABLES, ContrastiveBatches, InverseTrainConfig,
    SpectrumStore, owner_ranges, populations, table_arrays,
)
from casmi.molgraph import graph_cache

DATA = ROOT / "data"
CONTROL = DATA / "tmp/inverse_editft_20261123/configs/control.json"
MASKS = DATA / "tmp/inverse2_20261121/refit/lists-novel-z-all-s1/negative-identity.json"
LABELS = ("np_member", "pubchem_only", "generated_only", "measured")
QUOTAS = (6, 1, 4, 4)
NP, PUB, GEN, MEASURED = range(len(LABELS))


def ordered_bag(pools: list[list[tuple[int, int, int]]], rng: np.random.Generator) -> list[tuple[int, int, int]]:
    """Sample within independently shuffled classes, then fill unmet quotas from available classes."""
    for pool in pools:
        rng.shuffle(pool)
    picked, seen = [], set()

    def take(kind: int, count: int) -> None:
        new = 0
        while new < count and pools[kind]:
            source, row, key = pools[kind].pop()
            if key not in seen:
                picked.append((source, row, kind))
                seen.add(key)
                new += 1

    for kind, count in enumerate(QUOTAS):
        take(kind, count)
    # Unavailable NP slots fall back to the incumbent catalogue channel. Give the other classes more
    # slots only where the formula also lacks sufficient PubChem alternatives.
    for kind in (PUB, GEN, MEASURED, NP):
        take(kind, sum(QUOTAS) - len(picked))
    return picked


def catalogue_draws(needed: pl.LazyFrame, *, np_only: bool) -> pl.DataFrame:
    db = pl.scan_parquet(DATA / "db/structures.parquet", parallel="prefiltered")
    flag = pl.col("in_coconut") | pl.col("in_lotus")
    if np_only:
        db = db.filter(flag)
    return (db.select("smiles", flag.alias("np"))
            .join(needed.select("smiles").unique(), on="smiles", how="semi")
            .group_by("smiles").agg(pl.col("np").any())
            .collect(engine="streaming"))


def auxiliary(mols, held: np.ndarray, public: np.ndarray):
    """Eligible owned hard NP rivals and generated same-formula candidates, indexed for CPU sampling."""
    cache = graph_cache()
    arrays = {kind: table_arrays(ROOT / TABLES[kind], cache) for kind in (HARD, GENERATED)}
    names = {HARD: "hard", GENERATED: "generated"}
    masks = negative_exclusion_masks(ROOT, MASKS, held, {name: len(arrays[k]["hash"]) for k, name in names.items()},
                                     {name: TABLES[k] for k, name in names.items()})
    looked = {}
    for k, name in names.items():
        hashes = arrays[k]["hash"]
        allowed = (arrays[k]["atoms"] > 0) & ~masks[name] & ~np.isin(hashes, mols.hashes[OWNER][held])
        source = pl.scan_parquet(ROOT / TABLES[k], row_index_name="row")
        if k == GENERATED:
            source = source.filter("same_formula")
        frame = (source.select("row", "mol_id", "key", "smiles", "formula")
                 .filter(pl.col("mol_id").is_in(public.tolist()))
                 .collect(engine="streaming"))
        looked[k] = frame.filter(pl.Series(allowed[frame["row"].to_numpy()]))
    measured = pl.read_parquet(DATA / "corpus/structures.parquet", columns=["key"])["key"].unique()
    hard = looked.pop(HARD).filter(~pl.col("key").is_in(measured.implode()))
    hard = (hard.join(catalogue_draws(hard.lazy(), np_only=True), on="smiles", how="semi")
            .unique(["formula", "key"], keep="first", maintain_order=True))
    # Share a deduplicated formula-wide bank across eligible training owners. The donor's key is never a feature.
    formula_bank = {formula[0]: group["row"].to_numpy() for formula, group in
                    hard.select("formula", "row").partition_by("formula", as_dict=True, maintain_order=True).items()}
    gen = looked.pop(GENERATED)
    hits = catalogue_draws(gen.lazy(), np_only=False)
    gen = gen.join(hits, on="smiles", how="left", validate="m:1").with_columns(
        pl.when(pl.col("key").is_in(measured.implode())).then(MEASURED)
        .when(pl.col("np")).then(NP).when(pl.col("np").is_not_null()).then(PUB).otherwise(GEN)
        .cast(pl.UInt8).alias("kind"))
    # Hard rows carry the owner's formula, so use only these graph-similar neighbours for NP top-ups.
    gen = gen.select("mol_id", "row", "kind").sort("mol_id")
    gen_owners, gen_rows = gen["mol_id"].to_numpy(), gen["row"].to_numpy()
    same = (arrays[GENERATED]["formula"][gen_rows] == mols.formula[gen_owners]).all(axis=1)
    choices = list(zip(gen_rows[same].tolist(), gen["kind"].to_numpy()[same].tolist(), strict=True))
    spans = owner_ranges(gen_owners[same], len(mols.hashes[OWNER]))
    print(f"auxiliary supported rows: hard NP={len(hard):,}, generated source={len(choices):,}", flush=True)
    return {k: arrays[k]["hash"] for k in arrays}, formula_bank, choices, spans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    control = json.loads(CONTROL.read_text())
    base_manifest = Path(control["negative_exclusions"])
    if missing := exclusion_shortfall(ROOT, MASKS, base_manifest):
        raise ValueError(f"rival manifest drops S1-P exclusions: {missing}")
    cfg = InverseTrainConfig()
    apply_overrides(cfg, control | {"negative_exclusions": str(MASKS.resolve())})
    spectra = SpectrumStore()
    mols, pop = populations(cfg, spectra, enabled_sources=(OWNER, DECOY))
    batches = ContrastiveBatches(pop.groups, mols, cfg, cfg.seed, pop.e180_only)
    owners = batches.order()[: len(batches) * cfg.batch_mols]
    is_public = ~np.isin(owners, pop.e180_only)
    public = owners[is_public]
    hashes, formula_bank, generated, (gen_lo, gen_hi) = auxiliary(mols, pop.held_out, public)
    formula = pl.read_parquet(ROOT / TABLES[OWNER], columns=["formula"])["formula"].to_list()
    labels = pl.read_parquet(out / "decoy-provenance.parquet", columns=list(LABELS)).to_numpy()
    if labels.shape != (len(mols.hashes[DECOY]), len(LABELS)) or not (labels.sum(axis=1) == 1).all():
        raise ValueError("ordinary decoy provenance has a different row set or overlapping classes")
    category = labels.argmax(axis=1)
    shape = (len(mols.hashes[OWNER]), cfg.decoys)
    sources, rows = np.zeros(shape, np.uint8), np.full(shape, -1, np.int32)
    counts = np.zeros((len(owners), len(LABELS)), np.int8)
    available = np.zeros_like(counts, dtype=bool)
    rng = np.random.default_rng(20261124)
    for i, owner in enumerate(owners.tolist()):
        d = mols.decoy_rows(owner)
        if is_public[i]:
            pools = [[] for _ in LABELS]
            for row, kind, key in zip(d.tolist(), category[d].tolist(), mols.hashes[DECOY][d].tolist(), strict=True):
                pools[kind].append((DECOY, row, key))
            known_keys = set(mols.hashes[DECOY][d])
            own_key = mols.hashes[OWNER][owner]
            for row in formula_bank.get(formula[owner], ()):
                key = hashes[HARD][row]
                if key != own_key and key not in known_keys:
                    pools[NP].append((HARD, row, key))
                    known_keys.add(key)
            for row, kind in generated[gen_lo[owner] : gen_hi[owner]]:
                key = hashes[GENERATED][row]
                if key != own_key and key not in known_keys:
                    pools[kind].append((GENERATED, row, key))
                    known_keys.add(key)
            available[i] = [bool(pool) for pool in pools]
            draw = ordered_bag(pools, rng)
        else:
            kept = rng.choice(d, min(len(d), cfg.decoys), replace=False)
            draw = [(DECOY, int(row), int(category[row])) for row in kept]
        for j, (source, row, kind) in enumerate(draw):
            sources[owner, j], rows[owner, j] = source, row
            counts[i, kind] += 1
    plan = out / "slots.npz"
    np.savez(plan, source=sources, row=rows)
    options = control | {
        "negative_exclusions": str(MASKS.resolve()), "negative_plan": str(plan),
        "negative_plan_sha256": file_digest(plan), "run_dir": "runs/inverse/npneg-served-rivals",
    }
    (out / "train.json").write_text(json.dumps(options, indent=2) + "\n")
    report = {"plan_sha256": options["negative_plan_sha256"], "classes": LABELS, "requested_slots": QUOTAS}
    for scope, mask in (("public", is_public), ("e180_only", ~is_public), ("all", np.ones(len(owners), bool))):
        c = counts[mask]
        filled = c.sum(axis=1)
        present = c[filled > 0]
        report[scope] = {
            "owners": len(c), "nonempty": len(present), "occupied_slots": int(filled.sum()),
            "macro_share": (present / present.sum(axis=1, keepdims=True)).mean(axis=0).tolist(),
            "pooled_share": (c.sum(axis=0) / filled.sum()).tolist(),
            "np_quota_met": float((c[:, NP] >= QUOTAS[NP]).mean()),
        }
    report["public"]["eligible_share"] = available[is_public].mean(axis=0).tolist()
    report["distinct_rows_by_source"] = {
        str(k): int(np.unique(rows[(sources == k) & (rows >= 0)]).size) for k in (DECOY, HARD, GENERATED)
    }
    (out / "plan.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
