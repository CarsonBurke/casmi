"""Sign acquisition-matched positive pairs for the guarded Omni rank stream."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.e2s.ktrain import CostTables
from casmi.omni import data as odata, train
from scripts.bench.refit_inverse import AUDIT, CORPUS_KEYS_SHA, bound
from scripts.iso_rag import c1_census as census
from scripts.omni_np.assemble import recipe

ENERGY_BIN = 8.0
NEIGHBOURS = (1, 2, 3)
CONTEXT = ("formula", "ion", "charge", "domain", "library", "energy", "density", "synthetic")
QUOTA = (100_000, 1_600, 1_600)


def pairs(scans: pl.DataFrame) -> pl.DataFrame:
    """At most three neighbours per owner and context, selecting acquisitions before forming pairs."""
    pivots = (scans.sort(*CONTEXT, "owner", "energy_offset", "scan")
              .unique([*CONTEXT, "owner"], keep="first", maintain_order=True))
    names = ["owner", "scan", "root", "precursor"]
    nearby = pl.concat([
        pivots.with_columns(*(pl.col(c).shift(-distance).over(list(CONTEXT)).alias(f"peer_{c}") for c in names))
        for distance in NEIGHBOURS
    ])
    tolerance = pl.max_horizontal(pl.lit(.002), pl.max_horizontal("precursor", "peer_precursor") * 1e-5)
    return nearby.filter(
        pl.col("peer_owner").is_not_null() & (pl.col("root") != pl.col("peer_root"))
        & ((pl.col("precursor") - pl.col("peer_precursor")).abs() <= tolerance)
    ).with_columns(stratum=pl.when("synthetic").then(pl.lit(2))
                   .when(pl.col("heavy") & pl.col("minor")).then(pl.lit(0)).otherwise(pl.lit(1)))


def build(data: Path, spec: Path, out: Path) -> dict:
    cfg = recipe(spec)
    fit = train.fit_binding(cfg)
    if fit is None or cfg.unit_donors:
        raise ValueError("matched donors require a clean unsupplemented fit generation")
    fit_file = Path(cfg.sealed_fit)
    proof_path = census.checked(fit_file.with_name("copy-closure.json"),
                                census.read(fit_file)["new_acquisition_components"])
    proof = census.read(proof_path)
    components_path = census.checked(fit_file.with_name("copy-components.npz"), proof["components"])
    guard = data / census.GUARD / "manifest.json"
    census.checked(guard, proof["inputs"][str(guard)])
    metadata_path = census.checked(data / census.META, census.read(guard)["inputs"][str(census.META)])
    members, lists = train.training_lists(cfg)
    eligible = odata.eligible(members, cfg.unit_members)
    owner_index = np.repeat(np.arange(len(members.mol_id), dtype=np.int32), np.diff(members.spec_off))
    select = eligible[owner_index]
    ids = members.spec[select]
    owner = members.mol_id[owner_index[select]]
    corrected = bound(data / AUDIT / "corrected_corpus_metric_keys.parquet", CORPUS_KEYS_SHA)
    structures = pl.read_parquet(corrected, columns=["mol_id", "formula", "metric_key"]).sort("mol_id")
    physical = structures[owner].rename({"mol_id": "owner"})
    if not np.array_equal(physical["owner"], owner):
        raise ValueError("physical donor owners do not match the corrected identity atlas")
    owner_keys = structures[members.mol_id[eligible]]["metric_key"]
    if owner_keys.n_unique() != int(eligible.sum()) or owner_keys.str.len_chars().min() != 14:
        raise ValueError("eligible donor owners require distinct corrected metric keys")
    positive = np.flatnonzero(lists.kind == odata.TRUTH)
    physical_truth = lists.owner[positive]
    if not np.isin(members.mol_id[eligible], physical_truth).all():
        raise ValueError("an eligible owner cannot be attached to its certified native truth drawing")
    tier, signed_adduct, minor, _ = odata.coverage_arrays(cfg.unit_coverage)
    data_path = Path(cfg.groups) / "spectra"
    packed = PackedSpectra.load(data_path)
    with np.load(components_path, allow_pickle=False) as component:
        order = np.argsort(component["scan"])
        retained = component["scan"][order]
        at = retained.searchsorted(ids)
        if (at >= len(retained)).any() or not np.array_equal(retained[at], ids):
            raise ValueError("a donor lies outside the reclosed signed acquisitions")
        roots = component["root"][order[at]]
    ion = packed.adduct_id[ids]
    if not np.array_equal(ion, signed_adduct[ids]) or not packed.kept[ids].all():
        raise ValueError("donor condition IDs or spectrum offsets differ from the signed pack")
    raw = pl.read_parquet(metadata_path, columns=["mol_id", "adduct_id", "mode"])
    raw = raw.select(pl.all().gather(pl.Series(ids, dtype=pl.UInt32)))
    if not np.array_equal(raw["mol_id"], owner) or not np.array_equal(raw["adduct_id"], ion):
        raise ValueError("the raw acquisition index addresses another owner or recorded adduct")
    charge = packed.charge[ids]
    polarity_agrees = ((raw["mode"] == "positive").to_numpy() & (charge > 0)) | (
        (raw["mode"] == "negative").to_numpy() & (charge < 0))
    scan_peaks = packed.off[ids + 1] - packed.off[ids]
    ce = packed.ce[ids]
    measured = np.isfinite(ce)
    number = measured.sum(axis=1)
    mean = np.where(measured, ce, 0).sum(axis=1) / np.maximum(number, 1)
    bin_ = np.where(number > 0, np.floor(mean / ENERGY_BIN), -100_000).astype(np.int32)
    offset = np.where(number > 0, np.abs(mean - ENERGY_BIN * (bin_ + .5)), 0)
    scans = physical.with_columns(
        scan=pl.Series(ids), ion=pl.Series(ion), charge=pl.Series(charge),
        domain=pl.Series(packed.domain_id[ids]), library=pl.Series(packed.lib_id[ids]),
        energy=pl.Series(bin_), energy_offset=pl.Series(offset),
        density=pl.Series(np.floor(np.log2(np.maximum(scan_peaks, 1))).astype(np.int8)),
        root=pl.Series(roots), precursor=pl.Series(packed.precursor_mz[ids]),
        synthetic=pl.Series(members.e180[owner_index[select]]), heavy=pl.Series(tier[owner] > 0),
        minor=pl.Series(minor[ion]),
    ).filter(pl.Series(polarity_agrees) & (pl.col("precursor") > 0))
    found = pairs(scans)
    if not len(found) or (found["owner"] >= found["peer_owner"]).any():
        raise ValueError("expected ordered distinct positive owners in each donor comparison")
    if found.select(pl.struct("owner", "peer_owner", "scan", "peer_scan").n_unique()).item() != len(found):
        raise ValueError("a physical paired acquisition was selected twice")
    counts = []
    for lane, limit in enumerate(QUOTA):
        choices = found.filter(pl.col("stratum") == lane)
        n_ = len(choices)
        counts.append({"stratum": lane, "available": n_, "per_epoch": min(n_, limit),
                       "formulae": choices["formula"].n_unique(),
                       "owner_pairs": choices.select(pl.struct("owner", "peer_owner").n_unique()).item(),
                       "distinct_owners": pl.concat([choices["owner"], choices["peer_owner"]]).n_unique()})
    if any(lane["available"] == 0 for lane in counts):
        raise ValueError("the paired recipe requires support in each declared lane")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".donor-tape-") as temp:
        stage = Path(temp) / out.name
        stage.mkdir()
        tape = stage / "pairs.npz"
        np.savez(tape, owner=found.select("owner", "peer_owner").to_numpy(),
                 scan=found.select("scan", "peer_scan").to_numpy(), stratum=found["stratum"].to_numpy(),
                 quota=np.array(QUOTA, dtype=np.int64))
        receipt.write(stage / "pairs.json", {"fit_binding": fit, "policy": receipt.file_digest(tape),
                     "counts": counts, "energy_bin": ENERGY_BIN, "neighbours": list(NEIGHBOURS),
                     "excluded_polarity": int((~polarity_agrees).sum()),
                     "input": {str(p): receipt.file_digest(p) for p in
                               (spec, fit_file, proof_path, components_path, corrected, metadata_path)}})
        receipt.write(stage / "recipe.json", asdict(replace(cfg, unit_donors=str(out / "pairs.npz"),
                                                            donor_readout_weight=.5)))
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return {"strata": counts, "typed_scans": len(scans)}


def audit_archive(cfg: train.OConfig, plan: odata.OmniPlan) -> dict:
    """Compare the two original acquisition streams with the reclosed plan before augmentation."""
    fit = train.fit_binding(cfg)
    tape_path = Path(cfg.unit_donors)
    tape = census.read(tape_path.with_suffix(".json"))
    g, lists = train.training_lists(cfg)
    root = Path(cfg.groups)
    ct = CostTables(PackedStore(root / "packed"), PackedSpectra.load(root / "spectra"), None)
    unit_cfg = replace(odata.unit_config(cfg), donors="")
    epochs = [odata.epoch_items(g, lists, ct, unit_cfg, e, cfg.likelihood) for e in range(int(cfg.unit_epochs))]
    rank = plan.rank
    if rank.matched is None or rank.matched.sum() != sum(s["per_epoch"] for s in tape["counts"]) * len(epochs):
        raise ValueError("the staged plan does not contain the fixed matched exposures")
    ordinary = np.repeat(~rank.matched, rank.k)
    native_solo = (("rows", plan.nll.item, [e["solo"][0] for e in epochs]),
                   ("counts", np.diff(plan.nll.spec_off), [np.diff(e["solo"][1]) for e in epochs]),
                   ("scans", plan.nll.spec, [e["solo"][2] for e in epochs]))
    native_rank = (("members", rank.member[ordinary], [e["units"].member for e in epochs]),
                   ("counts", np.diff(rank.spec_off)[ordinary], [np.diff(e["units"].spec_off) for e in epochs]),
                   ("scans", rank.spec[np.repeat(ordinary, np.diff(rank.spec_off))], [e["units"].spec for e in epochs]))
    digest = {}
    for stream, fields in (("solo", native_solo), ("rank_truth", native_rank)):
        h = hashlib.sha256()
        for name, actual, expected in fields:
            if not np.array_equal(actual, np.concatenate(expected)):
                raise ValueError(f"matched units changed the original {stream} {name}")
            h.update(actual.tobytes())
        digest[stream] = h.hexdigest()
    nll_scans = len(plan.nll.spec) + len(native_rank[-1][1])
    if plan.nll_per_batch != nll_scans / len(rank.ends):
        raise ValueError("new donor truth cells changed the likelihood normalization count")
    return {"fit": fit, "donors": tape["policy"], "digests": digest, "nll_scans": nll_scans,
            "matched_units": int(rank.matched.sum()), "steps": len(rank.ends)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with usage.Scope() as scope:
        result = build(Path("data"), args.recipe, args.out)
    receipt.write(args.out / "usage.json", scope.report())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
