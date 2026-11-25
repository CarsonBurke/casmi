"""Extend signed Spec2FP lists with fit-only measured same-formula rivals."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.chem import MORGAN_BITS
from casmi.fingerprint_bits import _bits, _popcount
from casmi.inverse.fingerprint import FP_DIM
from casmi.spec2fp.fingerprints import BITS
from scripts.analog_ctx.coverage import checked
from scripts.analog_ctx.train_refs import NEGATIVES
from scripts.spec2fp.pack import CONTRAST, STRATA, contrast_lists, stamp
from scripts.spec2fp.population import ANNOTATED, GUARD, KEY_ARCHIVE

WIDTH = 16
PUBLIC = STRATA[:2]
PACK_INPUTS = ("groups.parquet", "group_owner.npy", "group_start.npy", "group_count.npy",
               "formula.npy", "fingerprint.npy", "contrast_group.npy", "contrast_target.npy")


@njit(cache=True)
def nearest_rivals(fp, owner_key, owner_formula, bucket_offsets, bucket_owners, anchors, width):
    """Top exact same-formula binary Morgan r2 rivals, tied by increasing owner row."""
    count = np.empty(len(fp), dtype=np.int32)
    for owner in range(len(fp)):
        count[owner] = _bits(fp[owner])
    target = np.full((len(anchors), width), -1, dtype=np.int32)
    similarity = np.zeros(len(anchors), dtype=np.float32)
    best = np.empty(width - 1, dtype=np.float64)
    compared = 0
    for q, owner in enumerate(anchors):
        target[q, 0] = owner
        best[:] = -1
        formula = owner_formula[owner]
        for k in range(bucket_offsets[formula], bucket_offsets[formula + 1]):
            rival = bucket_owners[k]
            if owner_key[rival] == owner_key[owner]:
                continue
            compared += 1
            inter = 0
            for word in range(fp.shape[1]):
                inter += int(_popcount(fp[owner, word] & fp[rival, word]))
            union = count[owner] + count[rival] - inter
            sim = inter / union if union > 0 else 0.0
            at = width - 2
            if sim <= best[at]:
                continue
            while at > 0 and sim > best[at - 1]:
                best[at] = best[at - 1]
                target[q, at + 1] = target[q, at]
                at -= 1
            best[at] = sim
            target[q, at + 1] = rival
        similarity[q] = max(0.0, best[0])
    return target, similarity, compared


def checked_pack(pack: Path) -> tuple[dict, dict]:
    manifest = pack / "pack.json"
    binding = receipt.file_digest(manifest)
    metadata = json.loads(manifest.read_text())
    verified = json.loads(pack.with_suffix(".verified.json").read_text())
    if metadata["format"] != 1 or metadata["bits"] != BITS or verified["pack"] != binding:
        raise ValueError("the verified resident pack has the wrong identity or fingerprint layout")
    if any(stamp(pack / field) != verified["stamps"].get(field) for field in PACK_INPUTS):
        raise ValueError("an audited resident pack input changed since its verification")
    return metadata, binding


def unique_roster_anchors(groups: pl.DataFrame, members: pl.DataFrame, native_groups: np.ndarray) -> pl.DataFrame:
    public = (groups.filter(pl.col("stratum").is_in(PUBLIC))
              .join(members.select("owner", "metric_key", "formula"), on="owner", validate="m:1")
              .sort("group"))
    native = public.filter(pl.col("group").is_in(pl.Series(native_groups).implode()))
    dedup = ["stratum", "metric_key"]
    if len(native) != len(native_groups) or native.select(dedup).is_duplicated().any():
        raise ValueError("native lists do not have unique guarded public anchors")
    return (public.join(native.select(dedup), on=dedup, how="anti")
            .unique(dedup, keep="first", maintain_order=True).sort("stratum", "group"))


def measured_lists(groups: pl.DataFrame, members: pl.DataFrame, packed: np.ndarray, native_groups: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray, dict]:
    # One physical representative per (formula, competition identity) and deterministic owner-row ties.
    owner_formula = np.unique(members["formula"].fill_null("").to_numpy(), return_inverse=True)[1].astype(np.int32)
    owner_key = np.unique(members["metric_key"].to_numpy(), return_inverse=True)[1].astype(np.int32)
    admissible = members.filter(pl.col("known_formula"))
    representative = admissible.unique(["formula", "metric_key"], keep="first", maintain_order=True)["owner"].to_numpy()
    bucket = owner_formula[representative]
    order = np.argsort(bucket, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(bucket, minlength=int(owner_formula.max()) + 1), dtype=np.int64)]
    anchors = unique_roster_anchors(groups, members, native_groups)
    anchors = anchors.join(admissible.select("owner"), on="owner", how="semi", maintain_order="left")
    anchor_owner = anchors["owner"].to_numpy()
    # Only the packed r2 bit family is contiguous in working memory. The full bit bank remains mmap-backed.
    start, end = FP_DIM // 8, (FP_DIM + MORGAN_BITS) // 8
    morgan = np.ascontiguousarray(packed[:len(members), start:end]).view(np.uint64)
    rows, nearest, compared = nearest_rivals(
        morgan, owner_key, owner_formula, offsets, representative[order], anchor_owner, WIDTH,
    )
    keep = rows[:, 1] >= 0
    strata = {}
    for label in PUBLIC:
        stratum = anchors["stratum"].to_numpy() == label
        retained = keep & stratum
        counts = (rows[retained] >= 0).sum(1) - 1
        strata[label] = {
            "anchors_considered": int(stratum.sum()),
            "measured_rows": int(retained.sum()),
            "measured_rivals": int(counts.sum()),
            "measured_rivals_histogram": np.bincount(counts, minlength=WIDTH)[1:].tolist(),
            "nearest_r2_ge_06": int((nearest[retained] >= .6).sum()),
            "nearest_r2_ge_08": int((nearest[retained] >= .8).sum()),
            "nearest_r2_median": float(np.median(nearest[retained])) if retained.any() else None,
        }
    return anchors["group"].to_numpy()[keep].astype(np.int32), rows[keep], {
        "strata": strata, "evaluated_measured_pairs": compared,
        "eligible_measured_owners": len(admissible), "formula_representatives": len(representative),
    }


def audit_groups(pack: Path, metadata: dict, population: Path, pop: dict,
                 guard: dict, data: Path) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray]:
    groups = pl.read_parquet(pack / "groups.parquet")
    group_owner = np.load(pack / "group_owner.npy", mmap_mode="r")
    counts = groups["spec_row"].list.len().to_numpy()
    if (not np.array_equal(groups["group"], np.arange(len(groups)))
            or not np.array_equal(groups["owner"], group_owner)
            or not np.array_equal(counts, np.load(pack / "group_count.npy", mmap_mode="r"))
            or not np.array_equal(np.cumsum(counts, dtype=np.int64) - counts,
                                  np.load(pack / "group_start.npy", mmap_mode="r"))
            or (counts < 1).any() or counts.sum() != metadata["scans"]
            or {s: groups.filter(pl.col("stratum") == s).height for s in STRATA} != metadata["strata"]):
        raise ValueError("resident group starts, lengths or physical structure indices disagree")
    mapped = groups.select("owner", "mol_id").unique().sort("owner")
    if (not np.array_equal(mapped["owner"], np.arange(metadata["owners"]))
            or mapped["mol_id"].n_unique() != metadata["owners"]):
        raise ValueError("each resident owner row must name exactly one physical structure")
    known = pl.read_parquet(checked(data / KEY_ARCHIVE, guard["inputs"][KEY_ARCHIVE]),
                           columns=["mol_id", "metric_key", "formula"])
    if not np.array_equal(known["mol_id"], np.arange(len(known))):
        raise ValueError("the metric identity archive no longer follows physical owner ordinals")
    members = mapped.join(known, on="mol_id", how="left", validate="1:1", maintain_order="left")
    if members["metric_key"].null_count() or (members["metric_key"].str.len_bytes() != 14).any():
        raise ValueError("resident structures lack a corrected competition metric key")
    held = pl.read_parquet(checked(data / GUARD / "outer-keys.parquet", guard["outputs"]["outer-keys.parquet"]))["metric_key"]
    selected = np.load(checked(data / GUARD / "selection-scans.npy", guard["outputs"]["selection-scans.npy"]))
    scan_meta = "corpus/spectra_store/meta.parquet"
    selected_owner = pl.read_parquet(checked(data / scan_meta, guard["inputs"][scan_meta]),
                                     columns=["mol_id"])["mol_id"].gather(selected)
    excluded = pl.concat([held, known["metric_key"].gather(selected_owner.unique())]).unique()
    if members["metric_key"].is_in(excluded.implode()).any():
        raise ValueError("a resident owner has a held-out or internal selection metric key")

    fit = pl.read_parquet(checked(population / "fit.parquet", pop["outputs"]["fit.parquet"]),
                          columns=["spec_row", "mol_id", "stratum", "pack_mol"])
    physical = groups.select("spec_row", "mol_id", "stratum").explode("spec_row")
    if (physical["spec_row"].n_unique() != metadata["scans"]
            or physical.join(fit, on=physical.columns, how="anti").height):
        raise ValueError("a resident group has an out-of-fit or repeated physical scan")
    archive_rows = fit.select("mol_id", "pack_mol").unique()
    mapped_formulas = members.join(archive_rows, on="mol_id", validate="1:1", maintain_order="left")
    formula_path = data / ANNOTATED / "m_formula.npy"
    if stamp(formula_path) != pop["writer_pack"]["arrays"]["m_formula"]:
        raise ValueError("the annotated formula archive changed since its population audit")
    formula = np.load(pack / "formula.npy", mmap_mode="r")
    if not np.array_equal(formula, np.load(formula_path, mmap_mode="r")[mapped_formulas["pack_mol"].to_numpy()]):
        raise ValueError("the resident formula vectors disagree with the signed formula archive")
    members = members.with_columns(known_formula=pl.Series((formula >= 0).all(1) & (formula > 0).any(1))
                                   & members["formula"].is_not_null() & (members["formula"].str.len_bytes() > 0))
    return groups, members, group_owner


def audit_native(pack: Path, metadata: dict, groups: pl.DataFrame, group_owner: np.ndarray, data: Path,
                 guard: dict, pop: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    binding = metadata["contrast_lists"]
    path = checked(data / CONTRAST / "training-refs.json", binding)
    refs = json.loads(path.read_text())
    plan_binding = refs["inputs"]["negative_plan"]
    checked(data / NEGATIVES / "slots.npz", plan_binding)
    plan = json.loads((data / NEGATIVES / "plan.json").read_text())
    if plan["plan_sha256"] != plan_binding["sha256"]:
        raise ValueError("the original contrastive lists reference a different served-composition plan")

    native_groups = np.load(pack / "contrast_group.npy", mmap_mode="r")
    native_targets = np.load(pack / "contrast_target.npy", mmap_mode="r")
    if (native_groups.shape != (metadata["contrast_rows"],) or native_groups.dtype != np.int32
            or native_targets.shape != (len(native_groups), WIDTH) or native_targets.dtype != np.int32
            or (native_groups < 0).any() or (native_groups >= len(group_owner)).any()
            or not np.array_equal(native_targets[:, 0], group_owner[native_groups])):
        raise ValueError("native roster anchors and targets disagree with the resident input")
    lists, _, removed = contrast_lists(data, groups, guard, pop)
    negative_smiles = lists["smiles"].list.slice(1).explode(empty_as_null=False).unique(maintain_order=True)
    ordinals = {drawing: metadata["owners"] + i for i, drawing in enumerate(negative_smiles)}
    if (not np.array_equal(native_groups, lists["group"])
            or len(ordinals) != metadata["negative_drawings"]
            or removed != metadata["removed_contrast_candidates"]):
        raise ValueError("the native roster differs from its signed source list")
    for packed, draws in zip(native_targets, lists["smiles"], strict=True):
        expected = [ordinals[s] for s in draws[1:]]
        if not np.array_equal(packed[1:len(draws)], expected) or (packed[len(draws):] != -1).any():
            raise ValueError("a native rival no longer addresses its original bit row")
    return native_groups, native_targets, plan_binding


def build(data: Path, pack: Path, population: Path, out: Path) -> dict:
    metadata, binding = checked_pack(pack)
    pop_path = checked(population / "population.json", metadata["population"])
    pop = json.loads(pop_path.read_text())
    guard = json.loads(checked(data / GUARD / "manifest.json", pop["guard"]).read_text())
    groups, members, group_owner = audit_groups(pack, metadata, population, pop, guard, data)
    native_groups, native_targets, negative_plan = audit_native(pack, metadata, groups, group_owner, data, guard, pop)
    packed = np.load(pack / "fingerprint.npy", mmap_mode="r")
    if packed.dtype != np.uint8 or packed.shape != (metadata["owners"] + metadata["negative_drawings"], BITS // 8):
        raise ValueError("the resident fingerprint page has the wrong layout or owner count")
    measured_groups, measured_targets, geometry = measured_lists(groups, members, packed, native_groups)
    if not np.array_equal(group_owner[measured_groups], measured_targets[:, 0]):
        raise ValueError("a measured contrast anchor no longer addresses its physical spectrum group")
    combined_groups = np.concatenate((native_groups, measured_groups))
    combined_targets = np.concatenate((native_targets, measured_targets))
    if len(np.unique(combined_groups)) != len(combined_groups):
        raise ValueError("a resident group would be sampled more than once")
    outputs = {}
    stamps = {}
    for name, value in (("contrast_group.npy", combined_groups), ("contrast_target.npy", combined_targets)):
        path = out / name
        np.save(path, value, allow_pickle=False)
        outputs[name] = receipt.file_digest(path)
        stamps[name] = stamp(path)
    measured_start = len(native_groups)
    for label, stats in geometry["strata"].items():
        stats["native_rows"] = int((groups["stratum"].gather(native_groups) == label).sum())
        measured_end = measured_start + stats["measured_rows"]
        stats["measured_slice"] = [measured_start, measured_end]
        measured_start = measured_end
    return {
        "format": 1, "pack": binding, "guard": pop["guard"], "population": metadata["population"],
        "native_binding": metadata["contrast_lists"], "negative_plan": negative_plan, "native_lists": len(native_groups),
        "measured_rows": len(measured_groups), "rows": len(combined_groups), **geometry,
        "outputs": outputs, "stamps": stamps, "sources": receipt.source_digests(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--population", type=Path, help="defaults to population/ beside the resident fit pack")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".v2-lists-") as scratch:
        stage = Path(scratch) / "lists"
        stage.mkdir()
        with usage.Scope() as scope:
            report = build(args.data.resolve(), args.pack, args.population or args.pack.parent / "population", stage)
        report["usage"] = scope.report()
        receipt.write(stage / "lists.json", report)
        stage.rename(args.out)
    print(json.dumps({k: v for k, v in report.items() if k not in ("outputs", "stamps", "sources")}, indent=2))


if __name__ == "__main__":
    main()
