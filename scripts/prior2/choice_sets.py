"""Build shared, equal-probability formula choice sets for two guarded prior heads."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.isomers import RADICAL, IsomerStore
from casmi.prior2.packed_store import PackedStore
from casmi.roster import TRAIN_EXCLUDE
from scripts.prior2.admit import guard_rows, multicycle, scaffold_values

HEADS = ("plant", "measurement")


def source_rows(admitted):
    manifest = json.loads((admitted / "admission.json").read_text())
    for name, expected in manifest["outputs"].items():
        if receipt.file_digest(admitted / name) != expected:
            raise ValueError(f"admitted file changed: {name}")
    raw = pl.read_parquet(admitted / "lotus.parquet")
    # Split by complete publication ID, after source DOI/Wikidata deduplication.
    publications = (
        raw.select("reference").unique().sort("reference")
        .with_columns(held=pl.col("reference").hash(seed=0) % 10 == 0)
    )
    plant = (
        raw.join(publications, on="reference", validate="m:1")
        .with_columns(weight=1 / pl.len().over("reference"))
        .group_by("row", "tgroup", "held").agg(pl.col("weight").sum())
    )
    measurements = (
        pl.read_parquet(admitted / "measurement.parquet").select("lib", "row", "tgroup").unique()
        .select("row", "tgroup", (pl.col("lib") == "riken").alias("held"), pl.lit(1.0).alias("weight"))
    )
    return {"plant": plant.sort("row", "held"), "measurement": measurements.sort("row", "held")}, {
        "plant_holdout_reference_count": int(publications["held"].sum()),
        "plant_eligible_reference_count": len(publications),
        "measurement_fit_source": "massbank",
        "measurement_holdout_source": "riken",
    }


def outer_masks(path):
    return (
        np.load(path / "held-skeletons.npy"),
        np.load(path / "held-fp.npy"),
        pl.read_parquet(path / "held-cores.parquet")["scaffold"],
    )


def inner_masks(data, store, packed_reader, base, rows, workers):
    skeletons, fps, cores = base
    drawings = pl.DataFrame({"smiles": store.smiles(rows)}).filter(multicycle("smiles"))
    calibration_cores = scaffold_values(data, drawings["smiles"].to_list(), workers).filter(multicycle("scaffold"))
    return (
        np.union1d(skeletons, store.skel[rows]),
        np.unique(np.concatenate([fps, packed_reader.take(rows)]), axis=0),
        pl.concat([cores, calibration_cores["scaffold"]]).unique(),
    )


def group_candidates(store, roles, group):
    lo = store.group_off[group]
    rows = np.arange(lo, lo + store.group_rep[group], dtype=np.int64)
    keep = ((roles[rows] & TRAIN_EXCLUDE) == 0) & ((store.flags[rows] & RADICAL) == 0)
    return rows[keep]


def draw_controls(data, store, roles, masks, groups, width, workers, rng, packed_reader):
    accepted = defaultdict(list)
    seen = defaultdict(set)
    pending = list(groups)
    checked = 0
    rounds = 0
    while pending:
        proposals = {}
        for group in pending:
            allowed = group_candidates(store, roles, group)
            used = seen[group]
            if used:
                allowed = allowed[~np.isin(allowed, np.fromiter(used, dtype=np.int64))]
            count = min(len(allowed), max(8, (width + 1 - len(accepted[group])) * 2))
            if count:
                proposals[group] = rng.choice(allowed, size=count, replace=False, shuffle=True)
        if not proposals:
            break
        all_rows = np.unique(np.concatenate(list(proposals.values())))
        good = guard_rows(data, store, all_rows, roles, masks, workers, packed_reader) == 0
        checked += len(all_rows)
        rounds += 1
        pending = []
        for group, proposed in proposals.items():
            seen[group].update(proposed.tolist())
            accepted[group].extend(proposed[good[np.searchsorted(all_rows, proposed)]].tolist())
            if len(accepted[group]) < width + 1:
                pending.append(group)
    return {group: np.asarray(rows[:width + 1], dtype=np.int64) for group, rows in accepted.items()}, {
        "examined_controls": checked, "sampling_rounds": rounds,
    }


def write_choices(path, frame, available_by_formula, width=None):
    alternatives = []
    weights = []
    groups = []
    for case, group, weight in frame.select("row", "tgroup", "weight").iter_rows():
        available = available_by_formula.get(group)
        if available is None:
            continue
        rivals = available[available != case]
        if len(rivals):
            alternatives.append(np.r_[case, rivals if width is None else rivals[:width]])
            weights.append(weight)
            groups.append(group)
    if not weights:
        raise ValueError(f"no case in {path} has an eligible rival")
    np.savez(
        path, rows=np.concatenate(alternatives),
        offsets=np.r_[0, np.cumsum(np.fromiter(map(len, alternatives), dtype=np.int64))],
        weights=np.asarray(weights), groups=np.asarray(groups, dtype=np.int64),
    )
    return len(weights)


def group_widths(frame, store):
    return frame.with_columns(pl.Series("width", store.group_rep[frame["tgroup"].to_numpy()]))


def calibration_sample(frame, store, requested, rng):
    frame = group_widths(frame, store).sort("row")
    width = pl.col("width")
    # Fixed-width strata preserve very large and very small formula buckets.
    bands = (width <= 100, width.is_between(101, 500), width.is_between(501, 2500), width > 2500)
    parts = []
    for band in bands:
        subset = frame.filter(band)
        if subset.is_empty():
            continue
        count = min(requested, len(subset))
        take = np.sort(rng.choice(len(subset), count, replace=False))
        # Horvitz weighting preserves the population represented by each bin.
        parts.append(subset[take].with_columns(pl.col("weight") * (len(subset) / count)))
    return pl.concat(parts).drop("width")


def build(data, admitted, out, workers, width, cal_per_band):
    store = IsomerStore.open(data / "e2s/isomers", unmasked=True)
    roles_path = "roster/v2/roles.npy"
    catalogue_path = "e2s/isomers/meta.json"
    admission_inputs = json.loads((admitted / "admission.json").read_text())["inputs"]
    for name in (roles_path, catalogue_path):
        if receipt.file_digest(data / name) != admission_inputs[name]:
            raise ValueError(f"choice set input differs from admission: {name}")
    roles = np.load(data / roles_path, mmap_mode="r")
    packed_reader = PackedStore(store.path / "fp.npy", workers)
    populations, summary = source_rows(admitted)
    held = {name: table.filter("held") for name, table in populations.items()}
    held_rows = np.unique(np.concatenate([table["row"].to_numpy() for table in held.values()]))
    base = outer_masks(admitted)
    masks = inner_masks(data, store, packed_reader, base, held_rows, workers)

    candidates = {name: table.filter(~pl.col("held")) for name, table in populations.items()}
    rows = np.unique(np.concatenate([table["row"].to_numpy() for table in candidates.values()]))
    veto = guard_rows(data, store, rows, roles, masks, workers, packed_reader)
    keep = pl.Series(rows[veto == 0])
    train = {name: table.filter(pl.col("row").is_in(keep.implode())) for name, table in candidates.items()}
    groups = np.unique(np.concatenate([table["tgroup"].to_numpy() for table in train.values()]))
    rng = np.random.default_rng(0)
    sampled, controls_report = draw_controls(
        data, store, roles, masks, groups, width, workers, rng, packed_reader
    )
    calibration = {head: calibration_sample(held[head], store, cal_per_band, rng) for head in HEADS}
    cal_groups = np.unique(np.concatenate([table["tgroup"].to_numpy() for table in calibration.values()]))
    by_group = {group: group_candidates(store, roles, group) for group in cal_groups}
    cal_rows = np.unique(np.concatenate(list(by_group.values())))
    eligible = guard_rows(data, store, cal_rows, roles, base, workers, packed_reader) == 0
    full = {group: rows[eligible[np.searchsorted(cal_rows, rows)]] for group, rows in by_group.items()}
    kept_count = {}
    for head in HEADS:
        kept_count[head] = {
            "pre_calibration_veto": len(candidates[head]), "eligible_fit_cases": len(train[head]),
            "fit_sets": write_choices(out / f"{head}-fit.npz", train[head], sampled, width),
            "calibration_sample": len(calibration[head]),
            "calibration_sets": write_choices(out / f"{head}-held.npz", calibration[head], full),
        }
    return summary | controls_report | {
        "populations": kept_count, "held_representatives": len(held_rows),
        "calibration_roster_rows": len(cal_rows), "controls_per_case": width,
        "admission": receipt.file_digest(admitted / "admission.json"),
        "outputs": {path.name: receipt.file_digest(path) for path in sorted(out.iterdir())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("admitted", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--controls", type=int, default=16)
    parser.add_argument("--calibration-per-band", type=int, default=24)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if min(args.controls, args.calibration_per_band) < 1:
        raise ValueError("choice-set size and calibration sample must be positive")
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".choices-") as stage:
        staging = Path(stage)
        with usage.Scope(whole=True, interval=.05) as scope:
            result = build(args.data.resolve(), args.admitted, staging, args.workers, args.controls, args.calibration_per_band)
        io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
        receipt.write(staging / "choices.json", result | {
            "source": receipt.file_digest(Path(__file__)), "scope": scope.report(), "process": usage.process(),
            "read_bytes": int(io["read_bytes"]), "write_bytes": int(io["write_bytes"]),
        })
        staging.rename(args.out)


if __name__ == "__main__":
    main()
