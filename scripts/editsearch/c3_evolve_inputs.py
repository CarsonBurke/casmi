"""Read the sealed C3 query and seed pools for guarded fragment crossover."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from scripts.editsearch.c3_inputs import PANELS, SEED_FIELDS, SIZES, TRAINING_COPIES

KEY = ["panel", "qid"]
ANCHOR_SOURCES = ("db", "writer")
ANALOG_SOURCES = ("analog_any", "analog_delta")
WRITER_SOURCES = ("writer", "writer_guided")
SOURCES = ANCHOR_SOURCES + ("writer_guided",) + ANALOG_SOURCES


@dataclass(frozen=True)
class SeedPools:
    queries: pl.DataFrame
    seeds: pl.DataFrame
    guard_keys: pl.DataFrame
    guard_rows: np.ndarray
    audit: dict

    @property
    def anchor(self) -> pl.DataFrame:
        """The existing DB and unguided writer issuance control."""
        return self.seeds.filter(pl.col("source").is_in(ANCHOR_SOURCES))

    @property
    def parents(self) -> pl.DataFrame:
        """Eligible rows from every source, retaining ranks within each lane."""
        return self.seeds.filter("seed_ok")


def _binding(path: Path) -> dict:
    return {"path": str(path.resolve()), **receipt.file_digest(path)}


def _verified_output(root: Path, stage: dict, name: str) -> Path:
    path = root / name
    if stage["outputs"].get(name) != _binding(path):
        raise ValueError(f"C3 receipt does not bind {path}")
    return path


def _validate_pools(queries: pl.DataFrame, seeds: pl.DataFrame, guard: pl.DataFrame, blocked: np.ndarray) -> None:
    sizes = dict(queries.group_by("pool").len().iter_rows())
    panels = {"np500": "np500", "z_np": "clean_z", "z_other": "clean_z"}
    if (sizes != SIZES or queries.select(KEY).is_duplicated().any()
            or any(queries.select(*KEY, "formula", "spectra").null_count().row(0))
            or any(panel != panels[pool] for panel, pool in queries.select("panel", "pool").unique().iter_rows())):
        raise ValueError("C3 query roster differs from the guarded benchmark")
    if seeds.schema != SEED_FIELDS or any(
        seeds.select(*KEY, "source", "rank", "smiles", "mkey", "formula", "score", "seed_ok").null_count().row(0)
    ):
        raise ValueError("C3 seed schema contains missing or incompatible fields")
    if (guard.schema != {"mkey": pl.String} or guard["mkey"].null_count()
            or blocked.ndim != 1 or blocked.dtype.kind not in "iu"):
        raise ValueError("C3 embargo contains invalid keys or scan rows")
    linked = seeds.join(queries.select(*KEY, "formula", "spectra"), on=KEY, how="left", suffix="_query", validate="m:1")
    if (linked["formula_query"].null_count() or seeds.select(*KEY, "source", "mkey").is_duplicated().any()
            or seeds.filter(~pl.col("source").is_in(SOURCES) | ~pl.col("score").is_finite()
                            | ~pl.col("mkey").str.contains(r"^[A-Z]{14}$") | (pl.col("rank") < 1)).height):
        raise ValueError("C3 seeds have invalid query, source, rank or identity")
    fixed = linked.filter(pl.col("source").is_in((*ANCHOR_SOURCES, "writer_guided")))
    if ((fixed["formula"] != fixed["formula_query"]).any()
            or linked.filter((pl.col("source") == "analog_delta") & (pl.col("formula") == pl.col("formula_query"))).height):
        raise ValueError("C3 seed formula disagrees with its source lane")
    held = seeds["mkey"].is_in(guard["mkey"].implode())
    if ((seeds["seed_ok"] & held).any()
            or seeds.filter(~pl.col("seed_ok") & ~pl.col("source").is_in(WRITER_SOURCES)).height):
        raise ValueError("C3 seed eligibility crosses the metric-key embargo")
    analogs = linked.filter(pl.col("source").is_in(ANALOG_SOURCES))
    if (any(analogs.select("lib_row", "query_row", "mol_id").null_count().row(0))
            or np.isin(analogs["lib_row"].to_numpy(), blocked).any()
            or analogs.filter(~pl.col("spectra").list.contains(pl.col("query_row"))).height):
        raise ValueError("C3 analog seed crosses the physical acquisition embargo")
    quarantined = queries.filter((pl.col("panel") == "clean_z") & pl.col("qid").is_in(list(TRAINING_COPIES)))
    for qid, scans in quarantined.select("qid", "spectra").iter_rows():
        if set(scans).intersection(TRAINING_COPIES[qid]):
            raise ValueError("Quarantined clean-z scans remain in the query bags")
    if fixed.filter((pl.col("panel") == "clean_z") & pl.col("qid").is_in(list(TRAINING_COPIES))).height:
        raise ValueError("Archived seeds still use quarantined clean-z bags")


def load_seed_pools(root: Path) -> SeedPools:
    """Verify the archived C3 inputs and retain the full query denominator."""
    root = root.resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for stage in ("panels", "analogs", "db", "writer"):
        path = root / f"{stage}.json"
        if manifest["inputs"].get(str(path.resolve())) != receipt.file_digest(path):
            raise ValueError(f"C3 seal does not bind {path}")
    panels = json.loads((root / "panels.json").read_text())
    queries_path = _verified_output(root, manifest, "queries.parquet")
    if panels["outputs"].get(queries_path.name) != manifest["outputs"][queries_path.name]:
        raise ValueError("C3 seal and embargo bind different query bags")
    guard_path = _verified_output(root, panels, "guard_keys.parquet")
    blocked_path = _verified_output(root, panels, "guard_rows.npy")
    queries = pl.read_parquet(queries_path)
    seeds = pl.read_parquet(_verified_output(root, manifest, "seeds.parquet"))
    guard_keys = pl.read_parquet(guard_path)
    guard_rows = np.load(blocked_path, mmap_mode="r", allow_pickle=False)
    _validate_pools(queries, seeds, guard_keys, guard_rows)
    counts = (seeds.group_by("panel", "source").agg(rows=pl.len(), parent_rows=pl.col("seed_ok").sum(),
                                                    queries=pl.col("qid").n_unique())
              .sort("panel", "source").to_dicts())
    audit = {
        "source_manifest": _binding(manifest_path),
        "query_counts": dict(queries.group_by("pool").len().sort("pool").iter_rows()),
        "source_counts": counts,
        "guard_keys": guard_keys.height,
        "guard_rows": len(guard_rows),
        "writer_analog": {"admitted": False, "source_available_to_search": "guarded lossless writer archives"},
    }
    return SeedPools(queries, seeds, guard_keys, guard_rows, audit)


def audit_writer_analog(data: Path, pools: SeedPools, *, version: int = 1) -> dict:
    """Check the writer's physical carrier bank and active slots against the signed C3 embargo."""
    run = data / "tmp/writer_analog_20261124"
    newer = version == 2
    store = run / ("analog_store_v3" if newer else "analog_store")
    pack = data / "tmp/writer_lossless_20261123/wpack2_p128"
    checkpoint = run / "runs" / ("analog_v2" if newer else "analog_s0") / "best.pt"
    molecules = pl.read_parquet(pack / "molecules.parquet", columns=["key"])
    spectra = pl.read_parquet(pack / "spectra.parquet", columns=["mol", "spec_id"])
    owner = np.load(pack / "s_mol.npy", mmap_mode="r")
    role = np.load(pack / "s_role.npy", mmap_mode="r")
    clean_lib = np.load(store / "clean_lib.npy", mmap_mode="r")
    length = np.load(store / "m_canon_len.npy", mmap_mode="r")
    train_neighbours = np.load(store / "train_nb.npy", mmap_mode="r")
    if (len(molecules) != len(clean_lib) or len(molecules) != len(length) or len(molecules) != len(train_neighbours)
            or len(spectra) != len(role) or not np.array_equal(owner, spectra["mol"].to_numpy())):
        raise ValueError("Writer-analog donor metadata uses a different pack row domain")
    # The carrier builder only uses scans whose role is exactly ROLE_TRAIN.
    key_held = molecules["key"].is_in(pools.guard_keys["mkey"].implode()).to_numpy()
    blocked = (role == 1) & np.isin(spectra["spec_id"].to_numpy(), pools.guard_rows) & clean_lib[owner]
    blocked_owners = np.unique(owner[blocked])
    forbidden = key_held.copy()
    forbidden[blocked_owners] = True
    fit_molecules = np.bincount(owner[(role & 1) > 0], minlength=len(molecules)) > 0
    fit_lists_with_forbidden_donors = 0
    for start in range(0, len(train_neighbours), 4096):
        part = train_neighbours[start:start + 4096]
        tainted = (forbidden[part.clip(min=0)] & (part >= 0)).any(axis=1)
        fit_lists_with_forbidden_donors += int((tainted & fit_molecules[start:start + len(part)]).sum())
    panels = {}
    for panel in (*PANELS, "eval") if newer else PANELS:
        reference = store / "eval_analogs" / f"{panel}.parquet"
        refs = pl.read_parquet(reference, columns=["qid", "nb_mol"])
        if panel in PANELS:
            qids = pools.queries.filter(pl.col("panel") == panel)["qid"].sort()
            if not refs["qid"].cast(qids.dtype).sort().equals(qids):
                raise ValueError(f"Writer-analog contexts bind another {panel} query roster")
        tainted = []
        for qid, neighbours in refs.iter_rows():
            neighbours = np.asarray(neighbours, dtype=np.int64)
            neighbours = neighbours[neighbours >= 0]
            offsets = neighbours[(length[neighbours] > 0) & (length[neighbours] <= 128)][:4]
            if forbidden[offsets].any():
                tainted.append(qid)
        arms = run / ("stage2_v2_c3" if newer else "stage2_c3")
        archives = {mode: arms / (mode if newer else f"analog_{mode}") / f"{panel}_w0p00.npz"
                    for mode in ("mixed", "none")}
        panels[panel] = {
            "archives": {mode: {"path": str(path), "present": path.is_file()} for mode, path in archives.items()},
            "donor_list": _binding(reference),
            "queries": refs.height,
            "queries_with_forbidden_donor": sorted(tainted),
        }
    static = ["clean_lib.npy", "cc_off.npy", "cc_mz.npy", "cc_w.npy"]
    carrier_matches_v1 = ({name: receipt.file_digest(store / name) == receipt.file_digest(run / "analog_store" / name)
                           for name in static} if newer else {})
    return {
        "admitted": False,
        "reason": "Carrier-bank admission cannot certify fit dependencies; C3-withheld scans are counted below.",
        "checkpoint": _binding(checkpoint) if newer else str(checkpoint),
        "donor_store": str(store),
        "carrier_matches_v1": carrier_matches_v1,
        "donor_reference_keys_held": int((clean_lib & key_held).sum()),
        "donor_reference_scans_held": int(blocked.sum()),
        "donor_owners_with_held_scans": len(blocked_owners),
        "eligible_random_donors_with_held_scans": int((clean_lib & forbidden).sum()),
        "pack_train_lists_with_forbidden_donor": fit_lists_with_forbidden_donors,
        "donor_inputs": [_binding(path) for path in (
            *(pack / name for name in ("molecules.parquet", "spectra.parquet", "s_mol.npy", "s_role.npy")),
            *(store / name for name in ("clean_lib.npy", "m_canon_len.npy", "train_nb.npy")),
        )],
        "panels": panels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit-writer-analog", type=Path, metavar="DATA", help="Audit the existing writer-analog donor archive.")
    parser.add_argument("--writer-analog-version", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    pools = load_seed_pools(args.inputs)
    audit = pools.audit
    if args.audit_writer_analog is not None:
        audit["writer_analog"] = audit_writer_analog(args.audit_writer_analog, pools, version=args.writer_analog_version)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, audit)


if __name__ == "__main__":
    main()
