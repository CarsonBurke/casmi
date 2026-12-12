"""Bind opt-in scan selection to the existing signed, owner-quarantined training roster."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from itertools import batched
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.v32.input import bag_to_serve_scans, load_test_bags
from casmi.v33.scan_fusion import scan_evidence, select_scans
from casmi.v33.serve_pipeline import ServeSpectraPacker
from scripts.v33 import training_slates as train

POLICY = "coverage-v1"
# CPU 36292, immutable fold-1 input and strongest-128 rows. A different
# choice of scans must have a separate policy, including for equal precursors.
ORDINALS = "3bc70251b8c1e099d802a44905f541cb97268656bd060e9508b1436920feba18"


def ordinal_digest(pairs) -> str:
    return hashlib.sha256(json.dumps(list(pairs), separators=(",", ":")).encode()).hexdigest()


def signed_plan() -> dict:
    """The treatment changes only selection. All input assets stay in the original root."""
    from scripts.v33.augment_acquisitions_plan import GUARD
    from scripts.v33.profile_training_export import PLAN, TOTAL

    path = train.ROOT / "plan.json"
    train._check_hash(path, PLAN)
    plan = json.loads(path.read_bytes())
    require(
        "scan_selection" not in plan and plan["n_queries"] == TOTAL and plan["allow_promotion"] is False,
        "unexpected baseline scan plan",
    )
    return dict(
        plan, scan_selection=POLICY, base_plan_sha256=PLAN, guard_sha256=GUARD, ordinals_sha256=ORDINALS
    )


def _match_rows(raw: PackedSpectra, rows: np.ndarray, saved: PackedSpectra, start: int) -> None:
    """Require matching observations including energies, intensities and metadata at equal m/z."""
    end = start + len(rows)
    sizes = raw.off[rows + 1] - raw.off[rows]
    off = saved.off[start : end + 1]
    require(len(off) == len(rows) + 1 and np.array_equal(np.diff(off), sizes), "changed scan sizes")
    peaks = np.arange(off[0], off[-1]) + np.repeat(raw.off[rows] - off[:-1], sizes)
    for field in fields(PackedSpectra):
        name = field.name
        if name == "off":
            continue
        a, b = getattr(raw, name), getattr(saved, name)
        if a is None:
            require(b is None, f"unexpected scan field {name}")
            continue
        require(b is not None and a.dtype == b.dtype, f"changed scan dtype {name}")
        if name in ("mz", "w", "feat"):
            expected, actual = a[peaks], b[off[0] : off[-1]]
        else:
            expected, actual = a[rows], b[start:end]
        require(
            expected.shape == actual.shape and expected.tobytes() == actual.tobytes(),
            f"coverage-v1 selected rows differ from exported {name}",
        )


def source_ordinals(panel: pl.DataFrame, raw_path: Path, saved: PackedSpectra) -> dict[str, list[int]]:
    """Recover original row ordinals independently of the exported candidate and score data.

    Every measurement in the signed fold-1 raw table survives sanitizing and
    packing. Refuse a dropped or duplicated acquisition instead of guessing
    its ordinal from precursor mass. This also covers bags with empty slates.
    """
    bags = load_test_bags(raw_path)
    require([q.molecule_id for q in bags] == panel["id"].to_list(), "coverage input roster changed")
    counts = dict(panel.select("id", pl.col("scan_ids").list.len()).iter_rows())
    packer = ServeSpectraPacker()
    out = {}
    start = 0
    for batch in batched(bags, 32):
        scans = [bag_to_serve_scans(q) for q in batch]
        raw, ids, _, _ = packer.pack_chunk(scans, max_scans_per_bag=max(map(len, scans)))
        selected = []
        for q, rows in zip(batch, ids, strict=True):
            uid = q.molecule_id
            require(uid not in out and len(rows) == counts[uid] > 0, "ambiguous source scan ordinals")
            local = (
                select_scans(scan_evidence(raw, rows), 4, primary=0)
                if len(rows) > 4
                else np.arange(len(rows))
            )
            out[uid] = local.tolist()
            selected.append(rows[local])
        take = np.concatenate(selected)
        _match_rows(raw, take, saved, start)
        start += len(take)
    require(
        start == len(saved.kept)
        and len(saved.off) == start + 1
        and saved.off[0] == 0
        and saved.off[-1] == len(saved.mz) == len(saved.w),
        "extra or missing exported scans",
    )
    require(ordinal_digest(out.items()) == ORDINALS, "changed coverage-v1 acquisition choices")
    return out


def check_ledger(table: dict, reach: pl.DataFrame) -> None:
    """Validate the selected-source annotation in the guard-bound ledger."""
    from scripts.v33.profile_training_export import PLAN

    require(
        table.get("scan_selection") == POLICY
        and table.get("base_plan_sha256") == PLAN
        and table.get("ordinals_sha256") == ORDINALS,
        "unregistered coverage training lineage",
    )
    require(
        ordinal_digest(reach.select("id", "source_ordinals").iter_rows()) == ORDINALS,
        "ledger acquisition choices differ from coverage-v1",
    )
    for row in reach.iter_rows(named=True):
        positions = row["source_ordinals"]
        require(
            len(positions) == len(set(positions)) == len(row["scan_ids"]) == len(row["scan_libraries"])
            and 1 <= len(positions) <= 4
            and positions[0] == 0
            and all(row["scan_libraries"])
            and min(positions) >= 0
            and max(positions) < len(row["source_pmz"])
            and [row["source_pmz"][i] for i in positions] == row["packed_pmz"],
            "inconsistent selected acquisition provenance",
        )
