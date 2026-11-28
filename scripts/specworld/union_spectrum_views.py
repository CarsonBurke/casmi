"""Recipient-conditioned null scans shared by native Forward and Physics.

The signed physical input is a slot map. Each compact scan row takes the
observed peaks from its donor and all acquisition conditions from its recipient.
The independent archived NP500 permutation retains each donor's own conditions.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.aligned.feedback_contract import require_digest
from casmi.e2s.kpack import PackedSpectra, _copy_rows
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.specworld.data import check_unsealed
from scripts.forward_v3.peak_features import PeakFeatureSidecar

FORMAT = "casmi-union-recipient-conditioned-scan-slots-v1"
V4_SWAP_SHA = "0257b1f3e772865ffdfde175d4aedd543e8b55dcae65a24f7b425359883dbf48"
NP500_PERM_SHA = "2cac638c884ad017f7557437e1692400936cdec4a60d92f9aeab19b777e1394c"
NP500_RIGHT_SHA = "f1b9a946869b50f3da0158bdb2346fa0f5f9749732b8eea781bcea88a7d9449a"
NP500_WRONG_SHA = "cab797b9f42891ebbdafcca8685f88de3fd74533b2a12e29b009871e820a5071"
MAX_SCANS = 32_768
MAX_PEAKS = 128 * MAX_SCANS
MATCHING_LAWS = frozenset({"monoisotopic", "isotope"})
SLOT_COLUMNS = ("qid", "swap_qid", "slot", "condition_scan", "peak_scan")
CONDITIONS = ("adduct_id", "lib_id", "domain_id", "ce", "precursor_mz", "charge", "carrier_mass", "carrier_h")


def _pinned(path: Path, sha256: str) -> Path:
    path = check_unsealed(path)
    if receipt.file_digest(path)["sha256"] != sha256:
        raise ValueError(f"registered physical view changed: {path}")
    return path


def pair_slots(queries: pl.DataFrame, swap: pl.DataFrame, roles: pl.DataFrame) -> pl.DataFrame:
    """Join reciprocal V4 bags in signed slot order and keep unmatched owners out of the null."""
    queries = queries.select("qid", "spectra").sort("qid")
    swap = swap.select("qid", "swap_qid").sort("qid")
    roles = roles.select("qid", "fold", "group", "family").sort("qid")
    scans = queries["spectra"].explode(empty_as_null=False)
    if (queries.is_empty() or queries["qid"].is_duplicated().any() or queries["qid"].null_count()
            or not queries.select("qid").equals(swap.select("qid"))
            or not queries.select("qid").equals(roles.select("qid"))
            or any(roles.null_count().row(0)) or queries["spectra"].null_count()
            or queries["spectra"].list.len().min() == 0 or scans.null_count()
            or scans.is_duplicated().any() or not scans.dtype.is_integer() or scans.min() < 0):
        raise ValueError("paired scans require the same complete signed owner and acquisition roster")
    received = queries.hstack(swap.select("swap_qid")).hstack(roles.drop("qid"))
    received = received.filter(pl.col("swap_qid").is_not_null())
    donors = received.select(swap_qid="qid", reciprocal="swap_qid", donor="spectra", donor_fold="fold",
                             donor_group="group", donor_family="family")
    paired = received.join(donors, on="swap_qid", how="left", validate="1:1", maintain_order="left")
    bad_role = ((pl.col("qid") != pl.col("reciprocal")) | (pl.col("qid") == pl.col("swap_qid"))
                | (pl.col("fold") != pl.col("donor_fold")) | (pl.col("group") == pl.col("donor_group"))
                | (pl.col("family") == pl.col("donor_family"))
                | (pl.col("spectra").list.len() != pl.col("donor").list.len()))
    if paired.filter(bad_role.fill_null(True)).height:
        raise ValueError("swap owners must be reciprocal, equal-width and independent within their held fold")
    slots = paired.select(
        "qid", "swap_qid", slot=pl.int_ranges(0, pl.col("spectra").list.len(), dtype=pl.UInt32),
        condition_scan="spectra", peak_scan="donor",
    )
    return slots.explode("slot", "condition_scan", "peak_scan", empty_as_null=False)


def open_v4_slots(recipients: Path, roles_root: Path, fold: int) -> tuple[pl.DataFrame, dict]:
    """Project slots from the registered first physical view without changing the partner map."""
    recipients, roles_root = map(check_unsealed, (recipients, roles_root))
    if fold not in range(5):
        raise ValueError("unsupported signed recipient fold")
    stamp = _pinned(recipients / "swap.json", V4_SWAP_SHA)
    seal = json.loads(stamp.read_text())
    role_manifest = require_digest(check_unsealed(roles_root / "manifest.json"), seal["inputs"][str(roles_root / "manifest.json")])
    role_spec = json.loads(role_manifest.read_text())
    if role_spec["outputs"]["keys.parquet"] != seal["inputs"][str(roles_root / "keys.parquet")]:
        raise ValueError("swap receipt differs from the signed copy and family roles")
    roles_path = require_digest(check_unsealed(roles_root / "keys.parquet"), role_spec["outputs"]["keys.parquet"])
    roster = require_digest(check_unsealed(recipients / "manifest.json"), seal["inputs"][str(recipients / "manifest.json")])
    manifest = json.loads(roster.read_text())
    name = f"fold{fold}.parquet"
    scans_path = require_digest(check_unsealed(recipients / name), manifest["outputs"][name]["digest"])
    swaps_path = require_digest(check_unsealed(recipients / "swap.parquet"), seal["output"])
    if manifest["physical"] != seal["physical"] or seal["inputs"][str(scans_path)] != manifest["outputs"][name]["digest"]:
        raise ValueError("swap receipt differs from the first-view physical inputs")
    queries = pl.read_parquet(scans_path, columns=["qid", "spectra"])
    swaps = pl.read_parquet(swaps_path).filter(pl.col("fold") == fold)
    roles = pl.read_parquet(roles_path, columns=["qid", "fold", "group", "family"]).filter(pl.col("fold") == fold)
    slots = pair_slots(queries, swaps, roles)
    expected, = (row for row in seal["counts"] if row["fold"] == fold)
    if len(queries) != expected["owners"] or slots["qid"].n_unique() != expected["matched"]:
        raise ValueError("physical slot projection changed registered swap coverage")
    return slots, {
        "fold": fold, "swap_manifest": receipt.file_digest(stamp), "swaps": seal["output"],
        "roster": seal["inputs"][str(roster)], "roles": role_spec["outputs"]["keys.parquet"],
        "queries": manifest["outputs"][name]["digest"], "raw": manifest["raw"], "physical": seal["physical"],
    }


def open_np500_archive(root: Path) -> tuple[pl.DataFrame, dict]:
    """Return the archived raw donor view without applying recipient conditions."""
    root = check_unsealed(root)
    paths = {
        "partners": _pinned(root / "perm.parquet", NP500_PERM_SHA),
        "right": _pinned(root / "table/queries.parquet", NP500_RIGHT_SHA),
        "wrong": _pinned(root / "table_perm/queries.parquet", NP500_WRONG_SHA),
    }
    right = pl.read_parquet(paths["right"]).rename({"qid": "partner", "spectra": "donor_spectra"})
    wrong = pl.read_parquet(paths["wrong"]).sort("qid")
    paired = (pl.read_parquet(paths["partners"], columns=["qid", "partner"])
              .join(wrong, on="qid", validate="1:1")
              .join(right, on="partner", validate="m:1"))
    if (len(paired) != 500 or not paired["qid"].sort().equals(wrong["qid"])
            or paired.filter((pl.col("qid") == pl.col("partner"))
                             | (pl.col("spectra") != pl.col("donor_spectra"))).height):
        raise ValueError("NP500 archived permutation has missing or changed raw donor bags")
    return wrong, {"view": "archive_raw_donor", "inputs": {name: receipt.file_digest(path) for name, path in paths.items()}}


@njit(cache=True, nogil=True)
def _condition_features(features, mz, offsets, precursor):
    """Replay the precursor-dependent columns of the native peak law."""
    two_pi = 2 * np.pi
    for scan in range(len(precursor)):
        pmz = precursor[scan]
        tol = max(MATCH_PPM * 1e-6 * pmz, MATCH_ABS)
        for peak in range(offsets[scan], offsets[scan + 1]):
            loss = pmz - mz[peak]
            features[peak, 0] = mz[peak] / pmz
            features[peak, 1] = loss / 100
            features[peak, 11] = math.sin(two_pi * loss)
            features[peak, 12] = math.cos(two_pi * loss)
            features[peak, 13] = abs(loss) <= tol


@dataclass(frozen=True)
class ConditionedView:
    slots: pl.DataFrame
    spectra: PackedSpectra
    sidecar: PeakFeatureSidecar

    def query_spectra(self) -> pl.DataFrame:
        return self.slots.group_by("qid", maintain_order=True).agg(wrong=pl.col("virtual_scan"))


def conditioned_view(base: PackedSpectra, features: PeakFeatureSidecar, slots: pl.DataFrame) -> ConditionedView:
    """Gather one bounded virtual view, sharing physical inputs across both matching laws."""
    return _pack_slots(base, features, slots, paired=False)


def _pack_slots(base: PackedSpectra, features: PeakFeatureSidecar, slots: pl.DataFrame, *,
                paired: bool) -> ConditionedView:
    slots = slots.select(*SLOT_COLUMNS)
    identity = ["qid", "swap_qid", "slot"] if paired else ["qid", "slot"]
    if (not 0 < len(slots) <= MAX_SCANS or any(slots.null_count().row(0))
            or not all(dtype.is_integer() for dtype in slots.dtypes)
            or slots.select(identity).is_duplicated().any()
            or not slots.select(identity).equals(slots.select(identity).sort(identity))
            or slots.filter((pl.col("slot") < 0) | ((pl.col("qid") == pl.col("swap_qid"))
                            & ((pl.col("condition_scan") != pl.col("peak_scan")) | pl.lit(not paired)))).height):
        raise ValueError("expected a bounded ordered physical null slot shard")
    recipient, donor = (slots[col].cast(pl.Int64).to_numpy() for col in ("condition_scan", "peak_scan"))
    live = np.concatenate((recipient, donor))
    if (live.min() < 0 or live.max() >= len(base.kept) or not base.kept[live].all()
            or len(features.off) != len(base.off) or features.features.shape[1] != N_PEAK_FEATURES):
        raise ValueError("physical null slot or native peak feature offset changed")
    n = base.off[donor + 1] - base.off[donor]
    if not np.array_equal(features.off[donor + 1] - features.off[donor], n):
        raise ValueError("native peak feature lengths differ from signed retained donor peaks")
    precursor = base.precursor_mz[recipient]
    if (n <= 0).any() or not np.isfinite(precursor).all() or (precursor <= 0).any():
        raise ValueError("conditioned null needs live measured donor peaks and recipient precursor")
    offsets = np.r_[0, np.cumsum(n, dtype=np.int64)]
    total = int(offsets[-1])
    if total > MAX_PEAKS:
        raise ValueError("conditioned null exceeds the retained peak shard cap")
    mz, w = np.empty(total, dtype=np.float64), np.empty(total, dtype=np.float32)
    native = np.empty((total, N_PEAK_FEATURES), dtype=np.float32)
    for target, physical in ((mz, base.mz), (w, base.w)):
        _copy_rows(target, physical, base.off, donor, 1)
    # The sidecar can omit unrelated packed acquisitions, so its offsets are local to its feature array.
    _copy_rows(native.reshape(-1), features.features.reshape(-1), features.off, donor, N_PEAK_FEATURES)
    _condition_features(native, mz, offsets, precursor)
    packed = replace(base, mz=mz, w=w, feat=None, off=offsets, kept=np.ones(len(donor), dtype=bool),
                     **{name: getattr(base, name)[recipient] for name in CONDITIONS})
    sidecar = PeakFeatureSidecar(offsets, native, {"base": features.digest, "slots": receipt.frame_digest(slots)})
    return ConditionedView(slots.with_row_index("virtual_scan").with_columns(pl.col("virtual_scan").cast(pl.Int64)),
                           packed, sidecar)


def paired_bank(base: PackedSpectra, features: PeakFeatureSidecar, queries: pl.DataFrame,
                wrong: pl.DataFrame) -> tuple[ConditionedView, pl.DataFrame]:
    """Build one compact bank with both exact right rows and the conditioned null rows."""
    queries = queries.select("qid", "spectra").sort("qid")
    if (queries.is_empty() or queries["qid"].is_duplicated().any() or any(queries.null_count().row(0))
            or queries["spectra"].list.len().min() == 0):
        raise ValueError("each paired-bank recipient needs its signed nonempty right spectra")
    right = queries.select("qid", swap_qid="qid", condition_scan="spectra", peak_scan="spectra",
                           slot=pl.int_ranges(0, pl.col("spectra").list.len(), dtype=pl.UInt32))
    right = right.select(SLOT_COLUMNS).explode("slot", "condition_scan", "peak_scan", empty_as_null=False)
    wrong = wrong.select(SLOT_COLUMNS).cast(right.schema)
    cols = ("qid", "slot", "condition_scan")
    if wrong.join(right.select(cols), on=cols, how="anti").height:
        raise ValueError("null slot does not carry its exact recipient acquisition")
    layout = pl.concat([right, wrong]).sort("qid", "swap_qid", "slot")
    bank = _pack_slots(base, features, layout, paired=True)
    same = pl.col("qid") == pl.col("swap_qid")
    scans = bank.slots.group_by("qid", maintain_order=True).agg(
        right=pl.col("virtual_scan").filter(same), wrong=pl.col("virtual_scan").filter(~same),
    )
    if scans.filter((pl.col("wrong").list.len() != 0) &
                    (pl.col("wrong").list.len() != pl.col("right").list.len())).height:
        raise ValueError("conditioned null needs all signed slots or no scores on a query")
    return bank, scans


def count_inputs(slots: dict, sources: dict, graph: dict, peaks: dict, vocabulary: tuple[str, ...], law: str) -> dict:
    """Bind the scan-addressing law and full inputs into independently counted mono/isotope requests."""
    if law not in MATCHING_LAWS:
        raise ValueError("unknown native count law")
    return {"format": FORMAT, "view": "recipient_conditioned", "slots": slots, "sources": sources,
            "graph": graph, "peak_sidecar": peaks,
            "adducts": list(vocabulary), "matching_law": law}


def write_count_shard(out: Path, view: ConditionedView, sources: dict, graph: dict,
                      vocabulary: tuple[str, ...]) -> dict[str, dict]:
    """Persist one physical layout and both matching-law requests atomically."""
    out = check_unsealed(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        stage = Path(scratch) / "view"
        stage.mkdir()
        slots = stage / "slots.parquet"
        view.slots.select(*SLOT_COLUMNS).write_parquet(slots)
        ref = {"path": slots.name, **receipt.file_digest(slots)}
        requests = {
            law: count_inputs(ref, sources, graph, view.sidecar.digest, vocabulary, law)
            for law in sorted(MATCHING_LAWS)
        }
        for law, spec in requests.items():
            receipt.write(stage / f"{law}.json", spec)
        stage.rename(out)
    return requests


def open_count_shard(path: Path, law: str, sources: dict, graph: dict, base: PackedSpectra,
                     features: PeakFeatureSidecar, vocabulary: tuple[str, ...]) -> tuple[ConditionedView, dict]:
    """Reopen the exact virtual bank used to count a shard with the chosen matching law."""
    path = check_unsealed(path)
    spec = json.loads(path.read_text())
    ref = spec["slots"]
    slots = require_digest(check_unsealed(path.parent / ref["path"]), {k: ref[k] for k in ("bytes", "sha256")})
    rows = pl.read_parquet(slots, columns=SLOT_COLUMNS)
    peaks = {"base": features.digest, "slots": receipt.frame_digest(rows)}
    if spec != count_inputs(ref, sources, graph, peaks, vocabulary, law):
        raise ValueError("native count request changed the physical view, candidate geometry or matching law")
    return conditioned_view(base, features, rows), spec
