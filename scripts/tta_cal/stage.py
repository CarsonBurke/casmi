"""Build signed scan-only acquisition overrides for native Forward-v3.1."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.forward.refit import signed
from casmi.forward.resident_data import sealed_stamp
from casmi.spectra import MAX_CE_VALUES, AdductVocab
from scripts.frontier_autopsy.sources import FORWARD, FORWARD_FIT, forward_fit
from scripts.tta_cal.calibration import build_patch, collect

ROOT = Path("tmp/codex_tta_cal_20261126")
STAGED = Path("tmp/path_ion_fit_20261126")
PEAKS = Path("tmp/forward_v3_20261126/held-peak-features")
FIT_PEAKS = Path("tmp/forward_v3_20261126/fit-peak-features/manifest.json")
PANELS = ("h1-k128", "np500-table", "np500-table_perm", "w1")
STRIDE = 32
EXTRA_RAW_FILES = ("adducts.txt", "ce.npy")


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


def _verify(root: Path, stamps: dict) -> None:
    if any(sealed_stamp(root / name) != stamp for name, stamp in stamps.items()):
        raise ValueError(f"{root}: an observation or stage tape no longer matches its signed source")


class ObservationStore:
    """Physical scan data only, with no molecule, library or candidate columns."""

    __slots__ = ("path", "mz", "intensity", "peak_off", "ce", "precursor_mz", "adduct_id", "domain_id", "high_res", "adducts")
    META = ("precursor_mz", "adduct_id", "domain_id", "high_res")

    def __init__(self, root: Path):
        self.path = root.resolve()
        for name in ("mz", "intensity", "peak_off", "ce"):
            setattr(self, name, np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False))
        for name, column in pl.read_parquet(root / "meta.parquet", columns=list(self.META)).to_dict(as_series=True).items():
            setattr(self, name, column.to_numpy())
        self.adducts = AdductVocab((root / "adducts.txt").read_text().splitlines())
        if self.ce.shape != (len(self), MAX_CE_VALUES) or len(self.peak_off) != len(self) + 1:
            raise ValueError(f"{root}: incompatible raw scan count or CE columns")

    def __len__(self) -> int:
        return len(self.precursor_mz)

    def peaks(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        start, end = self.peak_off[i:i + 2]
        return self.mz[start:end], self.intensity[start:end]


@dataclass(frozen=True)
class Lane:
    name: str
    raw: Path
    acquisitions: np.ndarray
    issued: np.ndarray
    packed: Path
    manifest: Path
    peak_sidecar: Path
    score_receipt: Path
    raw_binding: dict


def _check_ce(raw: ObservationStore, packed: Path, scans: np.ndarray) -> None:
    ce = np.load(packed / "ce.npy", mmap_mode="r", allow_pickle=False)
    precursor = np.load(packed / "precursor_mz.npy", mmap_mode="r", allow_pickle=False)
    if (len(ce) != len(raw) or not np.array_equal(raw.ce[scans], ce[scans], equal_nan=True)
            or not np.array_equal(raw.precursor_mz[scans], precursor[scans], equal_nan=True)):
        raise ValueError(f"{packed}: raw and packed physical CE or precursors disagree")


def _lane(data: Path, panel: str, source: dict) -> Lane:
    score_receipt = signed(data / FORWARD / f"{panel}.json", source["panels"][panel])
    scorer = _read(score_receipt)
    if any(scorer["binding"].get(k) != v for k, v in source["binding"].items()):
        raise ValueError(f"{panel}: native lane differs from the registered endpoint")
    variant = "eval" if panel == "w1" else "eval-bounded"
    manifest = signed(data / STAGED / variant / panel / "manifest.json", scorer["binding"]["stage"])
    sidecar = signed(data / PEAKS / panel / "manifest.json", scorer["binding"]["peaks"])
    stage, peaks = _read(manifest), _read(sidecar)
    raw, packed = Path(peaks["raw_path"]).resolve(), Path(stage["spectra"]).resolve()
    if stage["panel"] != panel or Path(peaks["packed_path"]).resolve() != packed:
        raise ValueError(f"{panel}: scalar archive, physical tiles and peak sidecar differ")
    _verify(raw, peaks["raw"])
    _verify(packed, {n: stage["spectra_stamps"][n] for n in ("ce.npy", "precursor_mz.npy")})
    _verify(manifest.parent, {n: stage["outputs"][n] for n in ("bags.parquet", "i_spec.npy")})
    # The calibration roster is the physical bags table. Candidate-repeat
    # scan ordinals are used only after estimating the observation parameters.
    bags = pl.read_parquet(manifest.parent / "bags.parquet", columns=["spectra"])
    acquisitions = np.unique(bags["spectra"].explode().drop_nulls().to_numpy()).astype(np.int64)
    issued = np.unique(np.load(manifest.parent / "i_spec.npy", mmap_mode="r", allow_pickle=False))
    if not len(issued) or not np.isin(issued, acquisitions).all():
        raise ValueError(f"{panel}: issued physical scans escape the independent query roster")
    return Lane(panel, raw, acquisitions, issued, packed, manifest, sidecar, score_receipt, peaks["raw"])


def _reference(data: Path, archive: dict):
    guard_path = signed(data / FORWARD_FIT, archive["binding"]["guard"])
    guard = _read(guard_path)
    if any(guard["overlap"].values()) or guard["held"]["unique_keys"] != 3406:
        raise ValueError("reference calibration is missing the signed held-copy veto")
    epoch = data / STAGED.parent / "path_ion_full_20261126" / "epoch"
    epoch_receipt = signed(epoch / "manifest.json", guard["epoch"]["manifest"])
    roster_path = signed(epoch / "roster.npy", guard["epoch"]["roster"])
    peak_receipt = data / FIT_PEAKS
    peaks = _read(peak_receipt)
    if (peaks["inputs"]["audit"]["sha256"] != archive["binding"]["guard"]["sha256"]
            or peaks["inputs"]["epoch"]["sha256"] != guard["epoch"]["manifest"]["sha256"]):
        raise ValueError("reference raw observations differ from signed fit acquisitions")
    raw, packed = Path(peaks["raw_path"]).resolve(), Path(peaks["packed_path"]).resolve()
    _verify(raw, peaks["raw"])
    _verify(packed, {n: guard["fit_binding"]["layout"]["spectrum_files"][n] for n in ("ce.npy", "precursor_mz.npy")})
    observed = ObservationStore(raw)
    roster = np.load(roster_path, mmap_mode="r", allow_pickle=False)
    ids = np.unique(roster[:, 1])
    if len(ids) != guard["epoch"]["scans"] or ids[0] < 0 or ids[-1] >= len(observed):
        raise ValueError("reference scan ordinals differ from the copy-closed fit census")
    sampled = ids[::STRIDE]
    _check_ce(observed, packed, sampled)
    refs = collect(observed, sampled)
    info = {"observations": len(sampled), "stride": STRIDE, "inventory": len(ids), "raw_binding": peaks["raw"]}
    return refs, info, [guard_path, epoch_receipt, roster_path, peak_receipt, *(raw / n for n in EXTRA_RAW_FILES)]


def stage(data: Path, out: Path) -> dict:
    archive, source_paths = forward_fit(data)
    support, reference, refs = _reference(data, archive)
    frozen = {p: _lane(data, p, archive) for p in PANELS}
    results = {}
    for names in (("h1-k128",), ("np500-table", "np500-table_perm"), ("w1",)):
        lanes = [frozen[n] for n in names]
        if len({l.raw for l in lanes}) != 1:
            raise ValueError("shared observation calibration requires one raw acquisition address space")
        raw = ObservationStore(lanes[0].raw)
        ids = np.unique(np.concatenate([l.acquisitions for l in lanes]))
        if ids[0] < 0 or ids[-1] >= len(raw):
            raise ValueError("calibration roster exceeds the physical scan store")
        for lane in lanes:
            _check_ce(raw, lane.packed, lane.issued)
        fitted = build_patch(raw, ids, reference=support)
        for lane in lanes:
            patch = fitted.subset(lane.issued)
            npz = out / f"{lane.name}.npz"
            patch.save(npz)
            info = {
                "panel": lane.name, "stage": receipt.file_digest(lane.manifest),
                "peak_sidecar": receipt.file_digest(lane.peak_sidecar),
                "joint_lanes": names, "observations_in_fit": len(ids), "observations_for_scoring": len(lane.issued),
                "reference": reference, "fit_report": fitted.report, "lane_report": patch.report,
                "raw_binding": lane.raw_binding,
            }
            sources = [*source_paths, *refs, *(l.manifest for l in lanes), *(l.peak_sidecar for l in lanes),
                       *(l.score_receipt for l in lanes), *(lane.raw / n for n in EXTRA_RAW_FILES)]
            seal = receipt.receipt(
                {"signed_inputs": sorted(set(sources)), "patch": npz,
                 "calibrator": Path(__file__).with_name("calibration.py")}, info,
            )
            receipt.write(out / f"{lane.name}.json", seal)
            results[lane.name] = info
            print(f"{lane.name}: {len(lane.issued)} scoring scans from {len(ids)} unique calibration scans", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = args.data.resolve()
    out = args.out or data / ROOT / "patches"
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as measured:
        result = stage(data, out)
    receipt.write(out / "report.json", {"panels": result, "usage": measured.report()})


if __name__ == "__main__":
    main()
