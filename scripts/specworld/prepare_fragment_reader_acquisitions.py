"""Stage one V4 reader fold's full peaks and signed recipient-conditioned swaps."""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import disk, receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, PackedStore, _copy_rows
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.specworld.data import check_unsealed
from casmi.specworld.lattice_geometry import LatticeGeometry
from scripts.forward_v3.peak_features import _features_chunk, scan_features
from scripts.specworld.physics_data import open_signed_fit
from scripts.specworld.union_spectrum_views import CONDITIONS, _condition_features, open_v4_slots

FORMAT = "casmi-specreader-frag-v4-acquisitions-v1"
QUARTER_FORMAT = "casmi-specreader-frag-quarter-acquisitions-v1"
ROOT = Path("data/tmp/ranker_union_20261128")
PEAKS = Path("data/e2s/kmine2512/spectra")
FOLD_OWNERS = (60_941, 59_370, 61_107, 58_982)
N_ANNOTATIONS = 2 * len(ELEMENTS) + 1
CHUNK = 2048
OWNER_FIELDS = ("qids", "right_offsets", "right_scans", "wrong_offsets", "wrong_scans",
                "donor_keys", "donor_qids")


@dataclass(frozen=True)
class PreparedAcquisitions:
    spectra: PackedSpectra
    annotations: np.ndarray
    qids: np.ndarray
    right_offsets: np.ndarray
    right_scans: np.ndarray
    wrong_offsets: np.ndarray
    wrong_scans: np.ndarray
    donor_keys: np.ndarray
    donor_qids: np.ndarray
    binding: dict
    fold: int = 0


@njit(cache=True, nogil=True)
def _annotation_features(out, counts, node, peak, found_mz, observed_mz):
    """Compute the reader's normalized weighted subformula moments in one pass."""
    n_elem = counts.shape[1]
    out.fill(0.)
    for edge in range(len(peak)):
        p = peak[edge]
        mass = observed_mz[p]
        width = max(MATCH_ABS, MATCH_PPM * 1e-6 * mass)
        error = np.float32((mass - found_mz[edge]) / width)
        weight = np.exp(np.float32(-2.) * (error * error))
        formula = counts[node[edge]]
        for element in range(n_elem):
            out[p, element] += weight * np.log1p(np.float32(formula[element]))
            if formula[element] > 0:
                out[p, n_elem + element] += weight
        out[p, 2 * n_elem] += weight
    for p in range(len(out)):
        support = out[p, 2 * n_elem]
        if support > 0.:
            divisor = max(support, np.float32(1e-6))
            for element in range(2 * n_elem):
                out[p, element] /= divisor
            out[p, 2 * n_elem] = np.log1p(support)


def _layout(members, wrong):
    """Index the physical rights once in raw order, with signed wrong slots appended."""
    qids = members["mol_id"].to_numpy().astype(np.int64)
    right_counts = members["spectra"].list.len().to_numpy()
    right_offsets = np.r_[0, np.cumsum(right_counts, dtype=np.int64)]
    physical = members["spectra"].explode(empty_as_null=False).to_numpy().astype(np.int64)
    order = np.argsort(physical, kind="stable")
    right_scans = np.empty(len(physical), np.int64)
    right_scans[order] = np.arange(len(physical), dtype=np.int64)
    right_owner = np.repeat(np.arange(len(qids), dtype=np.int64), right_counts)[order]
    physical = physical[order]
    wrong = wrong.sort("qid", "slot")
    wrong_qid = wrong["qid"].to_numpy()
    wrong_owner = np.searchsorted(qids, wrong_qid)
    if not np.array_equal(qids[wrong_owner], wrong_qid):
        raise ValueError("signed wrong slots refer to an owner outside their fold")
    wrong_counts = np.bincount(wrong_owner, minlength=len(qids))
    wrong_offsets = np.r_[0, np.cumsum(wrong_counts, dtype=np.int64)]
    wrong_scans = np.arange(len(physical), len(physical) + len(wrong), dtype=np.int64)
    partner = wrong.select("qid", "swap_qid").unique().sort("qid")
    recipients = np.searchsorted(qids, partner["qid"].to_numpy())
    donor = partner["swap_qid"].to_numpy().astype(np.int64)
    donors = np.searchsorted(qids, donor)
    if (not np.array_equal(qids[donors], donor) or len(recipients) != np.count_nonzero(wrong_counts)
            or np.any(wrong_counts > right_counts)):
        raise ValueError("signed wrong slots do not have one legal partner per recipient")
    donor_qids = np.full(len(qids), -1, np.int64)
    donor_qids[recipients] = donor
    donor_keys = np.full(len(qids), "", dtype="U14")
    donor_keys[recipients] = members["key"].to_numpy()[donors]
    peak_scan = np.r_[physical, wrong["peak_scan"].to_numpy().astype(np.int64)]
    condition_scan = np.r_[physical, wrong["condition_scan"].to_numpy().astype(np.int64)]
    owner = np.r_[right_owner, wrong_owner]
    return (dict(qids=qids, right_offsets=right_offsets, right_scans=right_scans,
                 wrong_offsets=wrong_offsets, wrong_scans=wrong_scans,
                 donor_keys=donor_keys, donor_qids=donor_qids), peak_scan, condition_scan, owner)


def _write_bank(stage, base, raw, peak_scan, condition_scan, n_right, workers):
    bank = stage / "spectra"
    bank.mkdir()
    counts = base.off[peak_scan + 1] - base.off[peak_scan]
    if not np.array_equal(counts, raw.peak_off[peak_scan + 1] - raw.peak_off[peak_scan]) or not counts.all():
        raise ValueError("the native source omitted full measured peaks")
    off = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    np.save(bank / "off.npy", off, allow_pickle=False)
    for name in CONDITIONS:
        column = getattr(base, name)[condition_scan]
        if name in {"lib_id", "domain_id"}:
            column.fill(0)
        elif name in {"adduct_id", "precursor_mz", "ce"} and not np.array_equal(
                column, getattr(raw, name)[condition_scan], equal_nan=True):
            raise ValueError(f"the full-peak pack changed the signed {name} condition")
        np.save(bank / f"{name}.npy", column, allow_pickle=False)
    np.save(bank / "kept.npy", np.ones(len(peak_scan), dtype=bool), allow_pickle=False)
    mz = np.lib.format.open_memmap(bank / "mz.npy", mode="w+", dtype=np.float64, shape=(int(off[-1]),))
    w = np.lib.format.open_memmap(bank / "w.npy", mode="w+", dtype=np.float32, shape=(int(off[-1]),))
    feat = np.lib.format.open_memmap(bank / "feat.npy", mode="w+", dtype=np.float32,
                                     shape=(int(off[-1]), N_PEAK_FEATURES))
    raw_counts = np.zeros(len(base.kept), np.int64)
    physical = peak_scan[:n_right]
    raw_counts[physical] = counts[:n_right]
    raw_off = np.r_[0, np.cumsum(raw_counts, dtype=np.int64)]
    empty = np.empty(0, np.int64)

    def physical_features(lo):
        hi = min(lo + CHUNK, n_right)
        ids = physical[lo:hi]
        begin, end = off[lo], off[hi]
        for target, source in ((mz, base.mz), (w, base.w)):
            _copy_rows(target[begin:end], source, base.off, ids, 1)
        bad, reround = _features_chunk(ids, raw.peak_off, raw.mz, raw.intensity, base.off, base.mz, base.w,
                                       base.precursor_mz, raw_off, empty, np.asarray(feat[begin:end]))
        if bad >= 0:
            raise ValueError(f"packed centroids changed at the signed raw scan {bad}")
        for scan in reround:
            feat[raw_off[scan]:raw_off[scan + 1]] = scan_features(raw, base, scan)

    physical_features(0)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(physical_features, range(CHUNK, n_right, CHUNK)):
            pass
        # Every donor is a previously written right row. Only the features
        # conditional on the recipient precursor change for a wrong slot.
        donors = peak_scan[n_right:]
        donor_rows = np.searchsorted(physical, donors)
        if not np.array_equal(physical[donor_rows], donors):
            raise ValueError("a swap donor escaped the admitted right spectrum bank")

        def conditioned_features(lo):
            hi = min(lo + CHUNK, len(peak_scan))
            begin, end = off[lo], off[hi]
            rows = donor_rows[lo - n_right:hi - n_right]
            for column, width in ((mz, 1), (w, 1), (feat, N_PEAK_FEATURES)):
                _copy_rows(column[begin:end].reshape(-1), column.reshape(-1), off, rows, width)
            _condition_features(feat[begin:end], mz[begin:end], off[lo:hi + 1] - begin,
                                base.precursor_mz[condition_scan[lo:hi]])

        if n_right < len(peak_scan):
            conditioned_features(n_right)
            for _ in pool.map(conditioned_features, range(n_right + CHUNK, len(peak_scan), CHUNK)):
                pass
    for column in (mz, w, feat):
        column.flush()
    return PackedSpectra.load(bank)


def _write_annotations(path, spectra, formula, owner, adducts, workers):
    annotations = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                            shape=(int(spectra.off[-1]), N_ANNOTATIONS))
    forms, form = np.unique(formula, axis=0, return_inverse=True)
    form = form[owner]
    local = threading.local()

    def block(lo):
        if not hasattr(local, "geometry"):
            local.geometry = LatticeGeometry()
        geometry = local.geometry
        hi = min(lo + CHUNK, len(owner))
        # Read and emit a bounded contiguous slab. Adjacent requests in the
        # slab share a heavy subformula index whenever their precursors agree.
        for scan in lo + np.argsort(form[lo:hi], kind="stable"):
            a, b = spectra.off[scan:scan + 2]
            mz = spectra.mz[a:b]
            found = geometry.match(forms[form[scan]], adducts[spectra.adduct_id[scan]], mz,
                                   spectra.precursor_mz[scan])
            _annotation_features(annotations[a:b], found.counts, found.node, found.peak, found.mz, mz)

    start = time.monotonic()
    block(0)
    print(f"first exact annotation slab: {min(CHUNK, len(owner))} scans in {time.monotonic() - start:.2f}s", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(block, range(CHUNK, len(owner), CHUNK)), start=2):
            if i % 16 == 0:
                print(f"exact annotations: {min(i * CHUNK, len(owner))} / {len(owner)} scans", flush=True)
    annotations.flush()


@dataclass(frozen=True)
class SlotLayout:
    """Where each bank slot's peaks and conditions come from: right slots are physical scans in raw order, and
    signed wrong slots carry a donor's peaks under their recipient's conditions."""

    source: object
    members: pl.DataFrame
    owner_fields: dict
    peak_scan: np.ndarray
    condition_scan: np.ndarray
    owner: np.ndarray
    slots: dict


def slot_layout(fold: int) -> SlotLayout:
    source = open_signed_fit(read_peak_features=False)
    wrong, slots = open_v4_slots(ROOT / "formula-recipients", ROOT / "family-routes", fold)
    role_path = require_digest(check_unsealed(ROOT / "family-routes/keys.parquet"), slots["roles"])
    role = pl.read_parquet(role_path, columns=["qid", "fold"]).filter(pl.col("fold") == fold).sort("qid")
    members = source.members.join(role, left_on="mol_id", right_on="qid", validate="1:1").sort("mol_id")
    if len(members) != FOLD_OWNERS[fold] or not np.array_equal(
            members["mol_id"].to_numpy(), role["qid"].to_numpy()):
        raise ValueError(f"the acquisition bank must cover all signed fold {fold} owners")
    owner_fields, peak_scan, condition_scan, owner = _layout(members, wrong)
    n_right = len(owner_fields["right_scans"])
    if (not np.array_equal(source.raw.mol_id[condition_scan], owner_fields["qids"][owner])
            or not np.array_equal(source.raw.mol_id[peak_scan[n_right:]],
                                  owner_fields["donor_qids"][owner[n_right:]])):
        raise ValueError("a physical scan left its signed condition or donor owner")
    return SlotLayout(source, members, owner_fields, peak_scan, condition_scan, owner, slots)


def prepare(out: Path, fold: int = 0) -> dict:
    if fold not in range(len(FOLD_OWNERS)):
        raise ValueError("expected a V4 training fold")
    out = check_unsealed(out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = min(8, grant())
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp) / "acquisitions"
        disk.mkdir_uncompressed(stage)
        layout = slot_layout(fold)
        source, members, owner_fields = layout.source, layout.members, layout.owner_fields
        peak_scan, condition_scan, owner, slots = layout.peak_scan, layout.condition_scan, layout.owner, layout.slots
        n_right = len(owner_fields["right_scans"])
        for name, values in owner_fields.items():
            np.save(stage / f"{name}.npy", values, allow_pickle=False)

        physical_path = check_unsealed(PEAKS)
        inputs = {p.name: receipt.file_identity(p) for p in sorted(physical_path.glob("*.npy"))}
        base = PackedSpectra.load(physical_path)
        base.check(np.unique(peak_scan))
        start = time.monotonic()
        spectra = _write_bank(stage, base, source.raw, peak_scan, condition_scan, n_right, workers)
        print(f"packed {len(peak_scan)} full acquisition slots and {spectra.off[-1]} peaks "
              f"in {time.monotonic() - start:.2f}s", flush=True)
        store = PackedStore(source.packed)
        rows = members["row"].to_numpy()
        formula = store.formula_counts()[store.formula_off[rows + 1] - 1].astype(np.int16)
        _write_annotations(stage / "annotations.npy", spectra, formula, owner, source.raw.adducts.names, workers)
        if any(receipt.file_identity(physical_path / name) != identity for name, identity in inputs.items()):
            raise ValueError("the native physical peak bank changed during preparation")
        files = {str(p.relative_to(stage)): receipt.file_identity(p) for p in sorted(stage.rglob("*.npy"))}
        manifest = {
            "format": FORMAT, "fold": fold, "workers": workers, "owners": len(members),
            "right_scans": n_right, "wrong_scans": len(peak_scan) - n_right,
            "right_peaks": int(spectra.off[n_right]), "wrong_peaks": int(spectra.off[-1] - spectra.off[n_right]),
            "max_peaks": int(np.diff(spectra.off).max()), "files": files, "fit": source.binding, "swaps": slots,
            "physical": inputs, "source": receipt.file_digest(Path(__file__)), "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


def open_acquisitions(path: Path, *, fold: int | None = None) -> PreparedAcquisitions:
    path = check_unsealed(path)
    stamp = check_unsealed(path / "manifest.json")
    seal = json.loads(stamp.read_text())
    actual = seal["fold"]
    if (actual not in range(len(FOLD_OWNERS)) or seal["swaps"]["fold"] != actual
            or fold is not None and actual != fold
            or seal["format"] != FORMAT and (seal["format"] != QUARTER_FORMAT or actual != 0)
            or seal["owners"] != FOLD_OWNERS[actual]):
        raise ValueError("expected a sealed V4 acquisition bank for the requested fold")
    owners = FOLD_OWNERS[actual]
    names = {*[f"{name}.npy" for name in OWNER_FIELDS], "annotations.npy",
             *[f"spectra/{name}.npy" for name in PackedSpectra.__dataclass_fields__]}
    if names != seal["files"].keys() or any(
            not receipt.matches_file_identity(check_unsealed(path / name), identity)
            for name, identity in seal["files"].items()):
        raise ValueError("a sealed acquisition column changed")
    fields = {name: np.load(path / f"{name}.npy", allow_pickle=False) for name in OWNER_FIELDS}
    for column in fields.values():
        column.flags.writeable = False
    spectra = PackedSpectra.load(path / "spectra")
    annotations = np.load(path / "annotations.npy", mmap_mode="r", allow_pickle=False)
    expected = seal["right_scans"] + seal["wrong_scans"]
    if (len(spectra.kept) != expected or not spectra.kept.all()
            or len(spectra.off) != expected + 1 or np.any(np.diff(spectra.off) <= 0)
            or fields["qids"].shape != (owners,) or np.any(np.diff(fields["qids"]) <= 0)
            or fields["donor_keys"].shape != (owners,) or fields["donor_qids"].shape != (owners,)
            or spectra.off[-1] != seal["right_peaks"] + seal["wrong_peaks"]
            or annotations.shape != (spectra.off[-1], N_ANNOTATIONS) or annotations.dtype != np.float32):
        raise ValueError("the acquisition bank contradicts its sealed layout")
    n_right = seal["right_scans"]
    for direction, low, high in (("right", 0, n_right), ("wrong", n_right, expected)):
        offsets, scans = fields[f"{direction}_offsets"], fields[f"{direction}_scans"]
        if (offsets.shape != (owners + 1,) or offsets[0] != 0 or offsets[-1] != len(scans)
                or not np.array_equal(np.sort(scans), np.arange(low, high))
                or (np.diff(offsets) < (1 if direction == "right" else 0)).any()):
            raise ValueError(f"the sealed {direction} acquisition offsets changed")
    if not np.array_equal(fields["donor_qids"] < 0, np.diff(fields["wrong_offsets"]) == 0):
        raise ValueError("wrong acquisition ranges have no signed donors")
    return PreparedAcquisitions(spectra, annotations, binding=receipt.file_digest(stamp), fold=actual, **fields)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fold", type=int, choices=range(len(FOLD_OWNERS)), default=0)
    args = parser.parse_args()
    result = prepare(args.out, args.fold)
    print(json.dumps({k: result[k] for k in ("fold", "owners", "right_scans", "wrong_scans", "right_peaks",
                                              "wrong_peaks", "max_peaks", "usage")}), flush=True)


if __name__ == "__main__":
    main()
