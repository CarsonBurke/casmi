"""Build and bind native peak-noise features without repacking graphs or spectra."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, _copy_rows
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES, _peak_features
from casmi.forward.resident_data import sealed_stamp
from casmi.spectra import SpectrumStore

FORMAT = "forward-v3-native-peak-features-v1"
PACKED_COLUMNS = ("off.npy", "mz.npy", "w.npy", "kept.npy", "precursor_mz.npy")
RAW_COLUMNS = ("peak_off.npy", "mz.npy", "intensity.npy", "meta.parquet")
OUTPUTS = ("off.npy", "feat.npy")
CHUNK = 2048
PEAK_LAW_SOURCE = Path(_peak_features.py_func.__code__.co_filename)


def _stamps(path: Path, names: tuple[str, ...]) -> dict:
    return {name: sealed_stamp(path / name) for name in names}


def _read(path: Path) -> dict:
    return json.loads(path.read_text())


@dataclass(frozen=True)
class PeakFeatureSidecar:
    off: np.ndarray
    features: np.ndarray
    digest: dict

    @classmethod
    def open(cls, path: Path, packed_path: Path) -> PeakFeatureSidecar:
        path, packed_path = path.resolve(), packed_path.resolve()
        manifest = _read(path / "manifest.json")
        if (manifest["format"] != FORMAT or manifest["width"] != N_PEAK_FEATURES
                or manifest["packed_path"] != str(packed_path)
                or manifest["packed"] != _stamps(packed_path, PACKED_COLUMNS)
                or manifest["raw"] != _stamps(Path(manifest["raw_path"]), RAW_COLUMNS)
                or manifest["output_stamps"] != _stamps(path, OUTPUTS)
                or manifest["source"] != receipt.file_digest(Path(__file__))
                or manifest["peak_law"] != receipt.file_digest(PEAK_LAW_SOURCE)):
            raise ValueError("peak features are outside the sealed physical spectrum inputs")
        off = np.load(path / "off.npy", mmap_mode="r", allow_pickle=False)
        features = np.load(path / "feat.npy", mmap_mode="r", allow_pickle=False)
        if (off.dtype != np.int64 or off.shape != (manifest["physical_scans"] + 1,)
                or off[0] != 0 or off[-1] != manifest["peaks"]
                or features.dtype != np.float32 or features.shape != (off[-1], N_PEAK_FEATURES)):
            raise ValueError("peak features contradict their sealed layout")
        return cls(np.asarray(off), np.asarray(features), receipt.file_digest(path / "manifest.json"))

    def copy(self, out: np.ndarray, scans: np.ndarray, counts: np.ndarray | None = None) -> None:
        """Fill the live prefix of the batch's compact, distinct-spectrum peak column."""
        scans = np.asarray(scans, np.int64)
        if (scans.ndim != 1 or not len(scans) or np.any(scans[1:] <= scans[:-1])
                or scans[0] < 0 or scans[-1] >= len(self.off) - 1):
            raise ValueError("expected ascending distinct physical scan ordinals")
        n = self.off[scans + 1] - self.off[scans]
        if not n.all() or (counts is not None and not np.array_equal(n, counts)):
            raise ValueError("packed peak counts disagree with the native feature sidecar")
        if (out.dtype != np.float32 or out.ndim != 2 or out.shape[1] != N_PEAK_FEATURES
                or not out.flags.c_contiguous or len(out) < n.sum()):
            raise ValueError("invalid native peak-feature batch buffer")
        _copy_rows(out.reshape(-1), self.features.reshape(-1), self.off, scans, N_PEAK_FEATURES)


def scan_features(raw: SpectrumStore, packed: PackedSpectra, scan_id: int) -> np.ndarray:
    """Reference extraction using the same retained rows, tie rule, and weights as packing."""
    lo, hi = packed.off[scan_id:scan_id + 2]
    mz, weights, features = PackedSpectra._peaks(raw, scan_id, int(hi - lo), .5, True, MATCH_PPM, MATCH_ABS)
    if (not np.array_equal(mz, packed.mz[lo:hi]) or not np.array_equal(weights, packed.w[lo:hi])
            or raw.precursor_mz[scan_id] != packed.precursor_mz[scan_id]):
        raise ValueError(f"raw measured scan disagrees with its packed spectrum at row {scan_id}")
    return features


@njit(cache=True, nogil=True)
def _features_chunk(scans, raw_off, raw_mz, raw_intensity, packed_off, packed_mz, packed_w, pmz, off,
                    truncated_rows, out):
    """Apply the native feature kernel in chunks, deferring NumPy weight roundoff cases."""
    out_begin = off[scans[0]]
    n_truncated = 0
    retry = []
    for s in scans:
        a, b = packed_off[s], packed_off[s + 1]
        n = b - a
        u, v = raw_off[s], raw_off[s + 1]
        if v - u == n:
            mz, intensity = raw_mz[u:v], raw_intensity[u:v]
        else:
            selection = truncated_rows[n_truncated:n_truncated + n]
            mz, intensity = raw_mz[selection], raw_intensity[selection]
            n_truncated += n
        if not np.array_equal(mz, packed_mz[a:b]):
            return int(s), retry
        intensity64 = intensity.astype(np.float64)
        weight = np.sqrt(intensity64)
        weight /= weight.sum()
        if not np.array_equal(weight.astype(np.float32), packed_w[a:b]):
            retry.append(int(s))
        k = off[s] - out_begin
        out[k:k+n] = _peak_features(mz, intensity64, pmz[s], MATCH_PPM, MATCH_ABS)
    return -1, retry


def _binding(path: Path) -> dict:
    return {"path": str(path.resolve()), **receipt.file_digest(path)}


def build(raw_path: Path, packed_path: Path, scans: np.ndarray, inputs: dict, out: Path) -> dict:
    """Write one mapped feature column aligned to a subset of the physical scan rows."""
    raw_path, packed_path, out = raw_path.resolve(), packed_path.resolve(), out.resolve()
    if out.exists():
        raise FileExistsError(out)
    packed_stamps, raw_stamps = _stamps(packed_path, PACKED_COLUMNS), _stamps(raw_path, RAW_COLUMNS)
    packed, raw = PackedSpectra.load(packed_path), SpectrumStore(raw_path)
    scans = np.unique(np.asarray(scans, np.int64))
    if not len(scans) or scans[0] < 0 or scans[-1] >= min(len(raw), len(packed.kept)):
        raise ValueError("feature selection has invalid physical scan ordinals")
    n = packed.off[scans + 1] - packed.off[scans]
    n_raw = raw.peak_off[scans + 1] - raw.peak_off[scans]
    if (not np.all(packed.kept[scans] & (n > 0) & (n <= n_raw))
            or not np.array_equal(raw.precursor_mz[scans], packed.precursor_mz[scans])):
        raise ValueError("cannot bind packed peak coordinates to selected measured scans")
    counts = np.zeros(len(packed.kept), np.int64)
    counts[scans] = n
    off = np.r_[0, np.cumsum(counts)]
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = min(6, grant())
    with usage.Scope() as scope, TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as scratch:
        path = Path(scratch)
        np.save(path / "off.npy", off, allow_pickle=False)
        features = np.lib.format.open_memmap(path / "feat.npy", mode="w+", dtype=np.float32,
                                            shape=(int(off[-1]), N_PEAK_FEATURES))

        def chunk(start):
            stop = min(start + CHUNK, len(scans))
            ids = scans[start:stop]
            # NumPy chooses the original ties at the retention boundary. All rows enter the same native feature law.
            truncated = np.flatnonzero(n_raw[start:stop] != n[start:stop])
            selection = np.empty(int(n[start + truncated].sum()), dtype=np.int64)
            cursor = 0
            for j in truncated:
                s, width = ids[j], n[start+j]
                lo, hi = raw.peak_off[s:s + 2]
                selection[cursor:cursor + width] = lo + np.sort(np.argpartition(-raw.intensity[lo:hi], width)[:width])
                cursor += width
            rows = features[off[ids[0]]:off[ids[-1] + 1]]
            bad, retry = _features_chunk(ids, raw.peak_off, raw.mz, raw.intensity, packed.off, packed.mz,
                                         packed.w, np.asarray(packed.precursor_mz), off, selection, np.asarray(rows))
            if bad >= 0:
                raise ValueError(f"packed peak coordinates differ from their native raw scan at row {bad}")
            for s in retry:
                features[off[s]:off[s+1]] = scan_features(raw, packed, s)
            return len(retry)

        rerounded = chunk(0)  # Compile before the worker pool starts.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rerounded += sum(pool.map(chunk, range(CHUNK, len(scans), CHUNK)))
        features.flush()
        if packed_stamps != _stamps(packed_path, PACKED_COLUMNS) or raw_stamps != _stamps(raw_path, RAW_COLUMNS):
            raise ValueError("physical inputs changed during feature extraction")
        manifest = {
            "format": FORMAT, "width": N_PEAK_FEATURES, "peaks": int(off[-1]),
            "physical_scans": len(packed.kept), "selected_scans": len(scans), "workers": workers,
            "weight_roundoff_reference_replays": rerounded,
            "packed_path": str(packed_path), "packed": packed_stamps, "raw_path": str(raw_path), "raw": raw_stamps,
            "inputs": inputs, "source": receipt.file_digest(Path(__file__)),
            "peak_law": receipt.file_digest(PEAK_LAW_SOURCE),
            "outputs": {name: receipt.file_digest(path / name) for name in OUTPUTS},
            "output_stamps": _stamps(path, OUTPUTS), "usage": scope.report(),
        }
        receipt.write(path / "manifest.json", manifest)
        path.rename(out)
    return manifest


def prepare_fit(data: Path, audit_path: Path, epoch_path: Path, out: Path) -> dict:
    from scripts.path_ion_full.train import open_fit

    epoch, _, _ = open_fit(audit_path, epoch_path)
    pack = (data / "e2s/kgroups/spectra").resolve()
    layout = epoch.source["corpus"]["layout"]
    if str(pack) != layout["spectra"] or _stamps(pack, tuple(layout["spectrum_files"])) != layout["spectrum_files"]:
        raise ValueError("the fit peak feature pack does not match the audited epoch")
    return build(data / "corpus/spectra_store", pack, epoch.roster[:, 1],
                 {"audit": _binding(audit_path), "epoch": _binding(epoch_path / "manifest.json")}, out)


def packed_eval_path(staged_path: Path) -> Path:
    return Path(_read(staged_path / "manifest.json")["spectra"]).resolve()


def prepare_eval(staged_path: Path, out: Path) -> dict:
    from scripts.path_ion_fit.inputs import open_staged

    staged = open_staged(staged_path)
    manifest = _read(staged_path / "manifest.json")
    packed = packed_eval_path(staged_path)
    physical_builds = {}
    stores = set()
    for name, expected in manifest["bindings"].items():
        p = Path(name)
        if p.name != "build.json" or (p.parent / "spectra").resolve() != packed:
            continue
        if receipt.file_digest(p) != expected:
            raise ValueError(f"the staged physical build changed: {p}")
        physical_builds[str(p)] = expected
        if store := _read(p).get("store"):
            stores.add(Path(store).resolve())
    if len(stores) != 1 or not physical_builds:
        raise ValueError("the staged pack lacks one signed raw measured spectrum store")
    if out.exists():
        sidecar = PeakFeatureSidecar.open(out, packed)
        if not np.array_equal(np.diff(sidecar.off), np.diff(staged.spectra.off)):
            raise ValueError("an existing held sidecar does not cover the complete packed acquisition set")
        return _read(out / "manifest.json")
    return build(stores.pop(), packed, np.flatnonzero(staged.spectra.kept),
                 {"stage": _binding(staged_path / "manifest.json"), "physical_builds": physical_builds}, out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--data", type=Path, default=Path("data"))
    fit.add_argument("--audit", type=Path, required=True)
    fit.add_argument("--epoch", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    held = sub.add_parser("held")
    held.add_argument("--stage", type=Path, required=True)
    held.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = (prepare_fit(args.data, args.audit, args.epoch, args.out) if args.phase == "fit"
              else prepare_eval(args.stage, args.out))
    print(json.dumps({k: result[k] for k in ("peaks", "selected_scans", "outputs", "usage")}), flush=True)


if __name__ == "__main__":
    main()
