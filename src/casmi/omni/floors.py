"""Detection-floor augmentation: training spectra as an acquisition with a higher detection floor would record them.

A test acquisition's floor is unknown, and a serve-time floor of 1% of the base peak costs omni and kin2 alike about
.02 on W1 (omni2's degraded read, ABLATIONS 2026-11-20). So a training step reads each spectrum either as recorded or
through a random relative floor, and the network learns from what a floor removes and can read the floor from the
spectrum itself (lead, 2026-11-20).

Pack (`build`). One `PackedSpectra` of 1 + len(FLOORS) blocks of the source pack's rows: block 0 the pack itself,
block k its spectra under floor FLOORS[k - 1] (spectrum s of block k is row k * N + s). A floor keeps the peaks at or
above that fraction of the base peak's intensity (`evaluate.DegradedSpectra`'s float32 compare on the source store's
intensities). It commutes with the pack's cut to its strongest peaks (both keep a top slice by intensity), so a block
is derived from the packed peaks: of the r source peaks over the floor, the strongest min(r, packed) by weight, the
weights normalised again. The count comes from the intensities, not from a threshold on the weights: those are
sqrt-normalised float32, which lose the exact ties of peaks recorded on a grid (base peak 1, steps of .001) that sit on a
decimal floor. Raw counts (`raw_peaks.npy`, read in place of `omni.data.store_peak_counts` by training only): r, 513
for a spectrum the store holds at its 512-peak limit whose floor keeps all 512; a floor that thins the packed peaks
keeps r of them, so its spectrum is not marked cut.

Draw (`FloorDraw`). Per step, per distinct spectrum: block 0 with probability `none`, else a floor uniformly from
FLOORS, a counter hash of (seed, step, spectrum), so every instance of a spectrum in a step reads the same block (a
list's candidates are scored on the same spectrum). A floor only removes peaks, so the base pack's costs and edge counts
bound every block's: plans are unchanged.

  python -m casmi.omni.floors --spectra data/e2s/kgroups/spectra --out data/e2s/floors128      (CPU, chunked)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from casmi.omni.contracts import PEAK_POWER

FLOORS = tuple(0.0025 * 2 ** (k / 2) for k in range(7))  # .25% to 2% of the base peak, a factor sqrt(2) apart
NONE = 0.5  # the share of spectra read as recorded
CHUNK = 1 << 15  # spectra a chunk: its peaks and one floor's mask at a time are what memory holds
PER_SPECTRUM = ("adduct_id", "lib_id", "domain_id", "ce", "precursor_mz", "charge", "carrier_mass", "carrier_h", "kept")


def _segments(off: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Entries of spectra `ids` (each non-empty) in a CSR column with offsets `off`: their indices, each spectrum's
    start within them and its length."""
    a, n = off[ids], off[ids + 1] - off[ids]
    assert (n > 0).all(), "a kept spectrum without peaks"
    start = np.r_[0, np.cumsum(n)[:-1]]
    idx = np.repeat(a - start, n) + np.arange(int(n.sum()))
    return idx, start, n


def _source_counts(store: Path, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per floor (rows), each spectrum's source-store peaks at or above it (`DegradedSpectra`'s compare), and whether
    the store clipped it: one floor's mask at a time."""
    from casmi.data.corpus import MAX_PEAKS

    it = np.load(store / "intensity.npy", mmap_mode="r")
    idx, start, n = _segments(np.load(store / "peak_off.npy", mmap_mode="r"), ids)
    x = np.asarray(it[idx], np.float32)
    top = np.repeat(np.maximum.reduceat(x, start), n)
    counts = np.stack([np.add.reduceat(x >= np.float32(f) * top, start, dtype=np.int64) for f in FLOORS])
    return counts, n == MAX_PEAKS


def _ranks(w: np.ndarray, start: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Each peak's rank by weight, strongest 0, within its spectrum (spectra at `start`, `n` long)."""
    spec = np.repeat(np.arange(len(n)), n)
    order = np.lexsort((-w, spec))
    rank = np.empty(len(w), np.int64)
    rank[order] = np.arange(len(w)) - np.repeat(start, n)
    return rank


def build(spectra: Path, out: Path, store: Path | None = None, chunk: int = CHUNK, log=print) -> dict:
    """The floor pack (module docstring) of the pack at `spectra`, built from the `SpectrumStore` at `store` (default
    the corpus's; rows aligned) into `out`, which must not exist: chunked, so memory holds a chunk's peaks."""
    from casmi.data.corpus import MAX_PEAKS
    from casmi.e2s.kpack import PackedSpectra
    from casmi.omni.data import store_peak_counts
    from casmi.spectra import CORPUS

    t0 = time.monotonic()
    store = CORPUS / "spectra_store" if store is None else store
    if out.exists():
        raise FileExistsError(f"{out}: a floor pack is written once")
    src = PackedSpectra.load(spectra)
    N, K = len(src.off) - 1, len(FLOORS)
    ids = np.flatnonzero(np.asarray(src.kept))
    off = np.asarray(src.off)
    base_n = np.diff(off)
    raw = np.tile(store_peak_counts(src, store), K + 1)
    lens = np.zeros((K, N), np.int64)
    chunks = [ids[a:a + chunk] for a in range(0, len(ids), chunk)]
    for c in chunks:  # pass 1: each block's peak counts, and the raw counts
        counts, clipped = _source_counts(store, c)
        lens[:, c] = np.minimum(counts, base_n[c][None])
        raw.reshape(K + 1, N)[1:, c] = np.where(clipped[None] & (counts == MAX_PEAKS), MAX_PEAKS + 1, counts)
    block_off = np.r_[0, np.cumsum(np.r_[base_n, lens.reshape(-1)])].astype(np.int64)
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True)
    peaks = {k: np.lib.format.open_memmap(tmp / f"{k}.npy", "w+", getattr(src, k).dtype, (int(block_off[-1]),))
             for k in ("mz", "w")}
    for k, v in peaks.items():  # block 0: the pack itself
        col = getattr(src, k)
        for a in range(0, len(col), 1 << 26):
            e = min(a + (1 << 26), len(col))
            v[a:e] = col[a:e]
    for c in chunks:  # pass 2: the floored blocks
        idx, start, n = _segments(off, c)
        w, mz = np.asarray(src.w[idx]), np.asarray(src.mz[idx])
        spec, rank = np.repeat(np.arange(len(c)), n), _ranks(w, start, n)
        for f in range(K):
            m = rank < np.repeat(lens[f, c], n)
            wf = w[m] / np.add.reduceat(np.where(m, w, 0), start)[spec[m]]
            dst = _segments(block_off, (f + 1) * N + c)[0]
            peaks["w"][dst] = wf.astype(peaks["w"].dtype)
            peaks["mz"][dst] = mz[m]
    for v in peaks.values():
        v.flush()
    np.save(tmp / "off.npy", block_off)
    for k in PER_SPECTRUM:
        np.save(tmp / f"{k}.npy", np.concatenate([np.asarray(getattr(src, k))] * (K + 1)))  # blocks of rows
    np.save(tmp / "raw_peaks.npy", raw.astype(np.int32))
    kept_peaks = lens[:, ids].mean(axis=1)
    summary = {"source": str(spectra.resolve()), "store": str(store.resolve()), "spectra": N, "kept": len(ids),
               "floors": list(FLOORS), "peak_power": PEAK_POWER,
               "peaks_mean": {"none": float(base_n[ids].mean()), **{f"{f:.4g}": float(x) for f, x in zip(FLOORS, kept_peaks, strict=True)}},
               "thinned_share": {f"{f:.4g}": float((lens[i, ids] < base_n[ids]).mean()) for i, f in enumerate(FLOORS)},
               "cut_share": {"none": float((raw[:N][ids] > base_n[ids]).mean()),
                             **{f"{f:.4g}": float((raw[(i + 1) * N:(i + 2) * N][ids] > lens[i, ids]).mean())
                                for i, f in enumerate(FLOORS)}},
               "seconds": time.monotonic() - t0}
    (tmp / "floors.json").write_text(json.dumps(summary, indent=1) + "\n")
    tmp.rename(out)
    log(json.dumps(summary))
    return summary


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64's finaliser, elementwise on uint64."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@dataclass(frozen=True)
class FloorDraw:
    """Each step's block per spectrum (module docstring, "Draw") over a floor pack of `n` source spectra and `floors`
    floor blocks."""

    n: int
    floors: int
    none: float = NONE
    seed: int = 0

    @classmethod
    def of(cls, pack: Path, none: float = NONE, seed: int = 0) -> FloorDraw:
        info = json.loads((pack / "floors.json").read_text())
        return cls(info["spectra"], len(info["floors"]), none, seed)

    def blocks(self, spec: np.ndarray, step: int) -> np.ndarray:
        with np.errstate(over="ignore"):
            key = _mix(np.uint64(self.seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(step))
            u = (_mix(np.asarray(spec, np.uint64) ^ key) >> np.uint64(11)).astype(np.float64) * 2.0**-53
        if self.none >= 1:
            return np.zeros(len(u), np.int64)
        k = 1 + np.floor((u - self.none) / (1 - self.none) * self.floors).astype(np.int64)
        return np.where(u < self.none, 0, np.minimum(k, self.floors))

    def __call__(self, spec: np.ndarray, step: int) -> np.ndarray:
        spec = np.asarray(spec, np.int64)
        assert (spec < self.n).all(), "a spectrum outside the source pack"
        return spec + self.blocks(spec, step) * self.n

    def batches(self, batches: tuple, step: int) -> tuple:
        """A step's batches (`ktrain.StepBatches.step`'s: NLL items, then rank units or a `UnitStream`) with every
        spectrum id read through its block."""
        from casmi.omni.data import UnitStream

        def one(b):
            if isinstance(b, UnitStream):
                return replace(b, spec=self(b.spec, step))
            *head, spec = b
            return (*head, self(spec, step))

        return tuple(one(b) for b in batches)


@dataclass(frozen=True)
class FloorPack:
    """What training collates read under floors: the pack's spectra, its raw counts (None where the shapes carry
    none) and the draw. Reads stay on the source pack and its counts: a read is the test's acquisition, not augmented."""

    spectra: object  # `kpack.PackedSpectra`
    raw_peaks: np.ndarray | None
    draw: FloorDraw

    @classmethod
    def load(cls, pack: Path, source: Path, raw: bool, none: float = NONE, seed: int = 0) -> FloorPack:
        """The floor pack at `pack`, asserted built from the spectra pack at `source`."""
        from casmi.e2s.kpack import PackedSpectra

        info = json.loads((pack / "floors.json").read_text())
        assert Path(info["source"]) == source.resolve(), f"{pack} is a floor pack of {info['source']}"
        return cls(PackedSpectra.load(pack), np.load(pack / "raw_peaks.npy", mmap_mode="r") if raw else None,
                   FloorDraw.of(pack, none, seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectra", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--store", type=Path)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    args = ap.parse_args()
    build(args.spectra, args.out, args.store, args.chunk)


if __name__ == "__main__":
    main()
