"""A measured TRAIN sampler for the frozen panel allowlist.

Each index yields one authenticated owner-complete block. The original scan
axis means physical SpectrumStore positions, never the metadata spec_id field.
A writer's local row numbers index only the returned block.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from scripts.discovery import panel_allowlist as allowed

CORPUS = Path("data/corpus/spectra_store")
LIBRARY = Path("data/library_open_v2/spectra_store")
STRUCTURES = LIBRARY.parent / "structures.parquet"
RELEASE = Path("data/tmp/panel_spectra_20261211/receipt.json")
LIBRARY_META = "8bec3d6eac5f5ec668704ca444650f800c0a04df7717e2a5ca5cbd04e887e8cd"
ADDUCTS_SHA = "154a3879e57401fd0c7229edbfcfa232cbde5903c299003a767072d74b0eadb6"
RECEIPT_SHA = "b2397ccc64e99ae2811cda7d70a36a61c1ca3d51da3e4f2722431062cd97ebdb"
OWNERS_PER_BLOCK = 256
COLUMNS = ("scan", "mol_id", "precursor_mz", "adduct_id", "lib_id", "domain_id", "high_res")


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def observed_sources() -> dict[str, str]:
    """Authenticate the physical namespaces expected by Allowlist.require_pairs."""
    meta = receipt.file_digest(CORPUS / "meta.parquet")["sha256"]
    structures = receipt.file_digest(STRUCTURES)["sha256"]
    _require((meta, structures) == (allowed.METADATA_SHA, allowed.STRUCTURES_SHA), "changed input namespace")
    return dict(metadata_sha256=meta, structures_sha256=structures)


def _array(root: Path, name: str, dtype: str, ndim: int = 1) -> np.ndarray:
    data = np.asarray(np.load(root / (name + ".npy"), mmap_mode="r", allow_pickle=False))
    _require(data.dtype == np.dtype(dtype) and data.ndim == ndim, f"invalid {name} layout")
    return data


def _digest(columns: dict[str, np.ndarray]) -> str:
    """Bind names, dimensions, types and all bytes, including missing CE encodings."""
    state = hashlib.sha256()
    for name, values in columns.items():
        state.update(json.dumps([name, values.dtype.str, values.shape]).encode())
        state.update(np.ascontiguousarray(values).view(np.uint8))
    return state.hexdigest()


def _immutable(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class TrainingBatch:
    scan: np.ndarray
    mol_id: np.ndarray
    precursor_mz: np.ndarray
    adduct_id: np.ndarray
    lib_id: np.ndarray
    domain_id: np.ndarray
    high_res: np.ndarray
    owner_offsets: np.ndarray
    ce: np.ndarray
    peak_off: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray
    _vocab: tuple[str, ...]

    def __len__(self):
        return len(self.scan)

    @property
    def owners(self) -> np.ndarray:
        return self.mol_id[self.owner_offsets[:-1]]

    @property
    def adducts(self):
        from casmi.spectra import AdductVocab

        return AdductVocab(list(self._vocab))

    def digest(self) -> str:
        return _digest({f.name: getattr(self, f.name) for f in fields(self) if f.name != "_vocab"})

    def writer(self, vocab):
        """Native measured V5 inputs, retaining the raw arrays separately."""
        from casmi.aligned.pack import PEAKS_LOSSLESS, Acquired

        return Acquired.of(self, np.arange(len(self), dtype=np.int64), vocab, peaks=PEAKS_LOSSLESS)


def _coordinates(frame: pl.DataFrame, offsets: np.ndarray, peak_count: int) -> tuple[np.ndarray, str]:
    scans = frame["scan"].to_numpy().astype(np.int64)
    _require(len(scans) and scans.min() >= 0 and scans.max() + 1 < len(offsets), "unknown scan offset")
    starts, stops = offsets[scans], offsets[scans + 1]
    _require(
        np.all(starts >= 0)
        and np.all(stops <= peak_count)
        and np.all(stops > starts)
        and np.all(starts[1:] >= stops[:-1])
        and np.array_equal(stops - starts, frame["n_peaks"].to_numpy()),
        "invalid approved peak spans",
    )
    return starts, _digest(dict(scans=scans, starts=starts, stops=stops))


def _metadata(root: Path, access: allowed.Allowlist, sources: dict) -> tuple[pl.DataFrame, tuple]:
    path = root / "meta.parquet"
    if root == LIBRARY:
        _require(receipt.file_digest(path)["sha256"] == LIBRARY_META, "changed library metadata")
    else:
        _require(root == CORPUS, "unexpected spectrum store")
    vocab = (root / "adducts.txt").read_bytes()
    _require(hashlib.sha256(vocab).hexdigest() == ADDUCTS_SHA, "changed adduct vocabulary")
    names = tuple(vocab.decode().splitlines())
    approved = access.pairs
    frame = (
        pl.scan_parquet(path)
        .with_row_index("scan")
        .filter(pl.col("scan").is_in(pl.Series(approved[:, 0]).implode()))
        .select(*COLUMNS, "adduct", "n_peaks")
        .collect()
        .sort("scan")
    )
    scans, owners = (frame[k].to_numpy() for k in ("scan", "mol_id"))
    _require(
        np.array_equal(scans, approved[:, 0]) and not any(frame.null_count().row(0)), "lost scan metadata"
    )
    access.require_pairs(scans, owners, **sources)
    _require(
        frame["adduct_id"].min() >= 0
        and frame["adduct_id"].max() < len(names)
        and pl.Series(names).gather(frame["adduct_id"]).equals(frame["adduct"]),
        "unresolved adduct",
    )
    return frame.drop("adduct"), names


class _Projection:
    """Only this internal boundary holds source maps. Every returned array is a detached fit projection."""

    def __init__(self, root: Path, access: allowed.Allowlist, sources: dict):
        frame, self.vocab = _metadata(root, access, sources)
        self.mz = _array(root, "mz", "<f8")
        self.intensity = _array(root, "intensity", "<f4")
        self.ce = _array(root, "ce", "<f4", 2)
        offsets = _array(root, "peak_off", "<i8")
        _require(
            len(self.mz) == len(self.intensity) and self.ce.shape == (len(offsets) - 1, 6),
            "incompatible store arrays",
        )
        starts, self.coordinates = _coordinates(frame, offsets, len(self.mz))
        ordered = frame.with_columns(pl.Series("start", starts)).sort("mol_id", "scan")
        self.columns = {k: ordered[k].to_numpy() for k in ordered.columns}
        owner = self.columns["mol_id"]
        self.offsets = np.flatnonzero(np.r_[True, owner[1:] != owner[:-1], True])
        _require(len(self.offsets) == allowed.OWNERS + 1, "incomplete owner roster")

    def __len__(self):
        return (len(self.offsets) - 2) // OWNERS_PER_BLOCK + 1

    def __reduce__(self):
        raise TypeError("source maps cannot be sent to a worker")

    def block(self, index: int) -> TrainingBatch:
        if not (type(index) is int or isinstance(index, np.integer)) or not 0 <= index < len(self):
            raise IndexError("invalid owner block")
        start = int(index) * OWNERS_PER_BLOCK
        groups = self.offsets[start : start + OWNERS_PER_BLOCK + 1]
        sl = slice(groups[0], groups[-1])
        cols = {k: _immutable(self.columns[k][sl]) for k in COLUMNS}
        lengths = self.columns["n_peaks"][sl]
        off = np.r_[np.int64(0), np.cumsum(lengths, dtype=np.int64)]
        # Read exactly the approved ragged rows, without copying intervening scans.
        pos = np.repeat(self.columns["start"][sl] - off[:-1], lengths)
        pos += np.arange(len(pos))
        return TrainingBatch(
            **cols,
            owner_offsets=_immutable(groups - groups[0]),
            ce=_immutable(self.ce[cols["scan"]]),
            peak_off=_immutable(off),
            mz=_immutable(self.mz[pos]),
            intensity=_immutable(self.intensity[pos]),
            _vocab=self.vocab,
        )


def _header(sources: dict, projection: _Projection) -> dict:
    return dict(
        schema="casmi.board.train-spectra.v1",
        **sources,
        adducts_sha256=ADDUCTS_SHA,
        library_metadata_sha256=LIBRARY_META,
        pairs_sha256=allowed.PAIRS_SHA,
        scans=allowed.SCANS,
        owners=allowed.OWNERS,
        owners_per_block=OWNERS_PER_BLOCK,
        spans_sha256=projection.coordinates,
        allow_evaluation=False,
        allow_promotion=False,
    )


class TrainingSpectra:
    """Index blocks by number for a disjoint worker partition or iterate in physical owner order."""

    def __init__(self):
        raw = RELEASE.read_bytes()
        _require(hashlib.sha256(raw).hexdigest() == RECEIPT_SHA, "changed measurement receipt")
        spec = json.loads(raw)
        self._digests = spec.pop("blocks")
        sources = observed_sources()
        self._projection = _Projection(CORPUS, allowed.Allowlist(), sources)
        _require(
            _header(sources, self._projection) == spec and len(self._projection) == len(self._digests),
            "changed source or approved spans",
        )

    def __len__(self):
        return len(self._projection)

    def __reduce__(self):
        # Reopen verified read-only maps under spawn. Array pickling would
        # otherwise serialize the entire corpus, including non-training rows.
        return TrainingSpectra, ()

    def __getitem__(self, index: int) -> TrainingBatch:
        batch = self._projection.block(index)
        _require(batch.digest() == self._digests[index], "changed acquisition content")
        return batch

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]


def _writer_check(block: TrainingBatch) -> int:
    from casmi.aligned.pack import PEAKS_LOSSLESS

    projected = block.writer(vocab=None)
    _require(
        np.array_equal(projected.s_pmz, block.precursor_mz)
        and np.array_equal(projected.s_adduct, block.adduct_id)
        and np.array_equal(projected.s_ce, block.ce, equal_nan=True)
        and np.array_equal(np.diff(projected.peak_off), np.minimum(np.diff(block.peak_off), PEAKS_LOSSLESS)),
        "writer changed physical rows",
    )
    return len(projected.p_mz)


def main():
    import argparse

    from casmi import usage

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--writer-check",
        action="store_true",
        help="Also verify native Writer preprocessing on one full block",
    )
    args = parser.parse_args()
    scans = owners = peaks = kept = 0
    with usage.Scope() as scope:
        data = TrainingSpectra()
        for i, batch in enumerate(data):
            scans += len(batch)
            owners += len(batch.owners)
            peaks += len(batch.mz)
            if args.writer_check and i == 0:
                kept = _writer_check(batch)
        _require(scans == allowed.SCANS and owners == allowed.OWNERS, "incomplete verification")
    print(
        json.dumps(
            dict(
                receipt_sha256=RECEIPT_SHA,
                blocks=len(data),
                scans=scans,
                owners=owners,
                raw_peaks=peaks,
                first_block_writer_peaks=kept if args.writer_check else None,
                process=usage.process(),
                scope=scope.report(),
            )
        )
    )


if __name__ == "__main__":
    main()
