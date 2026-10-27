"""Read-only dense spectrum subsets with explicit physical-position witnesses.

This loader preserves selected source values, not training permission or source
history. Callers own the original packet/ownership and numerical admission.
Raw spec_id is provenance; it is never used as a SpectrumStore row position.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from casmi.cache import random_access
from casmi.spectra import MAX_CE_VALUES, AdductVocab


def _stamp(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def _integers(values, *, unique=False):
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("explicit integer physical positions required")
        value = int(value)
        if not 0 <= value <= np.iinfo(np.int64).max:
            raise ValueError("physical position outside nonnegative int64 range")
        result.append(value)
    if unique and len(result) != len(set(result)):
        raise ValueError("duplicate physical positions in subset basis")
    return result


def _sealed_bytes(path, expected, cap):
    with path.open("rb") as source:
        data = source.read(cap + 1)
    if len(data) > cap or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("source byte seal or size cap differs")
    return data


def exact_cache_rows(path: Path, expected_sha256: str, smiles: Sequence[str], *, max_bytes=16 * 1024**2):
    """Resolve exact spellings from a pinned SMALL map, preserving request duplicates.

    Expected map columns are smiles:string and cache_row:int64. This does not
    consult/extend a cache, normalize identities or prove its generation/permission;
    the caller must bind that history separately to this map's expected byte seal.
    """
    path = Path(path)
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("positive exact-map byte cap required")
    if any(type(s) is not str or not s for s in smiles):
        raise ValueError("exact nonempty original SMILES strings required")
    table = pq.read_table(io.BytesIO(_sealed_bytes(path, expected_sha256, max_bytes)), use_threads=False)
    if (
        table.schema.names != ["smiles", "cache_row"]
        or table.schema.field("cache_row").type != pa.int64()
        or not (
            pa.types.is_string(table.schema.field("smiles").type)
            or pa.types.is_large_string(table.schema.field("smiles").type)
        )
    ):
        raise ValueError("exact cache map schema required")
    mapping = {}
    for row in table.to_pylist():
        key, index = row["smiles"], row["cache_row"]
        if type(key) is not str or not key or key in mapping or type(index) is not int or index < 0:
            raise ValueError("ambiguous or invalid exact cache map row")
        mapping[key] = index
    if any(s not in mapping for s in smiles):
        raise ValueError("unknown exact cache spelling; no featurization or canonicalization")
    result = np.array([mapping[s] for s in smiles], np.int64)
    result.flags.writeable = False
    return result


class SpectrumSubset:
    """Selected values in basis order, exposing SpectrumStore's Collator/score API.

    Arrays are copied, so worker transfer does not map/load the full source CE or
    metadata table. Metadata decoding streams only intersecting Parquet row groups;
    row-group granularity can still require scanning many unselected metadata rows.
    Source file stamps detect concurrent changes; they are not historical witnesses.
    Raw spec_id values are opaque provenance, including duplicates or nulls.
    """

    def __init__(
        self,
        path: Path,
        positions: Sequence[int],
        *,
        expected_vocabulary_sha256: str,
        batch_size=4096,
        max_selected_bytes=256 * 1024**2,
    ):
        if type(batch_size) is not int or not 1 <= batch_size <= 65536:
            raise ValueError("bounded metadata batch size required")
        if type(max_selected_bytes) is not int or max_selected_bytes < 1:
            raise ValueError("positive selected byte cap required")
        basis = _integers(positions, unique=True)
        self.path = Path(path)
        names = ("adducts.txt", "meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy", "ce.npy")
        before = {name: _stamp(self.path / name) for name in names}
        vocab = _sealed_bytes(self.path / "adducts.txt", expected_vocabulary_sha256, 65536)
        vocab_names = vocab.decode("utf-8").split("\n")
        if any(not name for name in vocab_names) or len(set(vocab_names)) != len(vocab_names):
            raise ValueError("ambiguous adduct vocabulary")
        self.adducts = AdductVocab(vocab_names)
        parquet = pq.ParquetFile(self.path / "meta.parquet", pre_buffer=False)
        if len(set(parquet.schema_arrow.names)) != len(parquet.schema_arrow.names):
            raise ValueError("ambiguous metadata column names")
        required = ("mol_id", "precursor_mz", "adduct_id", "lib_id", "domain_id", "high_res")
        if any(name not in parquet.schema_arrow.names for name in required):
            raise ValueError("required source metadata columns missing")
        n = parquet.metadata.num_rows
        if any(i >= n for i in basis):
            raise ValueError("unknown physical spectrum position")
        arrays = {
            name: np.load(self.path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            for name in ("mz", "intensity", "peak_off", "ce")
        }
        for array in arrays.values():
            random_access(array)
        mz, intensity, off, ce = (arrays[k] for k in ("mz", "intensity", "peak_off", "ce"))
        if (
            mz.dtype != np.float64
            or mz.ndim != 1
            or intensity.dtype != np.float32
            or intensity.shape != mz.shape
            or off.dtype != np.int64
            or off.shape != (n + 1,)
            or ce.dtype != np.float32
            or ce.shape != (n, MAX_CE_VALUES)
        ):
            raise ValueError("original spectrum array dtype/shape mismatch")
        if int(off[0]) != 0 or int(off[-1]) != len(mz):
            raise ValueError("source offset endpoints differ from peak arrays")
        spans = [(int(off[i]), int(off[i + 1])) for i in basis]
        if any(a < 0 or b < a or b > len(mz) for a, b in spans):
            raise ValueError("invalid selected peak span")
        lengths = [b - a for a, b in spans]
        total = sum(lengths)
        selected_bytes = total * 12 + len(basis) * MAX_CE_VALUES * 4 + (len(basis) + 1) * 8
        if total > np.iinfo(np.int64).max or selected_bytes > max_selected_bytes:
            raise ValueError("selected spectrum byte cap exceeded before payload copy")
        self.meta, groups, scanned = self._metadata(
            parquet, basis, batch_size, max_selected_bytes - selected_bytes
        )
        for name in ("precursor_mz", "adduct_id", "lib_id", "domain_id"):
            if self.meta[name].null_count():
                raise ValueError("null selected model condition field")
        self.positions = np.array(basis, np.int64)
        self._physical_to_dense = {physical: dense for dense, physical in enumerate(basis)}
        witness = {"dense_index": np.arange(len(basis), dtype=np.int64), "physical_position": self.positions}
        if "spec_id" in self.meta.columns:
            witness["raw_spec_id"] = self.meta["spec_id"]
        self.position_witness = pl.DataFrame(witness)
        self.peak_off = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        self.mz = np.empty(total, np.float64)
        self.intensity = np.empty(total, np.float32)
        for dense, (a, b) in enumerate(spans):
            target = slice(self.peak_off[dense], self.peak_off[dense + 1])
            self.mz[target] = mz[a:b]
            self.intensity[target] = intensity[a:b]
        self.ce = np.array(ce[basis], dtype=np.float32, copy=True, order="C")
        for name in required:
            setattr(self, name, self.meta[name].to_numpy())
        self.metadata_row_groups = tuple(groups)
        self.metadata_rows_scanned = scanned
        self.vocabulary_sha256 = expected_vocabulary_sha256
        if any(_stamp(self.path / name) != value for name, value in before.items()):
            raise ValueError("source store changed during subset construction")
        self.source_stamps = before
        self._readonly()

    @staticmethod
    def _metadata(parquet, basis, batch_size, byte_cap):
        wanted = np.array(sorted(basis), np.int64)
        retained, physical_rows, groups = [], [], []
        begin = scanned = retained_bytes = 0
        for group in range(parquet.num_row_groups):
            end = begin + parquet.metadata.row_group(group).num_rows
            lo, hi = np.searchsorted(wanted, [begin, end])
            if lo != hi:
                groups.append(group)
                position = begin
                for batch in parquet.iter_batches(
                    row_groups=[group], batch_size=batch_size, use_threads=False
                ):
                    stop = position + batch.num_rows
                    left, right = np.searchsorted(wanted, [position, stop])
                    scanned += batch.num_rows
                    if left != right:
                        rows = wanted[left:right]
                        selected = batch.take(pa.array(rows - position, type=pa.int64()))
                        retained_bytes += selected.nbytes
                        if retained_bytes > byte_cap:
                            raise ValueError("selected metadata byte cap exceeded")
                        retained.append(selected)
                        physical_rows.extend(rows.tolist())
                    position = stop
                if position != end:
                    raise ValueError("metadata row group count changed")
            begin = end
        if len(physical_rows) != len(basis) or len(set(physical_rows)) != len(basis):
            raise ValueError("missing or ambiguous physical metadata rows")
        table = pa.Table.from_batches(retained, schema=parquet.schema_arrow)
        order = {physical: i for i, physical in enumerate(physical_rows)}
        table = table.take(pa.array([order[i] for i in basis], type=pa.int64()))
        return pl.from_arrow(table), groups, scanned

    @property
    def physical_to_dense(self):
        return MappingProxyType(self._physical_to_dense)

    def remap_positions(self, positions: Sequence[int]):
        values = _integers(positions)
        if any(i not in self._physical_to_dense for i in values):
            raise ValueError("unknown physical position in query request")
        return [self._physical_to_dense[i] for i in values]

    def remap_queries(self, queries: Mapping[int, Sequence[int]]):
        return {qid: self.remap_positions(positions) for qid, positions in queries.items()}

    def __len__(self):
        return len(self.positions)

    def peaks(self, dense_index):
        values = _integers([dense_index])
        if values[0] >= len(self):
            raise ValueError("dense spectrum index outside subset")
        a, b = self.peak_off[values[0] : values[0] + 2]
        return self.mz[a:b], self.intensity[a:b]

    def _readonly(self):
        for value in self.__dict__.values():
            if isinstance(value, np.ndarray):
                value.flags.writeable = False

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._readonly()
