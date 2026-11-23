"""Kaggle's read-only catalogue of fp and molgraph records: `casmi.structure.featurise` copies a structure's records
from it into the writable stores rather than computing them (`rows_of`, `interleave`)."""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import rdkit
from numba import njit

from casmi.cache import KEY_ARRAYS, KeyedStore, KeyIndex

MANIFEST = "casmi-inverse-catalogue.json"
FORMAT = "casmi.inverse-catalogue.v1"
ENV = "CASMI_INVERSE_CATALOGUE"
PIN = "CASMI_INVERSE_CATALOGUE_SHA256"
FP = "fp_morgan3-4096_ap2048_tt1024"
GRAPH = "molgraph_a9_b3_max128"
KINDS = {FP: ("fp", "idx", "val"), GRAPH: ("graph", "idx")}  # the catalogue's stores by root name
STORE_KINDS = {"fp": KINDS[FP], "molgraph": KINDS[GRAPH]}  # and by `casmi.structure.featurise` name
SHARD_FILES = ("fp_off.npy", "fp_idx.npy", "fp_val.npy", "graph_off.npy", "graph_idx.npy")
# The manifest and key-index ZIP take two of Kaggle's 50 data entries.
MAX_SHARD_ARCHIVES = 48


def shards_per_archive(count: int) -> int:
    return -(-count // MAX_SHARD_ARCHIVES)


def archive_stem(number: int) -> str:
    return f"payload-{number:03d}"


def payload_roots(root: Path, shards: list[dict]) -> dict[str, Path]:
    """Kaggle expands the archives into directories named after their ZIP stems."""
    if (root / "keys").is_dir():
        return dict.fromkeys([*(s["path"] for s in shards), "keys"], root)
    width = shards_per_archive(len(shards))
    count = -(-len(shards) // width)
    paths = {s["path"]: root / archive_stem(i // width) for i, s in enumerate(shards)}
    return paths | {"keys": root / archive_stem(count)}


@lru_cache(maxsize=4)
def open_catalogue(root: Path, digest: str):
    """The published digest pins the manifest and its payload receipts."""
    raw = (root / MANIFEST).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("inverse catalogue manifest digest mismatch")
    manifest = json.loads(raw)
    if manifest["format"] != FORMAT or manifest["rdkit"] != rdkit.__version__:
        raise ValueError("inverse catalogue format or RDKit version mismatch")
    shards = manifest["shards"]
    if not shards or any(Path(s["path"]).name != s["path"] or s["rows"] <= 0 for s in shards):
        raise ValueError("invalid inverse catalogue shard")
    payload = payload_roots(root, shards)
    key_path = f"keys/{manifest['rows']:012d}"
    required = {f"{s['path']}/{name}" for s in shards for name in SHARD_FILES}
    required |= {f"{key_path}/{name}.npy" for name in KEY_ARRAYS} | {f"{key_path}/keys.json"}
    if not required <= manifest["files"].keys():
        raise ValueError("inverse catalogue receipt lacks required files")
    for name, receipt in manifest["files"].items():
        path = Path(name)
        if (path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] not in payload
                or (payload[path.parts[0]] / path).stat().st_size != receipt["bytes"]):
            raise ValueError(f"inverse catalogue payload mismatch: {name}")
    index = KeyIndex(payload["keys"])
    count, key_arrays = index.open(manifest["catalogue_sha256"])
    dtypes = {"hash": np.uint64, "check": np.uint64, "row": np.int64}
    if (count != manifest["rows"] or key_arrays is None
            or any(a.shape != (count,) or a.dtype != dtypes[k] for k, a in key_arrays.items())):
        raise ValueError("inverse catalogue key index is incomplete")
    ends = np.cumsum([s["rows"] for s in shards], dtype=np.int64)
    if not len(ends) or ends[-1] != count:
        raise ValueError("inverse catalogue shard lengths do not match the key index")
    return manifest, index, key_arrays, ends


@lru_cache(maxsize=192)
def shard_columns(path: Path, kind: tuple[str, ...], count: int) -> dict[str, np.ndarray]:
    prefix, *names = kind
    cols = {name: np.load(path / f"{prefix}_{name}.npy", mmap_mode="r") for name in ("off", *names)}
    off = cols["off"]
    idx = np.uint16 if prefix == "fp" else np.uint8
    if (off.shape != (count + 1,) or off.dtype != np.int64 or off[0] != 0
            or cols["idx"].shape != (off[-1],) or cols["idx"].dtype != idx
            or ("val" in cols and (cols["val"].shape != (off[-1],) or cols["val"].dtype != np.uint8))):
        raise ValueError(f"invalid inverse catalogue CSR layout: {path}")
    return cols


def spans(columns: dict[str, np.ndarray], rows: np.ndarray):
    offsets = columns["off"]
    starts = offsets[rows]
    lengths = offsets[rows + 1] - starts
    if ((starts < 0) | (lengths < 0) | (starts + lengths > offsets[-1])).any():
        raise ValueError("inverse catalogue record offsets outside payload")
    return starts, lengths


@njit(cache=True, nogil=True)
def copy_records(source, starts, lengths, destination, offsets):
    for i in range(len(starts)):
        start, length, offset = starts[i], lengths[i], offsets[i]
        destination[offset:offset + length] = source[start:start + length]


def gather(columns: dict[str, np.ndarray], rows: np.ndarray):
    starts, lengths = spans(columns, rows)
    offsets = np.cumsum(lengths) - lengths
    values = {}
    for name, array in columns.items():
        if name != "off":
            output = np.empty(lengths.sum(), array.dtype)
            copy_records(array, starts, lengths, output, offsets)
            values[name] = output
    return values, lengths


def restore_order(parts, size, names):
    length = np.empty(size, np.int64)
    for positions, _, _, lengths in parts:
        length[positions] = lengths
    starts = np.cumsum(length) - length
    values = {name: np.empty(length.sum(), parts[0][1][name].dtype) for name in names}
    for positions, data, offsets, lengths in parts:
        for name, array in values.items():
            copy_records(data[name], offsets, lengths, array, starts[positions])
    return values, {"off": length}


def rows_of(root: Path, smiles: list[str]) -> np.ndarray:
    """Each of `smiles`' row in the catalogue at `root` (pinned by `PIN`), -1 where it holds none."""
    _, index, arrays, _ = open_catalogue(root, os.environ[PIN])
    rows = np.full(len(smiles), -1, np.int64)
    for start in range(0, len(smiles), KeyedStore.LOOKUP_CHUNK):
        pos, records = index.lookup(arrays, smiles[start:start + KeyedStore.LOOKUP_CHUNK])
        if ((records < 0) | (records >= len(arrays["row"]))).any():
            raise ValueError("inverse catalogue row outside the payload")
        rows[start + pos] = records
    return rows


def interleave(store: str, rows: np.ndarray, values: dict[str, np.ndarray], lengths: dict[str, np.ndarray]):
    """A chunk of the `store`'s records (`fp` or `molgraph`) in order: the catalogue's at `rows` (>= 0) and, in
    the others' places, the records made for them (`values`, `lengths`, in order), as `casmi.cache.CSRCache` takes
    them."""
    root, digest = Path(os.environ[ENV]), os.environ[PIN]
    kind = STORE_KINDS[store]
    manifest, index, _, ends = open_catalogue(root, digest)
    which = np.searchsorted(ends, rows, side="right")
    parts = []
    for shard in np.unique(which[rows >= 0]):
        positions = np.flatnonzero((which == shard) & (rows >= 0))
        base = ends[shard - 1] if shard else 0
        spec = manifest["shards"][shard]
        parent = root
        if index.root.parent != root:
            parent /= archive_stem(shard // shards_per_archive(len(ends)))
        columns = shard_columns(parent / spec["path"], kind, spec["rows"])
        offsets, n = spans(columns, rows[positions] - base)
        parts.append((positions, columns, offsets, n))
    made = np.flatnonzero(rows < 0)
    if len(made):
        n = lengths["off"]
        parts.append((made, values, np.cumsum(n) - n, n))
    return restore_order(parts, len(rows), kind[1:])
