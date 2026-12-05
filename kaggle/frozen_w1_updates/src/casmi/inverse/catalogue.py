"""Read-only catalogue records for the original writable W1 cache append."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import queue
import shutil
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import rdkit
from numba import njit

from casmi.cache import KEY_ARRAYS, ROOT, KeyIndex

MANIFEST = "casmi-inverse-catalogue.json"
FORMAT = "casmi.inverse-catalogue.v1"
ENV = "CASMI_INVERSE_CATALOGUE"
PIN = "CASMI_INVERSE_CATALOGUE_SHA256"
FP = "fp_morgan3-4096_ap2048_tt1024"
GRAPH = "molgraph_a9_b3_max128"
KINDS = {FP: ("fp", "idx", "val"), GRAPH: ("graph", "idx")}
# Morgan r2/2048 bit records (`chem.morgan_cache`) ship as no shard: a catalogue row's record is the on-bits of its
# packed fingerprint in the isomer store (`plan_morgan`).
MORGAN = "morgan2-2048"
ISOMERS = Path(os.environ["CASMI_ISOMERS_DIR"]) if os.environ.get("CASMI_ISOMERS_DIR") else ROOT / "data/e2s/isomers"  # `generate.guided.ISOMERS`, named without importing guided's stack
ISOMER_FILES = ("fp.npy", "db_to_row.npy")
# Kaggle's input mount (the kernel writer's `INPUT`): the isomer store is never read from it.
INPUT_MOUNT = Path(os.environ.get("CASMI_INPUT") or "/kaggle/input").resolve()
SHARD_FILES = ("fp_off.npy", "fp_idx.npy", "fp_val.npy", "graph_off.npy", "graph_idx.npy")
# The manifest and key-index ZIP take two of Kaggle's 50 data entries.
MAX_SHARD_ARCHIVES = 48
# A local mirror's catalogue rows (`mirror`), as sorted disjoint [start, stop) intervals: a key hit outside them is a
# miss, computed as without a catalogue.
SPANS = "mirror-spans.npy"
# Kaggle's input mount (gcsfuse, measured by marvintmb/casmi-io-probe) serves one read at a time: one thread reads
# 32-64 MiB requests at 104-165 MB/s, 4-16 concurrent ones 2.4-2.8 MB/s in all. So the mirror reads on one thread,
# in offset order, in requests of MIRROR_REQUEST bytes, and reads through a gap of up to MIRROR_GAP between two spans
# rather than open another request. 32 MiB is the best gap of maint's request model on the e2e, visible and hidden-like
# span sets (data/tmp/maint_20261123/catalogue/span_requests.json: break-even 30-60 MB; 64 MiB and more read worse).
MIRROR_REQUEST = 64 << 20
MIRROR_GAP = 32 << 20


def _check_forbidden_path_parts(path: Path, *, context: str, label: str) -> None:
    """Pure-stdlib forbidden-path guard matching the v14 launcher & release contract."""
    parts = [p.lower() for p in path.parts]
    for idx, part in enumerate(parts):
        if part.startswith("h2_frozen"):
            raise ValueError(f"{context}: forbidden sealed H2 {label} path rejected: {path}")
        if part == "splits" and idx + 1 < len(parts) and parts[idx + 1].startswith("h2"):
            raise ValueError(f"{context}: forbidden splits/h2* {label} path rejected: {path}")
        if part.startswith("nist"):
            raise ValueError(f"{context}: forbidden NIST {label} path rejected: {path}")
        if "pc_sid" in part or "pcsid" in part:
            raise ValueError(f"{context}: forbidden pc_sids {label} path rejected: {path}")


def _assert_confined_path(path: Path, *, allow_root: Path, context: str) -> Path:
    """Confine `path` (logical, raw symlink target, resolved target + forbidden-path guard) to `allow_root` BEFORE stat/mmap/open."""
    raw_p = Path(path)
    root_p = Path(allow_root)
    _check_forbidden_path_parts(raw_p, context=context, label="logical")
    _check_forbidden_path_parts(root_p, context=context, label="allow-root")
    if os.path.islink(root_p):
        _check_forbidden_path_parts(Path(os.readlink(root_p)), context=context, label="allow-root-symlink")
    root_norm = Path(os.path.normpath(os.path.abspath(os.fspath(root_p))))
    root_res = Path(os.path.realpath(os.fspath(root_p)))
    _check_forbidden_path_parts(root_res, context=context, label="allow-root-resolved")

    base_p = root_p
    try:
        rel_parts = raw_p.relative_to(root_p).parts
    except ValueError:
        try:
            rel_parts = raw_p.relative_to(root_res).parts
            base_p = root_res
        except ValueError as exc:
            raise ValueError(f"{context}: path {raw_p} is outside allowed root {root_p}") from exc
    if ".." in rel_parts:
        raise ValueError(f"{context}: parent traversal '..' rejected in confined path {raw_p}")

    cur = base_p
    for seg in rel_parts:
        cur = cur / seg
        if os.path.islink(cur):
            raw_link = Path(os.readlink(cur))
            _check_forbidden_path_parts(raw_link, context=context, label="symlink-target")
            cand = raw_link if raw_link.is_absolute() else cur.parent / raw_link
            cand_norm = Path(os.path.normpath(os.path.abspath(os.fspath(cand))))
            _check_forbidden_path_parts(cand_norm, context=context, label="symlink-normalized")
            if not cand_norm.is_relative_to(root_norm) and not cand_norm.is_relative_to(root_res):
                raise ValueError(
                    f"{context}: symlink component escapes allowed root {root_res}: {cur} -> {cand_norm}"
                )
            cur_res = Path(os.path.realpath(os.fspath(cur)))
            _check_forbidden_path_parts(cur_res, context=context, label="symlink-resolved")
            if not cur_res.is_relative_to(root_res):
                raise ValueError(
                    f"{context}: symlink component escapes allowed root {root_res}: {cur} -> {cur_res}"
                )

    if os.path.islink(raw_p):
        raw_link = Path(os.readlink(raw_p))
        _check_forbidden_path_parts(raw_link, context=context, label="symlink-target")
        cand = raw_link if raw_link.is_absolute() else raw_p.parent / raw_link
        cand_norm = Path(os.path.normpath(os.path.abspath(os.fspath(cand))))
        _check_forbidden_path_parts(cand_norm, context=context, label="symlink-normalized")
        if not cand_norm.is_relative_to(root_norm) and not cand_norm.is_relative_to(root_res):
            raise ValueError(f"{context}: resolved path escapes allowed root {root_res}: {raw_p} -> {cand_norm}")
    resolved = Path(os.path.realpath(os.fspath(raw_p)))
    _check_forbidden_path_parts(resolved, context=context, label="resolved")
    if not resolved.is_relative_to(root_res):
        raise ValueError(f"{context}: resolved path escapes allowed root {root_res}: {raw_p} -> {resolved}")
    return resolved


def shards_per_archive(count: int) -> int:
    return -(-count // MAX_SHARD_ARCHIVES)


def archive_stem(number: int) -> str:
    return f"payload-{number:03d}"


def payload_roots(root: Path, shards: list[dict]) -> dict[str, Path]:
    """Kaggle expands the archives into directories named after their ZIP stems."""
    _assert_confined_path(root, allow_root=root, context="payload_roots:root")
    keys_dir = root / "keys"
    if os.path.islink(keys_dir) or keys_dir.exists():
        _assert_confined_path(keys_dir, allow_root=root, context="payload_roots:keys")
    if keys_dir.is_dir():
        return dict.fromkeys([*(s["path"] for s in shards), "keys"], root)
    width = shards_per_archive(len(shards))
    count = -(-len(shards) // width)
    paths = {s["path"]: root / archive_stem(i // width) for i, s in enumerate(shards)}
    out = paths | {"keys": root / archive_stem(count)}
    for label, p_dir in out.items():
        _assert_confined_path(p_dir, allow_root=root, context=f"payload_roots:{label}")
    return out


@lru_cache(maxsize=4)
def open_catalogue(root: Path, digest: str):
    """The published digest pins the manifest and its payload receipts."""
    root = Path(root)
    _assert_confined_path(root, allow_root=root, context="open_catalogue:root")
    manifest_p = root / MANIFEST
    _assert_confined_path(manifest_p, allow_root=root, context="open_catalogue:manifest")
    raw = manifest_p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("inverse catalogue manifest digest mismatch")
    manifest = json.loads(raw)
    if manifest["format"] != FORMAT or manifest["rdkit"] != rdkit.__version__:
        raise ValueError("inverse catalogue format or RDKit version mismatch")
    shards = manifest["shards"]
    if not shards or any(
        not isinstance(s.get("path"), str)
        or not s["path"]
        or s["path"] in {".", ".."}
        or Path(s["path"]).name != s["path"]
        or s["rows"] <= 0
        for s in shards
    ):
        raise ValueError("invalid inverse catalogue shard")
    for s in shards:
        _check_forbidden_path_parts(Path(s["path"]), context="open_catalogue:shard", label="logical")
    payload = payload_roots(root, shards)
    key_path = f"keys/{manifest['rows']:012d}"
    required = {f"{s['path']}/{name}" for s in shards for name in SHARD_FILES}
    required |= {f"{key_path}/{name}.npy" for name in KEY_ARRAYS} | {f"{key_path}/keys.json"}
    if not required <= manifest["files"].keys():
        raise ValueError("inverse catalogue receipt lacks required files")
    for name, receipt in manifest["files"].items():
        if not isinstance(name, str) or not name.strip() or "\x00" in name or "\\" in name:
            raise ValueError(f"inverse catalogue payload mismatch: {name}")
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] not in payload:
            raise ValueError(f"inverse catalogue payload mismatch: {name}")
        _check_forbidden_path_parts(path, context="open_catalogue:payload", label="logical")
        member_path = payload[path.parts[0]] / path
        _assert_confined_path(member_path, allow_root=root, context=f"open_catalogue:payload:{name}")
        if member_path.stat().st_size != receipt["bytes"]:
            raise ValueError(f"inverse catalogue payload mismatch: {name}")
    # Confine KeyIndex directory and every version / array file to `root` BEFORE `KeyIndex.open()` stats or mmaps!
    keys_root = payload["keys"] / "keys"
    _assert_confined_path(keys_root, allow_root=root, context="open_catalogue:keys_root")
    expected_key_dir = payload["keys"] / key_path
    _assert_confined_path(expected_key_dir, allow_root=root, context="open_catalogue:key_dir")
    if keys_root.is_dir():
        with os.scandir(keys_root) as it:
            for entry in it:
                ep = Path(entry.path)
                _assert_confined_path(ep, allow_root=root, context=f"open_catalogue:keys_entry:{entry.name}")
                if entry.name[:1].isdigit() and ep.is_dir():
                    for kfile in ("keys.json", *(f"{k}.npy" for k in KEY_ARRAYS)):
                        kp = ep / kfile
                        if os.path.islink(kp) or kp.exists():
                            _assert_confined_path(kp, allow_root=root, context=f"open_catalogue:key_file:{entry.name}/{kfile}")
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
    path = Path(path)
    _assert_confined_path(path, allow_root=path, context="shard_columns:dir")
    prefix, *names = kind
    cols: dict[str, np.ndarray] = {}
    for name in ("off", *names):
        col_path = path / f"{prefix}_{name}.npy"
        _assert_confined_path(col_path, allow_root=path, context=f"shard_columns:{prefix}_{name}.npy")
        cols[name] = np.load(col_path, mmap_mode="r")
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


def _catalogue_chunk(task):
    root, digest, kind, rows, fallback, arg = task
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
        shard_dir = parent / spec["path"]
        _assert_confined_path(shard_dir, allow_root=root, context=f"_catalogue_chunk:shard:{spec['path']}")
        for col_name in ("off", *kind[1:]):
            _assert_confined_path(
                shard_dir / f"{kind[0]}_{col_name}.npy",
                allow_root=root,
                context=f"_catalogue_chunk:col:{spec['path']}/{kind[0]}_{col_name}.npy",
            )
        columns = shard_columns(shard_dir, kind, spec["rows"])
        offsets, lengths = spans(columns, rows[positions] - base)
        parts.append((positions, columns, offsets, lengths))
    missing = np.flatnonzero(rows < 0)
    if len(missing):
        values, lengths = fallback(arg)
        lengths = lengths["off"]
        parts.append((missing, values, np.cumsum(lengths) - lengths, lengths))
    return restore_order(parts, len(rows), kind[1:])


def plan(cache, smiles: list[str], chunk: int, workers: int, root: Path):
    """A plan for the same sorted append slots, from catalogue hits and ordinary misses."""
    digest = os.environ[PIN]
    _, index, arrays, _ = open_catalogue(root, digest)
    rows = np.full(len(smiles), -1, np.int64)
    for start in range(0, len(smiles), cache.LOOKUP_CHUNK):
        pos, records = index.lookup(arrays, smiles[start:start + cache.LOOKUP_CHUNK])
        if ((records < 0) | (records >= len(arrays["row"]))).any():
            raise ValueError("inverse catalogue row outside the payload")
        rows[start + pos] = records
    spans = root / SPANS
    if os.path.islink(spans) or spans.exists():
        _assert_confined_path(spans, allow_root=root, context="plan:spans")
    if spans.is_file():
        rows[~in_spans(rows, np.load(spans))] = -1
    tasks = []
    for start in range(0, len(smiles), chunk):
        part = rows[start:start + chunk]
        missing = [smiles[start + j] for j in np.flatnonzero(part < 0)]
        compute, args = cache.plan(missing, chunk, workers) if missing else (None, None)
        if compute is None:
            compute, arg = cache.compute_chunk, missing
        else:
            arg, = args
        tasks.append((root, digest, KINDS[cache.root.name], part, compute, arg))
    return _catalogue_chunk, tasks


def isomer_store(manifest: dict) -> Path | None:
    """The packed Morgan store (`ISOMERS`) when it covers this catalogue's database, rows for rows, and is on local
    disk: its meta.json names the database digest the manifest is bound to, its arrays have the shapes meta.json
    gives and its row map points inside them, and the catalogue holds every database row from the first. A store
    whose arrays are links, or resolve into Kaggle's input mount (which reads scattered pages at about 0.05 MB/s), is
    not used until the kernel has copied it locally: computing is faster than faulting it in. Any doubt about the
    store (absent, malformed, partial) answers None, so the rows are computed."""
    files = [ISOMERS / name for name in ISOMER_FILES]
    if (manifest.get("first_group", 0) != 0 or manifest["rows"] != manifest.get("catalogue_rows")
            or any(f.is_symlink() or not f.is_file() or f.resolve().is_relative_to(INPUT_MOUNT) for f in files)):
        return None
    try:
        meta = json.loads((ISOMERS / "meta.json").read_text())
        if meta["fingerprint"] != "morgan2-2048 bits" or meta["database"]["sha256"] != manifest["catalogue_sha256"]:
            return None
        fp, rows = _isomer_arrays(ISOMERS)
        if (fp.shape != (meta["rows"], 32) or rows.shape != (meta["database"]["rows"],)
                or len(rows) != manifest["rows"] or not _row_map_inside(ISOMERS)):
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return ISOMERS


@lru_cache(maxsize=2)
def _isomer_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    fp = np.load(path / "fp.npy", mmap_mode="r")
    rows = np.load(path / "db_to_row.npy", mmap_mode="r")
    if fp.ndim != 2 or fp.shape[1] != 32 or fp.dtype != np.uint64 or rows.dtype != np.int32:
        raise ValueError(f"invalid packed fingerprints at {path}")
    return fp, rows


@lru_cache(maxsize=2)
def _row_map_inside(path: Path) -> bool:
    """Whether every entry of the store's row map is -1 (row dropped) or a row of its fingerprints: one pass over the
    map, once a process (the parent's, before any worker reads the store)."""
    fp, rows = _isomer_arrays(path)
    return not len(rows) or (int(rows.min()) >= -1 and int(rows.max()) < len(fp))


def unpack_morgan(fp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(on-bit indices, concatenated, as uint16; per-row counts) of packed rows `fp`: `chem.pack_morgan` inverted, so
    the records `chem._morgan_bits_chunk` computes (ascending bits; an unparsable drawing's zero row is empty)."""
    bits = np.unpackbits(np.ascontiguousarray(fp).view(np.uint8), axis=1)
    _, idx = np.nonzero(bits)
    return idx.astype(np.uint16), bits.sum(1, dtype=np.int64)


def _morgan_chunk(task):
    path, iso, fallback, arg = task
    fp, _ = _isomer_arrays(path)
    hit = np.flatnonzero(iso >= 0)
    idx, lengths = unpack_morgan(fp[iso[hit]])
    parts = [(hit, {"idx": idx}, np.cumsum(lengths) - lengths, lengths)]
    missing = np.flatnonzero(iso < 0)
    if len(missing):
        values, lengths = fallback(arg)
        lengths = lengths["off"]
        parts.append((missing, values, np.cumsum(lengths) - lengths, lengths))
    return restore_order(parts, len(iso), ("idx",))


def _compact_morgan_chunk(task):
    path, sha, size, rows, fallback, smiles = task
    from casmi.generate.morgan_rows import open_bound

    store = open_bound(path, sha, size)
    if store is not None:
        n = np.count_nonzero(rows >= 0)
        try:
            idx, lengths = store.bits(rows[:n])
        except (OSError, IndexError, ValueError):
            return fallback(smiles)
        if n == len(smiles):
            return {"idx": idx}, {"off": lengths}
        values, other = fallback(smiles[n:])
        return {"idx": np.concatenate((idx, values["idx"]))}, {"off": np.concatenate((lengths, other["off"]))}
    return fallback(smiles)


def plan_morgan(cache, smiles: list[str], chunk: int, workers: int, root: Path):
    """Append SMILES and its task plan. Compact hits are read in database order, before uncatalogued drawings.

    Only a complete exact-database catalogue can bind the original order of the compact store by its exact
    SMILES index. In its absence use the existing local isomer store or the ordinary runtime path.
    """
    from casmi.generate.morgan_rows import STORE, open_bound

    digest = os.environ[PIN]
    manifest, index, arrays, _ = open_catalogue(root, digest)
    size, sha = manifest["rows"], manifest["catalogue_sha256"]
    complete = manifest.get("first_group", 0) == 0 and size == manifest.get("catalogue_rows")
    compact = open_bound(STORE, sha, size) if complete else None
    path = isomer_store(manifest) if compact is None else None
    if compact is None and path is None:
        return smiles, cache.plan(smiles, chunk, workers)
    db_rows = np.full(len(smiles), -1, np.int64)
    for start in range(0, len(smiles), cache.LOOKUP_CHUNK):
        pos, records = index.lookup(arrays, smiles[start:start + cache.LOOKUP_CHUNK])
        if ((records < 0) | (records >= size)).any():
            return smiles, cache.plan(smiles, chunk, workers)
        db_rows[start + pos] = records
    if compact is not None:
        print(f"Morgan cache: {np.count_nonzero(db_rows >= 0)}/{len(smiles)} new drawings from the compact store",
              flush=True)
        order = np.argsort(np.where(db_rows >= 0, db_rows, size), kind="stable")
        ordered = [smiles[i] for i in order]
        db_rows = db_rows[order]
        tasks = [(STORE, sha, size, db_rows[start:start + chunk], cache.compute_chunk, ordered[start:start + chunk])
                 for start in range(0, len(ordered), chunk)]
        return ordered, (_compact_morgan_chunk, tasks)

    _, db_to_row = _isomer_arrays(path)
    hits = np.flatnonzero(db_rows >= 0)
    order = hits[np.argsort(db_rows[hits])]
    iso = np.full(len(smiles), -1, np.int64)
    iso[order] = db_to_row[db_rows[order]]
    tasks = []
    for start in range(0, len(smiles), chunk):
        part = iso[start:start + chunk]
        tasks.append((path, part, cache.compute_chunk, [smiles[start + j] for j in np.flatnonzero(part < 0)]))
    return smiles, (_morgan_chunk, tasks)


def in_spans(rows: np.ndarray, spans: np.ndarray) -> np.ndarray:
    """Whether each of `rows` lies in one of `spans`, sorted disjoint [start, stop) intervals."""
    at = np.searchsorted(spans[:, 0], rows, side="right") - 1
    return (at >= 0) & (rows < spans[np.maximum(at, 0), 1])


def _pread(fd: int, buffer: memoryview, offset: int) -> None:
    done = 0
    while done < len(buffer):
        got = os.preadv(fd, [buffer[done:]], offset + done)
        if got == 0:
            raise EOFError(f"inverse catalogue mirror: short read at {offset + done}")
        done += got


def coalesced(ranges: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """`ranges` (byte [start, stop) intervals) in offset order, with any two at most `gap` bytes apart (or
    overlapping) read as one."""
    out: list[list[int]] = []
    for start, stop in sorted(r for r in ranges if r[1] > r[0]):
        if out and start - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], stop)
        else:
            out.append([start, stop])
    return [(a, b) for a, b in out]


def _copy_ranges(
    source: Path,
    destination: Path,
    ranges: list[tuple[int, int]],
    request: int,
    gap: int,
    *,
    source_root: Path | None = None,
    destination_root: Path | None = None,
) -> int:
    """Copies byte ranges of `source` into a file of its size at `destination` (the rest left a hole), on one
    sequential reader thread in offset order (`coalesced` by `gap`, in reads of at most `request` bytes) overlapped
    with a local writer thread via a 2-slot buffer pool; returns the bytes copied. With no ranges `source` is not opened."""
    source = Path(source)
    destination = Path(destination)
    _assert_confined_path(
        source,
        allow_root=source_root if source_root is not None else source.parent,
        context="_copy_ranges:source",
    )
    _assert_confined_path(
        destination,
        allow_root=destination_root if destination_root is not None else destination.parent,
        context="_copy_ranges:destination",
    )
    size = source.stat().st_size
    reads = coalesced(ranges, gap)
    dst = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    src = os.open(source, os.O_RDONLY) if reads else -1
    try:
        os.ftruncate(dst, size)
        if not reads:
            return 0
        buf_size = min(request, size) or 1
        # Small single-piece copies stay synchronous without thread overhead.
        total_span = sum(stop - start for start, stop in reads)
        if total_span <= buf_size:
            buffer = memoryview(bytearray(buf_size))
            copied = 0
            for start, stop in reads:
                for a in range(start, stop, request):
                    piece = buffer[: min(stop, a + request) - a]
                    _pread(src, piece, a)
                    os.pwrite(dst, piece, a)
                    copied += len(piece)
            return copied

        # Strictly ONE sequential reader thread on `src` (preserves gcsfuse single-stream invariant)
        # overlapped with local `os.pwrite` on the caller thread using a 2-slot preallocated buffer pool.
        free_bufs: queue.Queue[bytearray] = queue.Queue(maxsize=2)
        filled: queue.Queue[tuple[int, bytearray, int] | None] = queue.Queue(maxsize=3)
        for _ in range(2):
            free_bufs.put(bytearray(buf_size))
        abort = threading.Event()
        err: list[BaseException] = []

        def _reader() -> None:
            try:
                for start, stop in reads:
                    for a in range(start, stop, request):
                        if abort.is_set():
                            return
                        n = min(stop, a + request) - a
                        buf = free_bufs.get()
                        if abort.is_set():
                            return
                        _pread(src, memoryview(buf)[:n], a)
                        filled.put((a, buf, n))
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)
            finally:
                while True:
                    try:
                        filled.put(None, timeout=0.5)
                        break
                    except queue.Full:
                        if abort.is_set():
                            with contextlib.suppress(queue.Empty):
                                filled.get_nowait()
                            continue

        t = threading.Thread(target=_reader, name="mirror-reader", daemon=True)
        t.start()
        copied = 0
        try:
            while True:
                item = filled.get()
                if item is None:
                    break
                a, buf, n = item
                os.pwrite(dst, memoryview(buf)[:n], a)
                copied += n
                free_bufs.put(buf)
        except BaseException:
            abort.set()
            with contextlib.suppress(queue.Full):
                free_bufs.put_nowait(bytearray(1))
            while True:
                try:
                    filled.get_nowait()
                except queue.Empty:
                    break
            raise
        finally:
            t.join()
        if err:
            raise err[0]
        return copied
    finally:
        if src >= 0:
            os.close(src)
        os.close(dst)


def mirror(source: Path, destination: Path, digest: str, spans: np.ndarray, request: int = MIRROR_REQUEST,
           gap: int = MIRROR_GAP) -> dict:
    """A local copy at `destination` of the catalogue at `source` (a Kaggle mount) holding only the records of
    catalogue rows `spans` (sorted disjoint [start, stop) intervals; the catalogue is in database row order, so a
    query's mass window is one), read on one thread in offset order, in large requests (`_copy_ranges`): the mount
    serves one read at a time and reads scattered pages at a small fraction of its sequential rate. Offsets, keys and
    the manifest are copied whole, payloads as files of their full size with holes outside the spans (and the gaps
    read through), which `plan` never reads (`SPANS`: a hit outside is a miss). A shard no span reaches is read not
    at all, its files all holes: `plan` turns its rows to misses, so `_catalogue_chunk` never opens its columns.
    Built beside `destination` and renamed into place, so a partial mirror is never opened. Returns tallies."""
    source = Path(source)
    destination = Path(destination)
    _assert_confined_path(source, allow_root=source, context="mirror:source")
    _assert_confined_path(destination, allow_root=destination.parent, context="mirror:destination")
    manifest, _, _, ends = open_catalogue(source, digest)
    spans = np.asarray(spans, np.int64).reshape(-1, 2)
    if len(spans) and ((spans[:, 1] <= spans[:, 0]).any() or (spans[1:, 0] < spans[:-1, 1]).any()
                       or spans[0, 0] < 0 or spans[-1, 1] > ends[-1]):
        raise ValueError("mirror spans must be sorted, disjoint, non-empty catalogue row intervals")
    payload = payload_roots(source, manifest["shards"])
    partial = destination.with_name(destination.name + ".partial")
    _assert_confined_path(partial, allow_root=destination.parent, context="mirror:partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    copied = whole = 0
    shard_of = {s["path"]: i for i, s in enumerate(manifest["shards"])}
    starts = np.concatenate([[0], ends[:-1]])
    reached = np.zeros(len(ends), bool)  # shards holding a row of some span
    for a, b in spans:
        reached[np.searchsorted(ends, a, side="right"):np.searchsorted(ends, b - 1, side="right") + 1] = True
    try:
        # Offsets first: a payload's spans are read off the local copy of its offsets.
        for name in sorted(manifest["files"], key=lambda n: not n.endswith("_off.npy")):
            path = Path(name)
            src, dst = payload[path.parts[0]] / path, partial / path
            _assert_confined_path(src, allow_root=source, context=f"mirror:src:{name}")
            _assert_confined_path(dst, allow_root=partial, context=f"mirror:dst:{name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            size = src.stat().st_size
            shard = shard_of.get(path.parts[0])
            if shard is not None and not reached[shard]:
                ranges = []  # a shard no span reaches: a hole of its size, never opened by `plan`
            elif shard is None or path.name.endswith("_off.npy") or not path.name.endswith(".npy"):
                ranges = [(0, size)]  # keys, offsets, receipts: whole
                whole += size
            else:
                base = int(starts[shard])
                rows = manifest["shards"][shard]["rows"]
                off_p = partial / path.parts[0] / f"{path.name.split('_')[0]}_off.npy"
                _assert_confined_path(off_p, allow_root=partial, context=f"mirror:off:{name}")
                off = np.load(off_p, mmap_mode="r")
                item = np.load(src, mmap_mode="r")
                lo = np.clip(spans[:, 0] - base, 0, rows)
                hi = np.clip(spans[:, 1] - base, 0, rows)
                keep = hi > lo
                ranges = [(item.offset + int(off[a]) * item.itemsize, item.offset + int(off[b]) * item.itemsize)
                          for a, b in zip(lo[keep], hi[keep], strict=True) if off[b] > off[a]]
                ranges.insert(0, (0, item.offset))  # the .npy header
            copied += _copy_ranges(src, dst, ranges, request, gap, source_root=source, destination_root=partial)
        manifest_src = source / MANIFEST
        manifest_dst = partial / MANIFEST
        _assert_confined_path(manifest_src, allow_root=source, context="mirror:manifest_src")
        _assert_confined_path(manifest_dst, allow_root=partial, context="mirror:manifest_dst")
        shutil.copyfile(manifest_src, manifest_dst)
        np.save(partial / SPANS, spans)
        shutil.rmtree(destination, ignore_errors=True)
        partial.rename(destination)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return {"bytes": copied, "whole_bytes": whole, "spans": len(spans), "rows": int((spans[:, 1] - spans[:, 0]).sum())}
