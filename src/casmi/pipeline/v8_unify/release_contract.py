"""Shared pure-stdlib v14 release contract validators (build, commit-stub preflight, and rerun entry).

Zero third-party dependencies so Kaggle launchers can load this module BEFORE `install_runtime()`
as well as from `build_kaggle_release.py`, `formula_recall.py`, `run_v8_stage.py`, and
`serve_v8_on_v7fix.py`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

FORMULA_INDEX_FILE_PAIRS: tuple[tuple[str, str], ...] = (
    ("group_mass.npy", "group_formula.npy"),
    ("f_mass.npy", "f_formula.npy"),
)
FORMULA_INDEX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "group_mass.npy",
        "group_formula.npy",
        "f_mass.npy",
        "f_formula.npy",
        "meta.json",
    }
)

# Exact source-tree staging allowlist for `src/casmi/`
SOURCE_TREE_ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".py", ".pyi"})
SOURCE_TREE_ALLOWED_FILENAMES: frozenset[str] = frozenset({"py.typed"})

# Exact runtime files read by `ModularNPIndex.load_default(..., include_hydro_parts=False, v4_clean=True)`
# from `--data-root` (`load_v4_embargo_keys`). Nothing outside this allowlist is ever staged or read.
DATA_ROOT_REQUIRED_RELPATHS: tuple[str, ...] = (
    "tmp/writer_analog_20261124/analog_store_v4_clean/forbidden_keys.npy",
    "tmp/writer_analog_20261124/wpack2_p128_guarded/molecules.parquet",
    "tmp/omni_np_v4_20261125/corpus/blocked-keys.parquet",
    "splits/queries.parquet",
    "tmp/c3_writer_next_20261129/phase1_v2/z_np_meta.parquet",
)
DATA_ROOT_OPTIONAL_RELPATHS: tuple[str, ...] = (
    "splits/panel_policy_fresh.parquet",
    "bench/series-guard/wfsr-tuebingen-v2/held-keys.parquet",
    "tmp/c3_writer_next_20261129/phase1_v2/np500_meta.parquet",
    "tmp/verifier_20261122/np500/queries.parquet",
)
DATA_ROOT_ALLOWLIST: frozenset[str] = frozenset(
    (*DATA_ROOT_REQUIRED_RELPATHS, *DATA_ROOT_OPTIONAL_RELPATHS)
)

# Exact runtime files loaded by `casmi.spectra.SpectrumStore.__init__` (matching `casmi.data.library.STORE_FILES`)
SPECTRUM_STORE_REQUIRED_FILES: tuple[str, ...] = (
    "mz.npy",
    "intensity.npy",
    "peak_off.npy",
    "ce.npy",
    "meta.parquet",
    "adducts.txt",
)
SPECTRUM_STORE_META_REQUIRED_COLUMNS: tuple[str, ...] = (
    "mol_id",
    "precursor_mz",
    "adduct_id",
    "lib_id",
    "domain_id",
    "high_res",
    "n_peaks",
    "mode",
    "adduct",
)
C1_CORPUS_REQUIRED_RELPATHS: tuple[str, ...] = (
    "structures.parquet",
    *(f"spectra_store/{fn}" for fn in SPECTRUM_STORE_REQUIRED_FILES),
)
C1_CORPUS_ALLOWLIST: frozenset[str] = frozenset(C1_CORPUS_REQUIRED_RELPATHS)

# Authoritative on-disk SHA-256 digests & byte sizes of `data/library_open_v2/`
# (`structures.parquet` + all 6 files in `spectra_store/`).
LIBRARY_OPEN_V2_STRUCTURES_SHA256 = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"
LIBRARY_OPEN_V2_SPECTRA_META_SHA256 = "8bec3d6eac5f5ec668704ca444650f800c0a04df7717e2a5ca5cbd04e887e8cd"
LIBRARY_OPEN_V2_SPECTRA_STORE_SHA256: dict[str, str] = {
    "adducts.txt": "154a3879e57401fd0c7229edbfcfa232cbde5903c299003a767072d74b0eadb6",
    "ce.npy": "fbbcc183156de9f03ef7c6b202fc84006d0870fdd83fc302295f72a44c39dc9c",
    "intensity.npy": "d260f8886d7f9838af565334f9009cb5ef3b927308133f436fd6043af581863c",
    "meta.parquet": LIBRARY_OPEN_V2_SPECTRA_META_SHA256,
    "mz.npy": "289bc5c26ec12472099fe3d63c8ab16aa5264eacda83849509705181011da9ee",
    "peak_off.npy": "eacda6520db334559b8abb94f54619ef511baa994e1fefdfaa31c2f741324073",
}
LIBRARY_OPEN_V2_SPECTRA_STORE_BYTES: dict[str, int] = {
    "adducts.txt": 206,
    "ce.npy": 61_913_240,
    "intensity.npy": 1_177_850_448,
    "meta.parquet": 21_885_447,
    "mz.npy": 2_355_700_768,
    "peak_off.npy": 20_637_840,
}
C1_PINNED_CORPUS_STRUCTURES_SHA256_BY_NAME: dict[str, str] = {
    "library_open_v2": LIBRARY_OPEN_V2_STRUCTURES_SHA256,
}
C1_PINNED_CORPUS_SPECTRA_META_SHA256_BY_NAME: dict[str, str] = {
    "library_open_v2": LIBRARY_OPEN_V2_SPECTRA_META_SHA256,
}
C1_PINNED_CORPUS_SPECTRA_STORE_SHA256_BY_NAME: dict[str, dict[str, str]] = {
    "library_open_v2": LIBRARY_OPEN_V2_SPECTRA_STORE_SHA256,
}
C1_PINNED_CORPUS_SPECTRA_STORE_BYTES_BY_NAME: dict[str, dict[str, int]] = {
    "library_open_v2": LIBRARY_OPEN_V2_SPECTRA_STORE_BYTES,
}
# Large binary peak arrays eligible for manifest-backed verification ONLY during commit-stub preflight
# (`verify_payload_hashes=False` AND file size > 100 MiB) so slow Kaggle gcsfuse stays well under 60s.
SPECTRUM_STORE_LARGE_PAYLOAD_FILES: frozenset[str] = frozenset({"mz.npy", "intensity.npy"})
SPECTRUM_STORE_STUB_HASH_THRESHOLD_BYTES: int = 100 * 1024 * 1024

# Exact runtime inference files loaded by `casmi.writer.specgen_v4.SpecEmbedDonorStore.__init__` / `.donor_keys`
SPECGEN_DONOR_STORE_REQUIRED_FILES: tuple[str, ...] = (
    "meta.json",
    "adduct_carrier.npy",
    "donor_cc_mz.npy",
    "donor_cc_off.npy",
    "donor_cc_w.npy",
    "donor_emb.npy",
    "donor_formula.npy",
    "donor_keys.parquet",
    "donor_len.npy",
    "donor_mass.npy",
    "donor_tok.npy",
    "donor_tok_off.npy",
)
SPECGEN_DONOR_STORE_ALLOWLIST: frozenset[str] = frozenset(SPECGEN_DONOR_STORE_REQUIRED_FILES)

# Exact runtime files loaded by `casmi.generate.donor_retriever.DonorEmbeddingBank.load`
MODULAR_NP_BANK_REQUIRED_FILES: tuple[str, ...] = (
    "keys.npy",
    "masses.npy",
    "embeddings_fp16.npy",
)
MODULAR_NP_BANK_OPTIONAL_FILES: tuple[str, ...] = (
    "role_masks.npy",
    "meta.json",
)
MODULAR_NP_BANK_ALLOWLIST: frozenset[str] = frozenset(
    (*MODULAR_NP_BANK_REQUIRED_FILES, *MODULAR_NP_BANK_OPTIONAL_FILES)
)

# Exact runtime files loaded by `casmi.specworld.gc_serve` for SpecEmbed-v3 & DistillStore donor caches
SPECEMBED_V3_CACHE_REQUIRED_FILES: tuple[str, ...] = (
    "meta.json",
    "keys.parquet",
    "embeddings.npy",
)
SPECEMBED_V3_CACHE_ALLOWLIST: frozenset[str] = frozenset(SPECEMBED_V3_CACHE_REQUIRED_FILES)

DISTILL_SE3_CACHE_REQUIRED_FILES: tuple[str, ...] = (
    "meta.json",
    "polarity_manifest.json",
    "keys.parquet",
    "embeddings.npy",
    "embeddings_pos.npy",
    "embeddings_neg.npy",
)
DISTILL_SE3_CACHE_ALLOWLIST: frozenset[str] = frozenset(DISTILL_SE3_CACHE_REQUIRED_FILES)


def is_hex64(value: object) -> bool:
    """Return True iff `value` is a 64-character lowercase/uppercase hex SHA-256 string."""
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def _check_forbidden_path_parts(path: Path, *, context: str, label: str) -> None:
    """Reject any path touching sealed H2 (`h2_frozen*`, `splits/h2*`), `nist*`, or `pc_sids`/`pcsid`."""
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


def assert_safe_staging_path(
    path: Path,
    *,
    allow_root: Path | None = None,
    allowlist: frozenset[str] | set[str] | None = None,
    context: str = "staging",
) -> Path:
    """Fail-closed path & symlink guard enforced BEFORE opening, reading, or copying any file.

    Checks:
      1. Logical `path`, raw symlink target (if `path` or any intermediate component under `allow_root`
         is a symlink), and fully resolved target must NEVER address `h2_frozen*`, `splits/h2*`,
         `nist*`, or `pc_sids`/`pcsid`.
      2. When `allow_root` is provided, resolved target must stay inside `allow_root.resolve()`.
      3. When `allowlist` is provided, BOTH the logical relative path AND the resolved relative
         path under `allow_root` must appear in `allowlist`.
    """
    raw_p = Path(path)
    _check_forbidden_path_parts(raw_p, context=context, label="logical")

    if raw_p.is_symlink():
        raw_link = Path(os.readlink(raw_p))
        _check_forbidden_path_parts(raw_link, context=context, label="symlink-target")

    if allow_root is not None:
        root_p = Path(allow_root)
        _check_forbidden_path_parts(root_p, context=context, label="allow-root")
        try:
            rel_parts = raw_p.relative_to(root_p).parts
        except ValueError:
            rel_parts = ()
        cur = root_p
        for seg in rel_parts:
            cur = cur / seg
            if cur.is_symlink():
                _check_forbidden_path_parts(Path(os.readlink(cur)), context=context, label="symlink-target")

    resolved = raw_p.resolve(strict=False)
    _check_forbidden_path_parts(resolved, context=context, label="resolved")

    if allow_root is not None:
        root_p = Path(allow_root)
        root_res = root_p.resolve(strict=False)
        _check_forbidden_path_parts(root_res, context=context, label="allow-root-resolved")
        if not resolved.is_relative_to(root_res):
            raise ValueError(
                f"{context}: resolved path escapes allowed root {root_res}: {raw_p} -> {resolved}"
            )
        if allowlist is not None:
            try:
                logical_rel = raw_p.relative_to(root_p).as_posix()
            except ValueError:
                try:
                    logical_rel = raw_p.relative_to(root_res).as_posix()
                except ValueError as exc:
                    raise ValueError(
                        f"{context}: logical path escapes allowlist root {root_p}: {raw_p}"
                    ) from exc
            resolved_rel = resolved.relative_to(root_res).as_posix()
            if logical_rel not in allowlist:
                raise ValueError(
                    f"{context}: logical path {logical_rel!r} is outside explicit runtime allowlist"
                )
            if resolved_rel not in allowlist:
                raise ValueError(
                    f"{context}: resolved symlink target {resolved_rel!r} escapes explicit runtime allowlist"
                )
    elif allowlist is not None:
        raise ValueError(f"{context}: allowlist check requires allow_root")

    return resolved


def assert_confined_release_relpath(
    release_root: Path,
    relpath: object,
    *,
    manifest_files: Mapping[str, object] | set[str] | frozenset[str] | None = None,
    is_dir: bool | None = False,
    context: str = "release_path",
) -> Path:
    """Validate a header-derived relative path against `release_root` confinement AND release manifest BEFORE opening.

    Rejects non-strings, empty paths, NUL bytes, absolute paths, `..` traversal, symlinks escaping
    `release_root`, forbidden paths (`h2_frozen*`, `splits/h2*`, `nist*`, `pc_sids`/`pcsid`), and
    paths absent from `manifest_files` (when supplied).
    """
    if not isinstance(relpath, str) or not relpath.strip():
        raise ValueError(f"{context}: invalid empty or non-string release relative path {relpath!r}")
    if "\x00" in relpath:
        raise ValueError(f"{context}: release relative path contains NUL byte: {relpath!r}")
    raw_rel = relpath.strip()
    rel_p = Path(raw_rel)
    if rel_p.is_absolute() or raw_rel.startswith(("/", "\\")) or ".." in rel_p.parts:
        raise ValueError(
            f"{context}: unsafe release relative path escapes release root {release_root}: {relpath!r}"
        )
    rel_norm = rel_p.as_posix().rstrip("/")
    if not rel_norm or rel_norm in {".", ".."} or rel_norm.startswith("/"):
        raise ValueError(f"{context}: invalid normalized release relative path: {relpath!r}")

    root_p = Path(release_root)
    target = root_p / rel_norm
    resolved = assert_safe_staging_path(target, allow_root=root_p, context=context)

    if manifest_files is not None:
        root_res = root_p.resolve(strict=False)
        resolved_rel = resolved.relative_to(root_res).as_posix().rstrip("/")
        manifest_keys = set(manifest_files.keys()) if isinstance(manifest_files, Mapping) else set(manifest_files)
        if is_dir is True:
            log_ok = any(k.startswith(f"{rel_norm}/") for k in manifest_keys)
            res_ok = any(k.startswith(f"{resolved_rel}/") for k in manifest_keys)
        elif is_dir is False:
            log_ok = rel_norm in manifest_keys
            res_ok = resolved_rel in manifest_keys
        else:
            log_ok = rel_norm in manifest_keys or any(k.startswith(f"{rel_norm}/") for k in manifest_keys)
            res_ok = resolved_rel in manifest_keys or any(k.startswith(f"{resolved_rel}/") for k in manifest_keys)
        if not log_ok or not res_ok:
            raise ValueError(
                f"{context}: release path {rel_norm!r} (resolved={resolved_rel!r}) is not listed in casmi-release.json"
            )

    return target


_NPY_INT_STRUCT: dict[str, tuple[str, int]] = {
    "<i8": ("<q", 8),
    ">i8": (">q", 8),
    "|i8": ("=q", 8),
    "<u8": ("<Q", 8),
    ">u8": (">Q", 8),
    "<i4": ("<i", 4),
    ">i4": (">i", 4),
    "<u4": ("<I", 4),
    ">u4": (">I", 4),
}


def _npy_itemsize(descr: str) -> int | None:
    if len(descr) >= 3 and descr[0] in {"<", ">", "|", "="} and descr[1] in {"b", "i", "u", "f", "c"}:
        try:
            n = int(descr[2:])
            return n if n > 0 else None
        except ValueError:
            return None
    return None


def _read_npy_header(path: Path, *, context: str) -> tuple[tuple[int, ...], str, int]:
    """Pure-stdlib NumPy `.npy` header reader (zero numpy import, constant O(1) I/O)."""
    with path.open("rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{context}: {path.name} is not a valid NumPy .npy file (bad magic)")
        ver_raw = fh.read(2)
        if len(ver_raw) != 2:
            raise ValueError(f"{context}: truncated .npy version header in {path.name}")
        major, _minor = ver_raw[0], ver_raw[1]
        if major == 1:
            hdr_len_raw = fh.read(2)
            if len(hdr_len_raw) != 2:
                raise ValueError(f"{context}: truncated .npy v1 header length in {path.name}")
            (hdr_len,) = struct.unpack("<H", hdr_len_raw)
        elif major in (2, 3):
            hdr_len_raw = fh.read(4)
            if len(hdr_len_raw) != 4:
                raise ValueError(f"{context}: truncated .npy v{major} header length in {path.name}")
            (hdr_len,) = struct.unpack("<I", hdr_len_raw)
        else:
            raise ValueError(f"{context}: unsupported .npy version {major} in {path.name}")
        if hdr_len <= 0 or hdr_len > 1_048_576:
            raise ValueError(f"{context}: invalid .npy header length {hdr_len} in {path.name}")
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"{context}: truncated .npy header body in {path.name}")
        data_offset = fh.tell()
    try:
        hdr = ast.literal_eval(hdr_bytes.decode("latin1").strip())
    except Exception as exc:
        raise ValueError(f"{context}: corrupt .npy header dict in {path.name}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"{context}: invalid .npy header object in {path.name}")
    shape = hdr.get("shape")
    descr = hdr.get("descr")
    if (
        not isinstance(shape, tuple)
        or not all(isinstance(d, int) and d >= 0 for d in shape)
        or not isinstance(descr, str)
    ):
        raise ValueError(f"{context}: invalid .npy shape/descr in {path.name}: {hdr!r}")
    itemsize = _npy_itemsize(descr)
    if itemsize is not None:
        min_bytes = data_offset + itemsize * math.prod(shape)
        obs_bytes = path.stat().st_size
        if obs_bytes < min_bytes:
            raise ValueError(
                f"{context}: truncated .npy payload in {path.name} "
                f"(size={obs_bytes}B < expected {min_bytes}B for shape={shape}, descr={descr!r})"
            )
    return shape, descr, data_offset


def _read_npy_int_at(path: Path, descr: str, data_offset: int, index: int, *, context: str) -> int:
    spec = _NPY_INT_STRUCT.get(descr)
    if spec is None:
        raise ValueError(f"{context}: unsupported integer dtype {descr!r} in {path.name}")
    fmt, sz = spec
    with path.open("rb") as fh:
        fh.seek(data_offset + index * sz)
        raw = fh.read(sz)
    if len(raw) != sz:
        raise ValueError(f"{context}: truncated integer element {index} in {path.name}")
    return int(struct.unpack(fmt, raw)[0])


def _check_parquet_magic(path: Path, *, context: str) -> None:
    sz = path.stat().st_size
    if sz < 12:
        raise ValueError(f"{context}: {path.name} is too small ({sz}B) to be a valid Parquet file")
    with path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(sz - 4)
        tail = fh.read(4)
    if head != b"PAR1" or tail != b"PAR1":
        raise ValueError(f"{context}: {path.name} does not have valid PAR1 Parquet magic bytes")


def _validate_c1_parquet_alignment(
    structs_p: Path,
    meta_p: Path,
    *,
    expected_n_scans: int,
    context: str,
) -> None:
    """Verify non-empty `meta.parquet` + required SpectrumStore columns + `mol_id` alignment against `structures.parquet`.

    Uses `polars` or `pyarrow.parquet` lazily when available so `release_contract.py` keeps zero
    top-level third-party imports for pre-install Kaggle startup.
    """
    try:
        import polars as pl
    except ImportError:
        pl = None

    if pl is not None:
        m_schema = pl.scan_parquet(meta_p).collect_schema().names()
        missing_m_cols = [c for c in SPECTRUM_STORE_META_REQUIRED_COLUMNS if c not in m_schema]
        if missing_m_cols:
            raise ValueError(
                f"{context}: C1 spectra_store/meta.parquet missing required columns {missing_m_cols} in {meta_p}"
            )
        s_schema = pl.scan_parquet(structs_p).collect_schema().names()
        if "mol_id" not in s_schema or ("key" not in s_schema and "metric_key" not in s_schema):
            raise ValueError(
                f"{context}: C1 structures.parquet missing required (mol_id, key/metric_key) columns in {structs_p}"
            )
        meta_mols = pl.read_parquet(meta_p, columns=["mol_id"])
        struct_mols = pl.read_parquet(structs_p, columns=["mol_id"])
        if meta_mols.height <= 0:
            raise ValueError(f"{context}: C1 spectra_store/meta.parquet is empty in {meta_p}")
        if meta_mols.height != expected_n_scans:
            raise ValueError(
                f"{context}: C1 spectra_store/meta.parquet row count ({meta_mols.height}) != "
                f"peak_off.npy scan count ({expected_n_scans}) in {meta_p}"
            )
        if struct_mols.height <= 0:
            raise ValueError(f"{context}: C1 structures.parquet is empty in {structs_p}")
        if meta_mols["mol_id"].null_count() > 0:
            raise ValueError(f"{context}: C1 spectra_store/meta.parquet contains null mol_id values in {meta_p}")
        unmatched = (
            meta_mols.select(pl.col("mol_id").cast(pl.Int64))
            .unique()
            .join(struct_mols.select(pl.col("mol_id").cast(pl.Int64)).unique(), on="mol_id", how="anti")
        )
        if unmatched.height > 0:
            sample_bad = unmatched["mol_id"].head(5).to_list()
            raise ValueError(
                f"{context}: C1 spectra_store/meta.parquet has {unmatched.height} mol_id(s) absent from "
                f"structures.parquet (sample={sample_bad})"
            )
        return

    try:
        import pyarrow.parquet as pq
    except ImportError:
        return

    m_pf = pq.ParquetFile(meta_p)
    m_cols = set(m_pf.schema_arrow.names)
    missing_m_cols = [c for c in SPECTRUM_STORE_META_REQUIRED_COLUMNS if c not in m_cols]
    if missing_m_cols:
        raise ValueError(
            f"{context}: C1 spectra_store/meta.parquet missing required columns {missing_m_cols} in {meta_p}"
        )
    s_pf = pq.ParquetFile(structs_p)
    s_cols = set(s_pf.schema_arrow.names)
    if "mol_id" not in s_cols or ("key" not in s_cols and "metric_key" not in s_cols):
        raise ValueError(
            f"{context}: C1 structures.parquet missing required (mol_id, key/metric_key) columns in {structs_p}"
        )
    m_ids_raw = pq.read_table(meta_p, columns=["mol_id"]).column("mol_id").to_pylist()
    s_ids_raw = pq.read_table(structs_p, columns=["mol_id"]).column("mol_id").to_pylist()
    if len(m_ids_raw) <= 0:
        raise ValueError(f"{context}: C1 spectra_store/meta.parquet is empty in {meta_p}")
    if len(m_ids_raw) != expected_n_scans:
        raise ValueError(
            f"{context}: C1 spectra_store/meta.parquet row count ({len(m_ids_raw)}) != "
            f"peak_off.npy scan count ({expected_n_scans}) in {meta_p}"
        )
    if len(s_ids_raw) <= 0:
        raise ValueError(f"{context}: C1 structures.parquet is empty in {structs_p}")
    if any(x is None for x in m_ids_raw):
        raise ValueError(f"{context}: C1 spectra_store/meta.parquet contains null mol_id values in {meta_p}")
    s_set = {int(x) for x in s_ids_raw if x is not None}
    bad_ids = sorted({int(x) for x in m_ids_raw} - s_set)
    if bad_ids:
        raise ValueError(
            f"{context}: C1 spectra_store/meta.parquet has {len(bad_ids)} mol_id(s) absent from "
            f"structures.parquet (sample={bad_ids[:5]})"
        )


def parse_exclude_keys_global_file(path: str | Path, *, context: str = "exclude_keys_global") -> list[str]:
    """Parse global donor exclusion keys from a JSON list/dict or newline-delimited text file into sorted 14-char keys."""
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_file():
        raise FileNotFoundError(f"{context}: missing global exclude keys file: {p}")
    txt = p.read_text(encoding="utf-8").strip()
    if not txt:
        if p.suffix.lower() == ".json":
            raise ValueError(f"{context}: empty JSON file {p}")
        return []
    if p.suffix.lower() == ".json":
        raw = json.loads(txt)
        items = raw.get("keys") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise ValueError(f"{context}: expected JSON list (or dict with list 'keys') in {p}")
        out: set[str] = set()
        for item in items:
            if not isinstance(item, str):
                raise ValueError(f"{context}: expected string exclusion key in {p}, got {type(item).__name__}")
            s = item.strip()[:14]
            if s:
                out.add(s)
        return sorted(out)
    return sorted(
        {line.strip()[:14] for line in txt.splitlines() if line.strip() and not line.strip().startswith("#")}
    )


def parse_per_qid_exclude_keys_file(path: str | Path, *, context: str = "per_qid_exclude_keys") -> dict[str, list[str]]:
    """Parse per-query donor exclusion JSON `{qid -> key | [keys]}` into canonical sorted `{str(int(qid)): [keys]}`.

    Fails closed on duplicate raw JSON keys AND duplicate normalized integer qids (e.g. `"1"` vs `"01"`).
    """
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_file():
        raise FileNotFoundError(f"{context}: missing per-qid exclude keys file: {p}")

    def _reject_dup_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        obj: dict[str, object] = {}
        for k, val in pairs:
            if k in obj:
                raise ValueError(f"{context}: duplicate JSON key {k!r} in {p}")
            obj[k] = val
        return obj

    raw = json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=_reject_dup_keys)
    if not isinstance(raw, dict):
        raise ValueError(f"{context}: expected JSON object mapping qid -> keys in {p}")
    out: dict[str, list[str]] = {}
    seen_qids: dict[int, str] = {}
    for q_k, v in raw.items():
        try:
            qi = int(q_k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context}: invalid non-integer qid key {q_k!r} in {p}") from exc
        if qi in seen_qids:
            raise ValueError(
                f"{context}: duplicate normalized qid {qi} from colliding keys {seen_qids[qi]!r} and {q_k!r} in {p}"
            )
        seen_qids[qi] = str(q_k)
        if isinstance(v, str):
            ks = sorted({v.strip()[:14]} if v.strip() else set())
        elif isinstance(v, list):
            s_ks: set[str] = set()
            for item in v:
                if not isinstance(item, str):
                    raise ValueError(
                        f"{context}: expected string exclusion key for qid={qi} in {p}, got {type(item).__name__}"
                    )
                s = item.strip()[:14]
                if s:
                    s_ks.add(s)
            ks = sorted(s_ks)
        else:
            raise ValueError(
                f"{context}: expected string or list of keys for qid={qi} in {p}, got {type(v).__name__}"
            )
        if ks:
            out[str(qi)] = ks
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def validate_staged_exclude_keys_json(
    path: str | Path,
    *,
    kind: str,
    context: str = "exclude_keys",
) -> object:
    """Strictly validate a staged `.json` embargo file parses as clean JSON matching the expected schema."""
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_file():
        raise FileNotFoundError(f"{context}: missing staged exclude keys JSON file: {p}")
    if p.suffix.lower() != ".json":
        raise ValueError(f"{context}: staged embargo file must have .json suffix, got {p.name!r}")
    if kind == "global":
        return parse_exclude_keys_global_file(p, context=context)
    if kind == "per_qid":
        return parse_per_qid_exclude_keys_file(p, context=context)
    raise ValueError(f"{context}: unknown exclude keys kind {kind!r}")


def validate_formula_index_dir(path: str | Path, *, context: str = "formula_index") -> tuple[str, str]:
    """Verify `path` is a directory containing at least one complete supported FormulaHead index pair.

    Matches `casmi.v8_unify.formula_recall.load_formula_index`:
      - `package-v7/formula/index`: `("group_mass.npy", "group_formula.npy")`
      - `WriterPack` `FormulaIndex`: `("f_mass.npy", "f_formula.npy")`
    """
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: formula index directory does not exist: {p}")
    for mass_name, form_name in FORMULA_INDEX_FILE_PAIRS:
        mass_p = p / mass_name
        form_p = p / form_name
        if mass_p.is_symlink() or mass_p.exists():
            assert_safe_staging_path(mass_p, allow_root=p, context=f"{context}:{mass_name}")
        if form_p.is_symlink() or form_p.exists():
            assert_safe_staging_path(form_p, allow_root=p, context=f"{context}:{form_name}")
        if (
            mass_p.is_file()
            and form_p.is_file()
            and mass_p.stat().st_size > 0
            and form_p.stat().st_size > 0
        ):
            return mass_name, form_name
    pairs_desc = " or ".join(f"{a}/{b}" for a, b in FORMULA_INDEX_FILE_PAIRS)
    raise FileNotFoundError(
        f"{context}: Formula index not found in {p} (expected non-empty {pairs_desc})"
    )


def validate_specgen_donor_store_dir(
    path: str | Path,
    *,
    context: str = "specgen_donor_store",
) -> None:
    """Verify `path` contains every exact runtime file loaded by `SpecEmbedDonorStore.__init__` / `.donor_keys`."""
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: SpecGen donor store directory does not exist: {p}")
    missing: list[str] = []
    for fname in SPECGEN_DONOR_STORE_REQUIRED_FILES:
        fp = p / fname
        if fp.is_symlink() or fp.exists():
            assert_safe_staging_path(fp, allow_root=p, context=f"{context}:{fname}")
        if not fp.is_file() or fp.stat().st_size <= 0:
            missing.append(fname)
    if missing:
        raise FileNotFoundError(
            f"{context}: SpecGen donor store {p} missing required runtime file(s): {missing}"
        )
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"{context}: SpecGen donor store meta.json must be a JSON object in {p}")
    missing_meta = [k for k in ("d_emb", "n_donors", "k_retrieve") if k not in meta]
    if missing_meta:
        raise ValueError(
            f"{context}: SpecGen donor store meta.json missing required key(s) {missing_meta} in {p}"
        )


def validate_modular_np_bank_dir(
    path: str | Path,
    *,
    context: str = "modular_np_bank",
) -> None:
    """Verify `path` contains every exact runtime file loaded by `DonorEmbeddingBank.load`."""
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: Modular NP donor bank directory does not exist: {p}")
    missing: list[str] = []
    for fname in MODULAR_NP_BANK_REQUIRED_FILES:
        fp = p / fname
        if fp.is_symlink() or fp.exists():
            assert_safe_staging_path(fp, allow_root=p, context=f"{context}:{fname}")
        if not fp.is_file() or fp.stat().st_size <= 0:
            missing.append(fname)
    if missing:
        raise FileNotFoundError(
            f"{context}: Modular NP donor bank {p} missing required runtime file(s): {missing}"
        )


def _sha256_file_hex(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@dataclass(frozen=True)
class V14BundleIdentity:
    """Typed verified identity & policy flags for a `v14-specworld-clean-issuer` release bundle."""

    bundle_version: str
    bundle_sha256: str | None
    displacement_enabled: bool
    c1_enabled: bool
    c1_gate_exact_eligible: bool
    c1_pinned_corpus: str | None
    c1_pinned_corpus_structures_sha256: str | None
    pass2_enabled: bool
    c1_pinned_corpus_spectra_meta_sha256: str | None = None
    c1_pinned_corpus_spectra_store_sha256: dict[str, str] | None = None


def resolve_pinned_c1_corpus_name(
    bundle_raw: Mapping[str, object] | None,
    *,
    c1_gate_exact_eligible: bool = False,
) -> str | None:
    """Return the pinned C1 corpus identifier (e.g. `'library_open_v2'`) when C1 gating requires one."""
    disp_obj = (bundle_raw or {}).get("displacement_policy")
    disp = disp_obj if isinstance(disp_obj, Mapping) else {}
    explicit = disp.get("c1_pinned_corpus")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    policy_gated = bool(
        disp.get("enabled", False)
        and disp.get("c1_enabled", False)
        and disp.get("c1_gate_exact_eligible", False)
    )
    if c1_gate_exact_eligible or policy_gated:
        return "library_open_v2"
    return None


def resolve_pinned_c1_corpus_structures_sha256(
    bundle_raw: Mapping[str, object] | None,
    *,
    c1_gate_exact_eligible: bool = False,
    pinned_corpus_name: str | None = None,
    context: str = "c1_corpus",
) -> str | None:
    """Resolve and validate the mandatory `structures.parquet` SHA-256 content pin for a pinned C1 corpus.

    For canonical `'library_open_v2'`, ALWAYS enforces `LIBRARY_OPEN_V2_STRUCTURES_SHA256` (rejecting
    any bundle that attempts to substitute a different digest under `'library_open_v2'`).
    For any other explicit `c1_pinned_corpus`, requires an explicit valid 64-hex
    `c1_pinned_corpus_structures_sha256` in `displacement_policy`.
    """
    eff_name = (
        pinned_corpus_name.strip()
        if isinstance(pinned_corpus_name, str) and pinned_corpus_name.strip()
        else resolve_pinned_c1_corpus_name(bundle_raw, c1_gate_exact_eligible=c1_gate_exact_eligible)
    )
    if eff_name is None:
        return None
    disp_obj = (bundle_raw or {}).get("displacement_policy")
    disp = disp_obj if isinstance(disp_obj, Mapping) else {}
    raw_sha = disp.get("c1_pinned_corpus_structures_sha256")
    canonical = C1_PINNED_CORPUS_STRUCTURES_SHA256_BY_NAME.get(eff_name)
    if raw_sha is not None and str(raw_sha).strip():
        norm_sha = str(raw_sha).strip().lower()
        if not is_hex64(norm_sha):
            raise ValueError(
                f"{context}: invalid c1_pinned_corpus_structures_sha256 {raw_sha!r} for pinned corpus {eff_name!r}"
            )
        if canonical is not None and norm_sha != canonical:
            raise ValueError(
                f"{context}: c1_pinned_corpus_structures_sha256={norm_sha[:12]} disagrees with canonical "
                f"{eff_name!r} digest {canonical[:12]}"
            )
        return norm_sha
    if canonical is not None:
        return canonical
    raise ValueError(
        f"{context}: pinned C1 corpus {eff_name!r} requires explicit c1_pinned_corpus_structures_sha256 content pin"
    )


def resolve_pinned_c1_corpus_spectra_meta_sha256(
    bundle_raw: Mapping[str, object] | None,
    *,
    c1_gate_exact_eligible: bool = False,
    pinned_corpus_name: str | None = None,
    context: str = "c1_corpus",
) -> str | None:
    """Resolve and validate the mandatory `spectra_store/meta.parquet` SHA-256 pin for a pinned C1 corpus.

    For canonical `'library_open_v2'`, ALWAYS enforces `LIBRARY_OPEN_V2_SPECTRA_META_SHA256` (rejecting
    any bundle that attempts to substitute a different digest under `'library_open_v2'`).
    For any other explicit `c1_pinned_corpus`, requires an explicit valid 64-hex
    `c1_pinned_corpus_spectra_meta_sha256` in `displacement_policy`.
    """
    eff_name = (
        pinned_corpus_name.strip()
        if isinstance(pinned_corpus_name, str) and pinned_corpus_name.strip()
        else resolve_pinned_c1_corpus_name(bundle_raw, c1_gate_exact_eligible=c1_gate_exact_eligible)
    )
    if eff_name is None:
        return None
    disp_obj = (bundle_raw or {}).get("displacement_policy")
    disp = disp_obj if isinstance(disp_obj, Mapping) else {}
    raw_sha = disp.get("c1_pinned_corpus_spectra_meta_sha256")
    canonical = C1_PINNED_CORPUS_SPECTRA_META_SHA256_BY_NAME.get(eff_name)
    if raw_sha is not None and str(raw_sha).strip():
        norm_sha = str(raw_sha).strip().lower()
        if not is_hex64(norm_sha):
            raise ValueError(
                f"{context}: invalid c1_pinned_corpus_spectra_meta_sha256 {raw_sha!r} for pinned corpus {eff_name!r}"
            )
        if canonical is not None and norm_sha != canonical:
            raise ValueError(
                f"{context}: c1_pinned_corpus_spectra_meta_sha256={norm_sha[:12]} disagrees with canonical "
                f"{eff_name!r} digest {canonical[:12]}"
            )
        return norm_sha
    if canonical is not None:
        return canonical
    raise ValueError(
        f"{context}: pinned C1 corpus {eff_name!r} requires explicit c1_pinned_corpus_spectra_meta_sha256 content pin"
    )


def _normalize_spectra_store_sha256_map(
    raw_map: object,
    *,
    pinned_corpus_name: str | None = None,
    context: str = "c1_corpus",
    field_name: str = "c1_pinned_corpus_spectra_store_sha256",
) -> dict[str, str]:
    """Validate and normalize a complete 6-file `spectra_store/` SHA-256 pin mapping."""
    if not isinstance(raw_map, Mapping):
        raise ValueError(
            f"{context}: {field_name} must be a mapping of all {len(SPECTRUM_STORE_REQUIRED_FILES)} "
            f"SpectrumStore files, got {type(raw_map).__name__}"
        )
    req_set = set(SPECTRUM_STORE_REQUIRED_FILES)
    raw_keys = set(raw_map.keys())
    missing = sorted(req_set - raw_keys)
    extra = sorted(raw_keys - req_set)
    if missing or extra:
        raise ValueError(
            f"{context}: {field_name} must pin exact 6 SpectrumStore files "
            f"(missing={missing}, unexpected={extra})"
        )
    norm: dict[str, str] = {}
    for fname in sorted(SPECTRUM_STORE_REQUIRED_FILES):
        val = raw_map.get(fname)
        s = str(val).strip().lower() if val is not None else ""
        if not is_hex64(s):
            raise ValueError(f"{context}: invalid {field_name}[{fname!r}] SHA-256 {val!r}")
        norm[fname] = s
    if pinned_corpus_name is not None:
        canonical = C1_PINNED_CORPUS_SPECTRA_STORE_SHA256_BY_NAME.get(str(pinned_corpus_name).strip())
        if canonical is not None:
            for fname in sorted(SPECTRUM_STORE_REQUIRED_FILES):
                if norm[fname] != canonical[fname]:
                    raise ValueError(
                        f"{context}: {field_name}[{fname!r}]={norm[fname][:12]} disagrees with canonical "
                        f"{pinned_corpus_name!r} digest {canonical[fname][:12]}"
                    )
    return norm


def resolve_pinned_c1_corpus_spectra_store_sha256(
    bundle_raw: Mapping[str, object] | None,
    *,
    c1_gate_exact_eligible: bool = False,
    pinned_corpus_name: str | None = None,
    context: str = "c1_corpus",
) -> dict[str, str] | None:
    """Resolve and validate the mandatory full 6-file `spectra_store/` SHA-256 manifest pin for a pinned C1 corpus.

    For canonical `'library_open_v2'`, ALWAYS enforces all 6 digests in `LIBRARY_OPEN_V2_SPECTRA_STORE_SHA256`
    (rejecting any bundle attempting to substitute any file digest under `'library_open_v2'`).
    For any other explicit `c1_pinned_corpus`, requires an explicit valid 6-file
    `c1_pinned_corpus_spectra_store_sha256` mapping in `displacement_policy`.
    """
    eff_name = (
        pinned_corpus_name.strip()
        if isinstance(pinned_corpus_name, str) and pinned_corpus_name.strip()
        else resolve_pinned_c1_corpus_name(bundle_raw, c1_gate_exact_eligible=c1_gate_exact_eligible)
    )
    if eff_name is None:
        return None
    disp_obj = (bundle_raw or {}).get("displacement_policy")
    disp = disp_obj if isinstance(disp_obj, Mapping) else {}
    raw_store = disp.get("c1_pinned_corpus_spectra_store_sha256")
    canonical = C1_PINNED_CORPUS_SPECTRA_STORE_SHA256_BY_NAME.get(eff_name)
    if raw_store is not None:
        norm = _normalize_spectra_store_sha256_map(
            raw_store,
            pinned_corpus_name=eff_name,
            context=context,
        )
    elif canonical is not None:
        norm = dict(canonical)
    else:
        raise ValueError(
            f"{context}: pinned C1 corpus {eff_name!r} requires explicit 6-file "
            "c1_pinned_corpus_spectra_store_sha256 content pin"
        )
    raw_meta = disp.get("c1_pinned_corpus_spectra_meta_sha256")
    if raw_meta is not None and str(raw_meta).strip():
        norm_meta = str(raw_meta).strip().lower()
        if not is_hex64(norm_meta):
            raise ValueError(
                f"{context}: invalid c1_pinned_corpus_spectra_meta_sha256 {raw_meta!r} for pinned corpus {eff_name!r}"
            )
        if norm_meta != norm["meta.parquet"]:
            raise ValueError(
                f"{context}: c1_pinned_corpus_spectra_meta_sha256={norm_meta[:12]} disagrees with "
                f"c1_pinned_corpus_spectra_store_sha256['meta.parquet']={norm['meta.parquet'][:12]}"
            )
    return norm


def validate_c1_corpus_dir(
    path: str | Path,
    *,
    expected_structures_sha256: str | None = None,
    expected_spectra_meta_sha256: str | None = None,
    expected_spectra_store_sha256: Mapping[str, str] | None = None,
    pinned_corpus_name: str | None = None,
    verify_payload_hashes: bool = True,
    release_manifest_files: Mapping[str, Mapping[str, object]] | None = None,
    corpus_relpath_prefix: str | None = None,
    large_payload_threshold_bytes: int = SPECTRUM_STORE_STUB_HASH_THRESHOLD_BYTES,
    context: str = "c1_corpus",
) -> str:
    """Verify `path` has complete `SpectrumStore` payload (`spectra_store/`) + aligned `structures.parquet`
    matching pinned SHA-256 digests (`structures.parquet` AND all 6 `spectra_store/` files).

    Checks:
      1. `spectra_store/` directory and non-empty `structures.parquet` exist and stay confined.
      2. Every exact file loaded by `casmi.spectra.SpectrumStore.__init__`
         (`mz.npy`, `intensity.npy`, `peak_off.npy`, `ce.npy`, `meta.parquet`, `adducts.txt`)
         exists, stays confined, and is non-empty.
      3. Pinned `structures.parquet` AND all 6 `spectra_store/` SHA-256 digests match:
         - When `verify_payload_hashes=True` (default; build, `run_v8_stage`, `serve_v8_on_v7fix`,
           rerun entry & `localize_v8_assets`), hashes EVERY one of the 6 files on disk fail-closed.
         - When `verify_payload_hashes=False` (commit-stub preflight ONLY), STILL hashes
           `adducts.txt`, `meta.parquet`, `peak_off.npy`, `ce.npy` (and any `mz.npy`/`intensity.npy`
           <= `large_payload_threshold_bytes`, default 100 MiB) on disk, AND for >100 MiB
           `mz.npy`/`intensity.npy` requires `casmi-release.json` manifest to carry the EXACT pinned
           SHA-256 digest + exact on-disk byte size (failing closed on any mismatch or missing manifest).
      4. `adducts.txt` has at least one non-empty adduct, NumPy `.npy` headers & shapes/endpoints
         are self-consistent (`len(mz) == len(intensity)`, `peak_off[0] == 0`, `peak_off[-1] == len(mz)`,
         `len(peak_off) == n_scans + 1 >= 2`, `ce.shape[0] == n_scans`), and both Parquet files carry
         valid `PAR1` magic + non-empty `meta.parquet` with all `SpectrumStore`/`serve_c1_matcher`
         columns (`mol_id`, `precursor_mz`, `adduct_id`, `lib_id`, `domain_id`, `high_res`, `n_peaks`,
         `mode`, `adduct`) and every `mol_id` present in `structures.parquet`.
    """
    p = Path(path)
    assert_safe_staging_path(p, context=context)
    if not p.is_dir():
        raise FileNotFoundError(f"{context}: C1 corpus directory does not exist: {p}")
    spectra_dir = p / "spectra_store"
    structs_p = p / "structures.parquet"
    if spectra_dir.is_symlink() or spectra_dir.exists():
        assert_safe_staging_path(spectra_dir, allow_root=p, context=f"{context}:spectra_store")
    if structs_p.is_symlink() or structs_p.exists():
        assert_safe_staging_path(structs_p, allow_root=p, context=f"{context}:structures.parquet")
    if not spectra_dir.is_dir() or not structs_p.is_file() or structs_p.stat().st_size <= 0:
        raise FileNotFoundError(
            f"{context}: C1 corpus {p} missing spectra_store or structures.parquet"
        )

    missing_store: list[str] = []
    for fname in SPECTRUM_STORE_REQUIRED_FILES:
        fp = spectra_dir / fname
        if fp.is_symlink() or fp.exists():
            assert_safe_staging_path(fp, allow_root=p, context=f"{context}:spectra_store/{fname}")
        if not fp.is_file() or fp.stat().st_size <= 0:
            missing_store.append(fname)
    if missing_store:
        raise FileNotFoundError(
            f"{context}: C1 corpus {p}/spectra_store missing required SpectrumStore file(s): {missing_store}"
        )

    eff_pinned = (
        str(pinned_corpus_name).strip()
        if pinned_corpus_name is not None and str(pinned_corpus_name).strip()
        else None
    )
    exp_sha = expected_structures_sha256
    if exp_sha is None and eff_pinned is not None:
        exp_sha = C1_PINNED_CORPUS_STRUCTURES_SHA256_BY_NAME.get(eff_pinned)
    obs_sha = _sha256_file_hex(structs_p)
    if exp_sha is not None:
        norm_exp = str(exp_sha).strip().lower()
        if not is_hex64(norm_exp):
            raise ValueError(f"{context}: invalid expected C1 corpus structures.parquet SHA-256 {exp_sha!r}")
        if obs_sha != norm_exp:
            raise ValueError(
                f"{context}: C1 corpus structures.parquet SHA-256 mismatch for pinned corpus "
                f"{pinned_corpus_name!r} in {p} (got {obs_sha[:12]}, expected {norm_exp[:12]})"
            )

    exp_store_sha: dict[str, str] | None = None
    if expected_spectra_store_sha256 is not None:
        exp_store_sha = _normalize_spectra_store_sha256_map(
            expected_spectra_store_sha256,
            pinned_corpus_name=eff_pinned,
            context=context,
            field_name="expected_spectra_store_sha256",
        )
    elif eff_pinned is not None and eff_pinned in C1_PINNED_CORPUS_SPECTRA_STORE_SHA256_BY_NAME:
        exp_store_sha = dict(C1_PINNED_CORPUS_SPECTRA_STORE_SHA256_BY_NAME[eff_pinned])

    meta_p = spectra_dir / "meta.parquet"
    exp_meta_sha = expected_spectra_meta_sha256
    if exp_meta_sha is None and eff_pinned is not None:
        exp_meta_sha = C1_PINNED_CORPUS_SPECTRA_META_SHA256_BY_NAME.get(eff_pinned)
    if exp_meta_sha is not None:
        norm_exp_meta = str(exp_meta_sha).strip().lower()
        if not is_hex64(norm_exp_meta):
            raise ValueError(
                f"{context}: invalid expected C1 corpus spectra_store/meta.parquet SHA-256 {exp_meta_sha!r}"
            )
        if exp_store_sha is not None and norm_exp_meta != exp_store_sha["meta.parquet"]:
            raise ValueError(
                f"{context}: expected_spectra_meta_sha256={norm_exp_meta[:12]} disagrees with "
                f"expected_spectra_store_sha256['meta.parquet']={exp_store_sha['meta.parquet'][:12]}"
            )
        if exp_store_sha is None:
            obs_meta_sha = _sha256_file_hex(meta_p)
            if obs_meta_sha != norm_exp_meta:
                raise ValueError(
                    f"{context}: C1 corpus spectra_store/meta.parquet SHA-256 mismatch for pinned corpus "
                    f"{pinned_corpus_name!r} in {p} (got {obs_meta_sha[:12]}, expected {norm_exp_meta[:12]})"
                )

    canonical_bytes = (
        C1_PINNED_CORPUS_SPECTRA_STORE_BYTES_BY_NAME.get(eff_pinned)
        if eff_pinned is not None
        else None
    )
    rel_prefix = (corpus_relpath_prefix or "").strip().strip("/")
    if exp_store_sha is not None:
        for fname in sorted(SPECTRUM_STORE_REQUIRED_FILES):
            fp = spectra_dir / fname
            exp_f_sha = exp_store_sha[fname]
            obs_sz = fp.stat().st_size
            if canonical_bytes is not None and obs_sz != canonical_bytes[fname]:
                raise ValueError(
                    f"{context}: C1 corpus spectra_store/{fname} byte size mismatch for pinned corpus "
                    f"{pinned_corpus_name!r} in {p} (got {obs_sz}, expected {canonical_bytes[fname]})"
                )
            manifest_rel = f"{rel_prefix}/spectra_store/{fname}" if rel_prefix else f"spectra_store/{fname}"
            if release_manifest_files is not None:
                m_entry = release_manifest_files.get(manifest_rel)
                if (
                    not isinstance(m_entry, Mapping)
                    or "bytes" not in m_entry
                    or not is_hex64(m_entry.get("sha256"))
                ):
                    raise ValueError(
                        f"{context}: casmi-release.json missing valid bytes/sha256 entry for {manifest_rel!r}"
                    )
                m_sha = str(m_entry["sha256"]).strip().lower()
                m_bytes = int(m_entry["bytes"])
                if m_sha != exp_f_sha:
                    raise ValueError(
                        f"{context}: C1 corpus spectra_store/{fname} SHA-256 mismatch in casmi-release.json "
                        f"for pinned corpus {pinned_corpus_name!r} ({manifest_rel!r}: got {m_sha[:12]}, "
                        f"expected {exp_f_sha[:12]})"
                    )
                if m_bytes != obs_sz:
                    raise ValueError(
                        f"{context}: casmi-release.json byte size for {manifest_rel!r} ({m_bytes}) "
                        f"!= on-disk size ({obs_sz})"
                    )
            defer_large_hash = (
                (not verify_payload_hashes)
                and (fname in SPECTRUM_STORE_LARGE_PAYLOAD_FILES)
                and (obs_sz > int(large_payload_threshold_bytes))
            )
            if defer_large_hash:
                if release_manifest_files is None:
                    raise ValueError(
                        f"{context}: verify_payload_hashes=False for large spectra_store/{fname} "
                        f"({obs_sz}B > {large_payload_threshold_bytes}B) requires casmi-release.json manifest"
                    )
                continue
            obs_f_sha = _sha256_file_hex(fp)
            if obs_f_sha != exp_f_sha:
                raise ValueError(
                    f"{context}: C1 corpus spectra_store/{fname} SHA-256 mismatch for pinned corpus "
                    f"{pinned_corpus_name!r} in {p} (got {obs_f_sha[:12]}, expected {exp_f_sha[:12]})"
                )

    adduct_lines = [ln.strip() for ln in (spectra_dir / "adducts.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not adduct_lines:
        raise ValueError(f"{context}: C1 corpus {p}/spectra_store/adducts.txt has no adduct entries")

    mz_shape, _mz_descr, _ = _read_npy_header(spectra_dir / "mz.npy", context=f"{context}:spectra_store")
    int_shape, _int_descr, _ = _read_npy_header(spectra_dir / "intensity.npy", context=f"{context}:spectra_store")
    off_shape, off_descr, off_pos = _read_npy_header(spectra_dir / "peak_off.npy", context=f"{context}:spectra_store")
    ce_shape, _ce_descr, _ = _read_npy_header(spectra_dir / "ce.npy", context=f"{context}:spectra_store")

    if len(mz_shape) != 1 or len(int_shape) != 1 or mz_shape[0] != int_shape[0]:
        raise ValueError(
            f"{context}: C1 spectra_store mz.npy shape {mz_shape} != intensity.npy shape {int_shape} in {p}"
        )
    if len(off_shape) != 1 or off_shape[0] < 2:
        raise ValueError(
            f"{context}: C1 spectra_store peak_off.npy must be 1D with >= 2 elements, got {off_shape} in {p}"
        )
    n_scans = off_shape[0] - 1
    first_off = _read_npy_int_at(spectra_dir / "peak_off.npy", off_descr, off_pos, 0, context=f"{context}:spectra_store")
    last_off = _read_npy_int_at(
        spectra_dir / "peak_off.npy", off_descr, off_pos, n_scans, context=f"{context}:spectra_store"
    )
    if first_off != 0 or last_off != mz_shape[0]:
        raise ValueError(
            f"{context}: C1 spectra_store peak_off.npy endpoints ({first_off}, {last_off}) do not match "
            f"mz.npy length {mz_shape[0]} in {p}"
        )
    if len(ce_shape) not in (1, 2) or ce_shape[0] != n_scans:
        raise ValueError(
            f"{context}: C1 spectra_store ce.npy shape {ce_shape} does not match n_scans={n_scans} in {p}"
        )

    _check_parquet_magic(structs_p, context=f"{context}:structures.parquet")
    _check_parquet_magic(meta_p, context=f"{context}:spectra_store/meta.parquet")
    _validate_c1_parquet_alignment(structs_p, meta_p, expected_n_scans=n_scans, context=context)
    return obs_sha


def validate_v14_bundle_identity(
    *,
    bundle_raw: Mapping[str, object],
    v8_header: Mapping[str, object] | None = None,
    bundle_sha256: str | None = None,
    require_v14: bool = True,
    context: str = "v14",
) -> V14BundleIdentity:
    """Single shared v14 bundle identity check across build, commit-stub preflight, and rerun entry.

    Rejects legacy `v13` bundles (or mismatched header/bundle versions or digests) fail-closed.
    """
    if not isinstance(bundle_raw, Mapping):
        raise ValueError(f"{context}: model_bundle.json must be a JSON object")

    version = str(bundle_raw.get("version") or "").strip()
    disp_obj = bundle_raw.get("displacement_policy")
    disp = disp_obj if isinstance(disp_obj, Mapping) else {}
    disp_enabled = bool(disp.get("enabled", False))
    c1_enabled = bool(disp.get("c1_enabled", False)) if disp_enabled else False
    c1_gate = bool(disp.get("c1_gate_exact_eligible", False)) if c1_enabled else False
    pass2_enabled = bool(disp.get("pass2_enabled", False)) if disp_enabled else False
    c1_pinned = resolve_pinned_c1_corpus_name(bundle_raw, c1_gate_exact_eligible=c1_gate)
    c1_pinned_sha = (
        resolve_pinned_c1_corpus_structures_sha256(
            bundle_raw,
            c1_gate_exact_eligible=c1_gate,
            pinned_corpus_name=c1_pinned,
            context=context,
        )
        if c1_pinned is not None
        else None
    )
    c1_pinned_meta_sha = (
        resolve_pinned_c1_corpus_spectra_meta_sha256(
            bundle_raw,
            c1_gate_exact_eligible=c1_gate,
            pinned_corpus_name=c1_pinned,
            context=context,
        )
        if c1_pinned is not None
        else None
    )
    c1_pinned_store_sha = (
        resolve_pinned_c1_corpus_spectra_store_sha256(
            bundle_raw,
            c1_gate_exact_eligible=c1_gate,
            pinned_corpus_name=c1_pinned,
            context=context,
        )
        if c1_pinned is not None
        else None
    )

    if require_v14:
        if not version or not version.startswith("v14"):
            raise ValueError(
                f"{context}: expected v14 bundle version in model_bundle.json, got {version!r} "
                "(rejecting legacy/non-v14 release)"
            )
        if not disp_enabled:
            raise ValueError(
                f"{context}: v14 bundle {version!r} requires displacement_policy.enabled=True"
            )

    eff_sha = bundle_sha256.strip().lower() if isinstance(bundle_sha256, str) and bundle_sha256.strip() else None
    if eff_sha is not None and not is_hex64(eff_sha):
        raise ValueError(f"{context}: invalid model_bundle.json sha256 digest {bundle_sha256!r}")

    if v8_header is not None:
        hdr_ver = str(v8_header.get("bundle_version") or "").strip()
        if require_v14:
            if not hdr_ver or not hdr_ver.startswith("v14"):
                raise ValueError(
                    f"{context}: expected v14 bundle_version in casmi-v8-release.json, got {hdr_ver!r} "
                    "(rejecting legacy/non-v14 release)"
                )
            if hdr_ver != version:
                raise ValueError(
                    f"{context}: casmi-v8-release.json bundle_version={hdr_ver!r} != "
                    f"model_bundle.json version={version!r}"
                )
        hdr_sha_raw = v8_header.get("bundle_sha256")
        if hdr_sha_raw is not None or require_v14:
            hdr_sha = str(hdr_sha_raw or "").strip().lower()
            if not is_hex64(hdr_sha):
                raise ValueError(
                    f"{context}: casmi-v8-release.json missing valid bundle_sha256 (got {hdr_sha_raw!r})"
                )
            if eff_sha is not None and hdr_sha != eff_sha:
                raise ValueError(
                    f"{context}: casmi-v8-release.json bundle_sha256={hdr_sha[:12]} != "
                    f"model_bundle.json sha256={eff_sha[:12]}"
                )
            eff_sha = hdr_sha
        hdr_c1_sha = v8_header.get("c1_pinned_corpus_structures_sha256")
        if hdr_c1_sha is not None and str(hdr_c1_sha).strip():
            norm_hdr_c1 = str(hdr_c1_sha).strip().lower()
            if not is_hex64(norm_hdr_c1):
                raise ValueError(
                    f"{context}: casmi-v8-release.json invalid c1_pinned_corpus_structures_sha256 {hdr_c1_sha!r}"
                )
            if c1_pinned_sha is not None and norm_hdr_c1 != c1_pinned_sha:
                raise ValueError(
                    f"{context}: casmi-v8-release.json c1_pinned_corpus_structures_sha256={norm_hdr_c1[:12]} != "
                    f"expected {c1_pinned_sha[:12]}"
                )
        hdr_c1_meta_sha = v8_header.get("c1_pinned_corpus_spectra_meta_sha256")
        if hdr_c1_meta_sha is not None and str(hdr_c1_meta_sha).strip():
            norm_hdr_c1_meta = str(hdr_c1_meta_sha).strip().lower()
            if not is_hex64(norm_hdr_c1_meta):
                raise ValueError(
                    f"{context}: casmi-v8-release.json invalid c1_pinned_corpus_spectra_meta_sha256 {hdr_c1_meta_sha!r}"
                )
            if c1_pinned_meta_sha is not None and norm_hdr_c1_meta != c1_pinned_meta_sha:
                raise ValueError(
                    f"{context}: casmi-v8-release.json c1_pinned_corpus_spectra_meta_sha256={norm_hdr_c1_meta[:12]} != "
                    f"expected {c1_pinned_meta_sha[:12]}"
                )
        hdr_c1_store_sha = v8_header.get("c1_pinned_corpus_spectra_store_sha256")
        if hdr_c1_store_sha is not None:
            norm_hdr_store = _normalize_spectra_store_sha256_map(
                hdr_c1_store_sha,
                pinned_corpus_name=c1_pinned,
                context=f"{context}:casmi-v8-release.json",
                field_name="c1_pinned_corpus_spectra_store_sha256",
            )
            if c1_pinned_store_sha is not None and norm_hdr_store != c1_pinned_store_sha:
                diff = [
                    f"{k}:{norm_hdr_store[k][:8]}!={c1_pinned_store_sha[k][:8]}"
                    for k in sorted(SPECTRUM_STORE_REQUIRED_FILES)
                    if norm_hdr_store[k] != c1_pinned_store_sha[k]
                ]
                raise ValueError(
                    f"{context}: casmi-v8-release.json c1_pinned_corpus_spectra_store_sha256 mismatch: {diff}"
                )

    return V14BundleIdentity(
        bundle_version=version,
        bundle_sha256=eff_sha,
        displacement_enabled=disp_enabled,
        c1_enabled=c1_enabled,
        c1_gate_exact_eligible=c1_gate,
        c1_pinned_corpus=c1_pinned,
        c1_pinned_corpus_structures_sha256=c1_pinned_sha,
        pass2_enabled=pass2_enabled,
        c1_pinned_corpus_spectra_meta_sha256=c1_pinned_meta_sha,
        c1_pinned_corpus_spectra_store_sha256=c1_pinned_store_sha,
    )
