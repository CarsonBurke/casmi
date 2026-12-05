"""Kaggle submission kernel for `v14-specworld-clean-issuer` (Wave A: `v13-v8contract` +
`C1BagGraphMatcher v4` + `c1_gate_exact_eligible=True` + `Fwd6b 50/50` + Calibrated Pass-2 C3 +
`SpecWorld GraphCompletionDecoder v2` via auditable `Top25DisplacementPolicy`).

Hardened with:
  1. Bulletproof `--commit-stub` weekly GPU quota protection:
     - `DEFAULT_COMMIT_STUB_ONLY = True` (billed non-rerun commits ALWAYS fail-closed into `<60s`
       preflight stub unless `CASMI_COMMIT_STUB_ONLY=0` is explicitly set; scoring reruns with
       `KAGGLE_IS_COMPETITION_RERUN` in `{"1", "true", "yes"}` ALWAYS bypass stub mode).
     - `SIGALRM(60)` hard wall-clock bound over discovery + preflight on non-rerun commits.
     - Single pruned scandir walk (`_scan_input_markers`) avoiding multi-second gcsfuse globs.
     - Exact shared `slot_fill.json` + `model_bundle.json` + all 5 v13 checkpoints + `package-v7`
       presence/size checks, manifest verification, control/entrypoint SHA-256 verification,
       syntax-compile, and real parse-only `argparse` validation of the exact staged
       `run_v8_stage.py` CLI argv.
  2. Fail-closed Stage-B publication on real scoring reruns:
     - Stage-A (`fsi-fix` `w1.py`) writes its intermediate CSV inside `TREE`, NEVER to
       `WORK/submission.csv`.
     - `WORK/submission.csv` is published atomically ONLY after Stage-B (`run_v8_stage.py`) exits 0
       AND `v8_stage_receipt.json` proves `nan_scores == 0`, `duplicate_metric_keys == 0`, and
       exact SHA-256 + byte-size match on `submission.csv`. Stage-B NEVER silently falls back to
       publishing `fsi-fix`.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import glob
import hashlib
import importlib.util
import json
import math
import os
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi"))
RERUN = "KAGGLE_IS_COMPETITION_RERUN"
COMMIT_STUB_REQUIRED_ENV = "CASMI_COMMIT_STUB_ONLY"
# Independent launcher quota guard: billed non-rerun commits ALWAYS fail-closed unless commit-stub
# succeeds (even if the v8/v13 delta dataset attachment were missing!). Scoring reruns
# (`KAGGLE_IS_COMPETITION_RERUN` in {"1", "true", "yes"}) ALWAYS bypass stub mode and run the full pipeline.
DEFAULT_COMMIT_STUB_ONLY = True
COMMIT_STUB_DEADLINE_S = 60
VISIBLE_TEST_SHA256 = "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0"
VISIBLE_TEST_BYTES = 4848729
VISIBLE_SAMPLE_SHA256 = "34c45718efeb03b9d130c7f1ed5a1a72f92c8818479a49d5feef08b5a9f18e04"
VISIBLE_SAMPLE_BYTES = 43619
STUB_SMALL_HASH_MAX_BYTES = 1024 * 1024
START = time.monotonic()

CATALOGUE_MANIFEST = "casmi-inverse-catalogue.json"
ENTROPY_REFERENCE = Path("data/analog_reference")
ISOMERS = "casmi-isomers.json"
ISOMERS_EXPECTED_DATABASE = "data/db/structures.parquet"
COPY_BLOCK = 1 << 24
RUNTIME = "casmi-torch.json"
SITE_PTH = "casmi-runtime.pth"
WRITER_COMPILER_MANIFEST = "casmi-writer-compiler.json"
WRITER_COMPILER_PAYLOAD = "writer-compiler.bin"
TOKEN_PROBE = "casmi-token-probe.json"
LEDGER = "CASMI_LEDGER"
MARKER = "casmi-fallback-marker.json"
FALLBACK = "CCO"
MAX_RANK = 25
LIMIT_S = 9 * 3600

V8_RELEASE = "casmi-v8-release.json"
V7_PACKAGE = "casmi-c3-v7.json"
V7_NEEDED = (
    "engines.json",
    "engines/e2e/ema_fixed.pt",
    "engines/e2e_backbone/ema_5176.pt",
    "engines/forward/ema_fixed.pt",
    "engines/treecross/ema_fixed.pt",
    "kaggle/writer/v7_stage2_infer.py",
)
V7_FH_WRITER_RELPATH = "engines/writer_v5/best_bf16.pt"
V7_FH_INDEX_DIR_RELPATH = "formula/index"
V7_FH_INDEX_FILES = (
    "formula/index/group_formula.npy",
    "formula/index/group_mass.npy",
    "formula/index/meta.json",
)
V7_FH_INDEX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "formula/index/group_mass.npy",
        "formula/index/group_formula.npy",
        "formula/index/f_mass.npy",
        "formula/index/f_formula.npy",
        "formula/index/meta.json",
    }
)
V7_ALLOWED_RELPATHS: frozenset[str] = frozenset(
    (*V7_NEEDED, V7_FH_WRITER_RELPATH, *V7_FH_INDEX_ALLOWLIST)
)
# Checkpoints expected for a v14-specworld-clean-issuer release (verified in commit-stub + live)
V13_CHECKPOINT_KEYS = (
    "fwd45_relpath",
    "fwd5_relpath",
    "fwd6_relpath",
    "e2e_v2_relpath",
    "tc_v3_relpath",
    "c1_relpath",
)
V14_PASS2_GENERATOR_KEYS = (
    "gc_v2_relpath",
    "isorefine_v2_relpath",
    "specgen_v4_relpath",
    "modular_np_relpath",
)
V14_OPTIONAL_CHECKPOINT_KEYS = (
    "gc_v2_relpath",
    "specuni_v29_relpath",
    "isorefine_v2_relpath",
    "specgen_v4_relpath",
    "modular_np_relpath",
    "specembed_v2_relpath",
    "specembed_v3_relpath",
    "specuni_trunk_relpath",
)
V14_CLI_PATH_BINDINGS: tuple[tuple[str, str, bool], ...] = (
    ("c1_corpus_relpath", "--c1-corpus-dir", True),
    ("gc_v2_relpath", "--gc-v2-ckpt", False),
    ("specuni_v29_relpath", "--specuni-v29-ckpt", False),
    ("distill_se3_cache_relpath", "--distill-se3-cache", True),
    ("fh_writer_relpath", "--fh-writer-ckpt", False),
    ("fh_index_relpath", "--fh-index-dir", True),
    ("isorefine_v2_relpath", "--isorefine-v2-ckpt", False),
    ("specgen_v4_relpath", "--specgen-v4-ckpt", False),
    ("specgen_donor_store_relpath", "--specgen-donor-store", True),
    ("modular_np_relpath", "--modular-np-ckpt", False),
    ("modular_np_bank_relpath", "--modular-np-bank", True),
    ("specembed_v2_relpath", "--specembed-v2-ckpt", False),
    ("specembed_v3_relpath", "--specembed-v3-ckpt", False),
    ("specembed_v3_cache_relpath", "--specembed-v3-cache", True),
    ("specuni_trunk_relpath", "--specuni-trunk-ckpt", False),
    ("lib_open_structures_relpath", "--lib-open-structures", False),
    ("db_structures_relpath", "--db-structures", False),
    ("data_root_relpath", "--data-root", True),
    ("exclude_keys_global_relpath", "--exclude-keys-global", False),
    ("per_qid_exclude_keys_relpath", "--per-qid-exclude-keys", False),
)
DISTILL_CACHE_REQUIRED_FILES = (
    "meta.json",
    "polarity_manifest.json",
    "keys.parquet",
    "embeddings.npy",
    "embeddings_pos.npy",
    "embeddings_neg.npy",
)
SPECEMBED_CACHE_REQUIRED_FILES = (
    "meta.json",
    "keys.parquet",
    "embeddings.npy",
)

SCHEMA = {
    "molecule_id": "str",
    "spectrum_id": "str",
    "ms2_mzs": "list",
    "ms2_normalized_intensities": "list",
    "base_peak_intensity": "float",
    "adduct": "str",
    "ionization_mode": "str",
    "instrument_type": "str",
    "precursor_mz": "float",
    "collision_energy_orig": "str",
    "collision_energy_ev": "list",
    "collision_energy_orig_units": "str",
}

RUNTIME_REPORT = r"""
import ctypes, importlib.metadata, json, sys, time


def driver_version():
    version = ctypes.c_int()
    return version.value if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)) == 0 else None


start = time.monotonic()
import torch
seconds = time.monotonic() - start
devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
print(json.dumps({
    "packages": {name: importlib.metadata.version(name) for name in json.loads(sys.argv[1])},
    "torch": torch.__version__, "torch_file": torch.__file__,
    "import_s": round(seconds, 2), "cuda": torch.version.cuda, "arch": torch.cuda.get_arch_list(),
    "driver": driver_version() if devices else None,
    "devices": [{"name": d.name, "capability": [d.major, d.minor]} for d in devices]}))
"""

_FIND_SKIP_DIRS = frozenset(
    {
        "__pycache__",
        "src",
        "wheels",
        "data",
        "engines",
        "fwd45",
        "fwd5",
        "fwd6b",
        "e2e_v2",
        "tc_v3",
        "c1_v4",
        "gc_v2",
        "isorefine_v2",
        "specgen_v4",
        "modular_np",
        "specembed_v2",
        "specembed_v3",
        "specuni_trunk",
        "keys",
        "formula",
        "treecross",
        "e2e",
        "forward",
        "configs",
        "spectra_store",
        "run",
        "f0",
        "aprime",
    }
)
_FIND_CACHE: dict[tuple[str, tuple[tuple[str, int], ...]], dict[str, list[Path]]] = {}


def _input_dir_signature(root: Path) -> tuple[tuple[str, int], ...]:
    try:
        entries = []
        with os.scandir(root) as it:
            for e in it:
                try:
                    entries.append((e.name, e.stat(follow_symlinks=False).st_mtime_ns))
                except OSError:
                    entries.append((e.name, 0))
        entries.sort()
        return tuple(entries)
    except OSError:
        return ()


def _check_forbidden_path_parts_local(path: Path, *, context: str, label: str) -> None:
    """Pure-stdlib forbidden-path guard matching `release_contract._check_forbidden_path_parts`."""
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


def _attachment_root_for_input_path(path: Path, *, input_root: Path | None = None) -> Path:
    """Return the attachment root (`INPUT/<attachment>` or `INPUT`) for a path discovered under `INPUT`."""
    base = Path(input_root) if input_root is not None else INPUT
    p = Path(path)
    try:
        rel = p.relative_to(base)
    except ValueError:
        try:
            base_res = base.resolve(strict=False)
            rel = p.relative_to(base_res)
            base = base_res
        except ValueError as exc:
            raise ValueError(f"discovered path {p} is outside INPUT root {base}") from exc
    if len(rel.parts) <= 1:
        return base
    return base / rel.parts[0]


def _assert_confined_path(
    path: Path,
    *,
    allow_root: Path,
    allowlist: frozenset[str] | set[str] | None = None,
    context: str = "confined_path",
    contract=None,
    check_forbidden: bool = True,
) -> Path:
    """Enforce root confinement, symlink-escape checks, forbidden-path guard, and optional allowlist BEFORE opening/copying."""
    if not check_forbidden:
        raise ValueError(f"{context}: disabling forbidden-path validation is not permitted")
    raw_p = Path(path)
    root_p = Path(allow_root)
    if contract is not None:
        return contract.assert_safe_staging_path(
            raw_p,
            allow_root=root_p,
            allowlist=allowlist,
            context=context,
        )

    _check_forbidden_path_parts_local(raw_p, context=context, label="logical")
    _check_forbidden_path_parts_local(root_p, context=context, label="allow-root")
    if os.path.islink(root_p):
        _check_forbidden_path_parts_local(Path(os.readlink(root_p)), context=context, label="allow-root-symlink")
    root_norm = Path(os.path.normpath(os.path.abspath(os.fspath(root_p))))
    root_res = Path(os.path.realpath(os.fspath(root_p)))
    _check_forbidden_path_parts_local(root_res, context=context, label="allow-root-resolved")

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
            _check_forbidden_path_parts_local(raw_link, context=context, label="symlink-target")
            cand = raw_link if raw_link.is_absolute() else cur.parent / raw_link
            cand_norm = Path(os.path.normpath(os.path.abspath(os.fspath(cand))))
            _check_forbidden_path_parts_local(cand_norm, context=context, label="symlink-normalized")
            if not cand_norm.is_relative_to(root_norm) and not cand_norm.is_relative_to(root_res):
                raise ValueError(
                    f"{context}: symlink component escapes allowed root {root_res}: {cur} -> {cand_norm}"
                )
            cur_res = Path(os.path.realpath(os.fspath(cur)))
            _check_forbidden_path_parts_local(cur_res, context=context, label="symlink-resolved")
            if not cur_res.is_relative_to(root_res):
                raise ValueError(
                    f"{context}: symlink component escapes allowed root {root_res}: {cur} -> {cur_res}"
                )

    if os.path.islink(raw_p):
        raw_link = Path(os.readlink(raw_p))
        _check_forbidden_path_parts_local(raw_link, context=context, label="symlink-target")
        cand = raw_link if raw_link.is_absolute() else raw_p.parent / raw_link
        cand_norm = Path(os.path.normpath(os.path.abspath(os.fspath(cand))))
        _check_forbidden_path_parts_local(cand_norm, context=context, label="symlink-normalized")
        if not cand_norm.is_relative_to(root_norm) and not cand_norm.is_relative_to(root_res):
            raise ValueError(f"{context}: resolved path escapes allowed root {root_res}: {raw_p} -> {cand_norm}")
    resolved = Path(os.path.realpath(os.fspath(raw_p)))
    _check_forbidden_path_parts_local(resolved, context=context, label="resolved")
    if not resolved.is_relative_to(root_res):
        raise ValueError(f"{context}: resolved path escapes allowed root {root_res}: {raw_p} -> {resolved}")

    if allowlist is not None:
        try:
            logical_rel = raw_p.relative_to(root_p).as_posix()
        except ValueError:
            logical_rel = raw_p.relative_to(root_res).as_posix()
        resolved_rel = resolved.relative_to(root_res).as_posix()
        if logical_rel not in allowlist:
            raise ValueError(f"{context}: logical path {logical_rel!r} is outside explicit runtime allowlist")
        if resolved_rel not in allowlist:
            raise ValueError(
                f"{context}: resolved symlink target {resolved_rel!r} escapes explicit runtime allowlist"
            )
    return resolved


def _assert_confined_discovered_marker(
    path: Path,
    *,
    allow_root: Path | None = None,
    input_root: Path | None = None,
    context: str = "discovered_marker",
) -> Path:
    """Confine a discovered marker/release file to its attachment root BEFORE opening or reading it."""
    p = Path(path)
    root = Path(allow_root) if allow_root is not None else _attachment_root_for_input_path(p, input_root=input_root)
    _assert_confined_path(p, allow_root=root, context=context)
    return p


def _validate_writer_compiler_archive(
    archive_marker: Path,
    *,
    input_root: Path | None = None,
    context: str = "writer_compiler_archive",
) -> Path:
    """Confine BOTH `casmi-writer-compiler.json` AND `writer-compiler.bin` (logical path, raw symlink target,
    resolved target + forbidden-path guard) to the compiler attachment root BEFORE handoff or open()."""
    marker_p = Path(archive_marker)
    archive_root = marker_p.parent
    attach_root: Path | None = None
    if input_root is not None:
        attach_root = _attachment_root_for_input_path(marker_p, input_root=input_root)
        _assert_confined_path(attach_root, allow_root=attach_root, context=f"{context}:attach_root", check_forbidden=True)
        _assert_confined_path(archive_root, allow_root=attach_root, context=f"{context}:archive_dir", check_forbidden=True)
        _assert_confined_path(marker_p, allow_root=attach_root, context=f"{context}:marker_attach", check_forbidden=True)
    _assert_confined_path(archive_root, allow_root=archive_root, context=f"{context}:root", check_forbidden=True)
    _assert_confined_path(marker_p, allow_root=archive_root, context=f"{context}:manifest", check_forbidden=True)
    payload_p = archive_root / WRITER_COMPILER_PAYLOAD
    if attach_root is not None:
        _assert_confined_path(payload_p, allow_root=attach_root, context=f"{context}:payload_attach", check_forbidden=True)
    _assert_confined_path(payload_p, allow_root=archive_root, context=f"{context}:payload", check_forbidden=True)
    if not marker_p.is_file():
        raise FileNotFoundError(f"{context}: marker is missing or not a regular file: {marker_p}")
    try:
        descriptor = json.loads(marker_p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"{context}: invalid JSON descriptor in {marker_p}: {exc}") from exc
    if not isinstance(descriptor, dict):
        raise ValueError(f"{context}: descriptor must be a JSON object: {marker_p}")
    sha = descriptor.get("sha256")
    if (
        not isinstance(descriptor.get("writer"), str)
        or not descriptor.get("writer")
        or not isinstance(descriptor.get("runtime"), dict)
        or not isinstance(sha, str)
        or len(sha) != 64
        or any(ch not in "0123456789abcdefABCDEF" for ch in sha)
    ):
        raise ValueError(f"{context}: incomplete writer compiler descriptor in {marker_p}")
    if not payload_p.is_file():
        raise FileNotFoundError(f"{context}: payload is missing or not a regular file: {payload_p}")
    if payload_p.stat().st_size <= 0:
        raise ValueError(f"{context}: payload is empty: {payload_p}")
    return archive_root


def _scan_input_markers(root: Path) -> dict[str, list[Path]]:
    """Single pruned scandir walk over `root` caching top-level/manifest filenames (avoids slow gcsfuse globs)."""
    sig = _input_dir_signature(root)
    cache_key = (str(root), sig)
    if (cached := _FIND_CACHE.get(cache_key)) is not None:
        return cached
    index: dict[str, list[Path]] = {}
    root_res = root.resolve(strict=False)
    stack: list[tuple[Path, int, Path, Path]] = [(root, 0, root, root_res)]
    while stack:
        cur, depth, attach_root, attach_root_res = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    name = entry.name
                    ep = Path(entry.path)
                    if depth == 0:
                        if entry.is_dir(follow_symlinks=True):
                            a_res = ep.resolve(strict=False)
                            _check_forbidden_path_parts_local(ep, context="_scan_input_markers", label="attachment")
                            _check_forbidden_path_parts_local(
                                a_res, context="_scan_input_markers", label="attachment-resolved"
                            )
                            stack.append((ep, 1, ep, a_res))
                        else:
                            index.setdefault(name, []).append(ep)
                    else:
                        if entry.is_symlink():
                            if entry.is_dir(follow_symlinks=True):
                                ep_res = ep.resolve(strict=False)
                                _check_forbidden_path_parts_local(
                                    Path(os.readlink(ep)), context="_scan_input_markers", label="symlink-target"
                                )
                                if not ep_res.is_relative_to(attach_root_res):
                                    raise ValueError(
                                        f"_scan_input_markers: directory symlink {ep} escapes attachment root "
                                        f"{attach_root_res} (-> {ep_res})"
                                    )
                                continue
                            # Record leaf symlink so `find()` fails closed on it BEFORE open()
                            index.setdefault(name, []).append(ep)
                        elif entry.is_dir(follow_symlinks=False):
                            if name in _FIND_SKIP_DIRS or name.startswith("payload-"):
                                continue
                            if depth < 6:
                                stack.append((ep, depth + 1, attach_root, attach_root_res))
                        else:
                            index.setdefault(name, []).append(ep)
        except OSError:
            continue
    for hits in index.values():
        hits.sort()
    _FIND_CACHE.clear()
    _FIND_CACHE[cache_key] = index
    return index


def find(name: str, required: bool = True, *, allow_recursive_fallback: bool = True) -> Path | None:
    """Locate `name` under `INPUT` via pruned scandir cache (with attachment-root confinement BEFORE return)."""
    hits = _scan_input_markers(INPUT).get(name, [])
    if not hits and required and allow_recursive_fallback:
        hits = [Path(h) for h in sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))]
    for hit in hits:
        _assert_confined_discovered_marker(hit, input_root=INPUT, context=f"find({name})")
    if len(hits) > 1:
        raise ValueError(f"multiple {name} files under {INPUT}: {[str(h) for h in hits]}")
    if required and not hits:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return hits[0] if hits else None


def stamp(what: str) -> None:
    root = next((p for p in (TREE, *TREE.parents) if p.exists()), TREE.anchor)
    free = shutil.disk_usage(root).free / 2**30
    print(f"[{time.monotonic() - START:7.0f}s] [{free:6.1f} GiB free] {what}", flush=True)


def _assert_confined_manifest_member(root: Path, rel: object, *, what: str) -> Path:
    """Validate a manifest member relpath against forbidden-path policy, traversal, symlinks & root confinement BEFORE stat/open."""
    if not isinstance(rel, str) or not rel.strip() or "\x00" in rel:
        raise ValueError(f"{what}: invalid manifest path {rel!r}")
    rel_p = Path(rel)
    if rel_p.is_absolute() or rel.startswith(("/", "\\")) or ".." in rel_p.parts:
        raise ValueError(f"{what}: unsafe manifest path {rel!r}")
    _check_forbidden_path_parts_local(rel_p, context=what, label="manifest-logical")
    dst_f = root / rel_p
    _assert_confined_path(dst_f, allow_root=root, context=f"{what}:manifest:{rel}")
    return dst_f


def _walk_release_files(root: Path, *, what: str) -> set[str]:
    """Walk `root` via scandir, rejecting forbidden paths & escaping symlinks BEFORE stat(), is_file(), or open()."""
    root_res = root.resolve(strict=False)
    actual: set[str] = set()
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for entry in it:
                ep = Path(entry.path)
                _check_forbidden_path_parts_local(ep, context=what, label="walk-logical")
                _check_forbidden_path_parts_local(ep.relative_to(root), context=what, label="walk-relative")
                if entry.is_symlink():
                    raw_link = Path(os.readlink(ep))
                    _check_forbidden_path_parts_local(raw_link, context=what, label="walk-symlink-target")
                    ep_res = ep.resolve(strict=False)
                    _check_forbidden_path_parts_local(ep_res, context=what, label="walk-symlink-resolved")
                    if not ep_res.is_relative_to(root_res):
                        raise ValueError(f"{what}: symlink escapes release root {root_res}: {ep} -> {ep_res}")
                    if ep.is_file():
                        rel = ep.relative_to(root).as_posix()
                        if rel not in {"casmi-release.json", "dataset-metadata.json"}:
                            actual.add(rel)
                elif entry.is_dir(follow_symlinks=False):
                    stack.append(ep)
                elif entry.is_file(follow_symlinks=False):
                    rel = ep.relative_to(root).as_posix()
                    if rel not in {"casmi-release.json", "dataset-metadata.json"}:
                        actual.add(rel)
    return actual


def verify(root: Path, what: str = "release bundle", streamed: frozenset[str] = frozenset()) -> None:
    _assert_confined_path(root, allow_root=root, context=f"{what}:root")
    man_p = root / "casmi-release.json"
    _assert_confined_path(man_p, allow_root=root, context=f"{what}:casmi-release.json")
    expected_raw = json.loads(man_p.read_text())
    expected = expected_raw.get("files") if isinstance(expected_raw, dict) else None
    if not isinstance(expected, dict):
        raise ValueError(f"{what}: casmi-release.json has missing or invalid 'files' mapping")

    # Enforce forbidden-path, symlink, & root-confinement guards on EVERY manifest member BEFORE walk/stat/open!
    validated_members: dict[str, Path] = {}
    for name in expected:
        validated_members[name] = _assert_confined_manifest_member(root, name, what=what)

    actual = _walk_release_files(root, what=what)
    if actual != set(expected):
        raise ValueError(
            f"{what} mismatch: missing={sorted(set(expected) - actual)}, unexpected={sorted(actual - set(expected))}"
        )
    for name, receipt in expected.items():
        if name in streamed:
            continue
        dst_f = validated_members[name]
        if "bytes" in receipt and dst_f.stat().st_size != int(receipt["bytes"]):
            raise ValueError(f"{what}: size mismatch for {name}: got {dst_f.stat().st_size}, expected {receipt['bytes']}")
        with dst_f.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != str(receipt["sha256"]).lower():
                raise ValueError(f"{what}: SHA256 mismatch for {name}")


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def _load_release_contract(v8_root: Path | None = None):
    """Load the single shared `casmi.v8_unify.release_contract` module (works both pre-install on Kaggle and in repo)."""
    candidates: list[tuple[Path, Path | None]] = []
    if v8_root is not None:
        candidates.append((v8_root / "src/casmi/v8_unify/release_contract.py", v8_root))
    repo_root = Path(__file__).resolve().parents[2]
    repo_cand = repo_root / "src/casmi/v8_unify/release_contract.py"
    if all(c != repo_cand for c, _ in candidates):
        candidates.append((repo_cand, repo_root))
    for cand, root_guard in candidates:
        if root_guard is not None:
            _assert_confined_path(
                cand,
                allow_root=root_guard,
                context="load_release_contract",
                check_forbidden=True,
            )
        if cand.is_file():
            mod_name = "_casmi_v14_release_contract"
            spec = importlib.util.spec_from_file_location(mod_name, cand)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                prev_dwb = sys.dont_write_bytecode
                sys.dont_write_bytecode = True
                try:
                    spec.loader.exec_module(mod)
                finally:
                    sys.dont_write_bytecode = prev_dwb
                return mod
    import casmi.v8_unify.release_contract as mod

    return mod


def _load_v8_manifest_files(v8_root: Path, contract, *, context: str) -> dict[str, dict]:
    """Load and sanity-check `casmi-release.json` under `v8_root` BEFORE reading any header-derived relpath."""
    contract.assert_safe_staging_path(v8_root, context=f"{context}:release_root")
    manifest_p = v8_root / "casmi-release.json"
    contract.assert_safe_staging_path(manifest_p, allow_root=v8_root, context=f"{context}:casmi-release.json")
    if not manifest_p.is_file():
        raise FileNotFoundError(f"{context}: missing casmi-release.json under {v8_root}")
    data = json.loads(manifest_p.read_text(encoding="utf-8"))
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError(f"{context}: casmi-release.json has missing or empty 'files' mapping under {v8_root}")
    return files


def _validate_v8_header_relpaths(
    v8_root: Path,
    v8_header: dict,
    manifest_files: dict[str, dict],
    contract,
    *,
    context: str,
) -> dict[str, Path]:
    """Enforce root confinement, symlink guard, and manifest membership on EVERY header-derived relpath BEFORE open()."""
    validated: dict[str, Path] = {}

    bundle_rel = v8_header.get("bundle_relpath")
    if bundle_rel is None or bundle_rel == "":
        bundle_rel = "model_bundle.json"
    validated["bundle_relpath"] = contract.assert_confined_release_relpath(
        v8_root,
        bundle_rel,
        manifest_files=manifest_files,
        is_dir=False,
        context=f"{context}:bundle_relpath",
    )

    sf_rel = v8_header.get("slot_fill_weights_relpath")
    if sf_rel is not None and sf_rel != "":
        validated["slot_fill_weights_relpath"] = contract.assert_confined_release_relpath(
            v8_root,
            sf_rel,
            manifest_files=manifest_files,
            is_dir=False,
            context=f"{context}:slot_fill_weights_relpath",
        )

    for ckpt_k in V13_CHECKPOINT_KEYS:
        rel = v8_header.get(ckpt_k)
        if ckpt_k == "fwd45_relpath" and (rel is None or rel == ""):
            rel = "fwd45/ema_fixed.pt"
        if rel is not None and rel != "":
            validated[ckpt_k] = contract.assert_confined_release_relpath(
                v8_root,
                rel,
                manifest_files=manifest_files,
                is_dir=False,
                context=f"{context}:{ckpt_k}",
            )

    dir_map: dict[str, bool] = {hdr_k: is_dir for hdr_k, _flag, is_dir in V14_CLI_PATH_BINDINGS}
    for hdr_k, is_dir in dir_map.items():
        rel = v8_header.get(hdr_k)
        if rel is not None and rel != "":
            validated[hdr_k] = contract.assert_confined_release_relpath(
                v8_root,
                rel,
                manifest_files=manifest_files,
                is_dir=is_dir,
                context=f"{context}:{hdr_k}",
            )

    for hdr_k, rel in v8_header.items():
        if hdr_k in validated or not isinstance(hdr_k, str) or not hdr_k.endswith("_relpath"):
            continue
        if rel is not None and rel != "":
            validated[hdr_k] = contract.assert_confined_release_relpath(
                v8_root,
                rel,
                manifest_files=manifest_files,
                is_dir=None,
                context=f"{context}:{hdr_k}",
            )

    return validated


def validate_v14_release_bundle(
    v8_root: Path,
    v8_header: dict,
    *,
    v7_root: Path | None = None,
    verify_c1_payload_hashes: bool = True,
    context: str = "v14",
):
    """Single shared v14 bundle identity, confinement, C1 SpectrumStore, bank, & embargo JSON check
    used by commit-stub preflight, localize, AND rerun entry."""
    contract = _load_release_contract(v8_root)
    manifest_files = _load_v8_manifest_files(v8_root, contract, context=context)
    checked_paths = _validate_v8_header_relpaths(v8_root, v8_header, manifest_files, contract, context=context)

    bundle_p = checked_paths["bundle_relpath"]
    if not bundle_p.is_file():
        raise FileNotFoundError(f"{context}: missing model bundle {bundle_p}")
    bundle_bytes = bundle_p.read_bytes()
    bundle_text = bundle_bytes.decode("utf-8")
    if "pc_sid" in bundle_text.lower():
        raise ValueError(f"{context}: model_bundle.json references forbidden pc_sid token")
    bundle_raw = json.loads(bundle_text)
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()

    bundle_rel_norm = bundle_p.relative_to(v8_root).as_posix()
    man_bundle_entry = manifest_files.get(bundle_rel_norm)
    if (
        isinstance(man_bundle_entry, dict)
        and _is_hex64(man_bundle_entry.get("sha256"))
        and bundle_sha != str(man_bundle_entry["sha256"]).lower()
    ):
        raise ValueError(
            f"{context}: {bundle_rel_norm} SHA-256 {bundle_sha[:12]} != casmi-release.json "
            f"{str(man_bundle_entry['sha256'])[:12]}"
        )

    ident = contract.validate_v14_bundle_identity(
        bundle_raw=bundle_raw,
        v8_header=v8_header,
        bundle_sha256=bundle_sha,
        require_v14=True,
        context=context,
    )

    # Validate FormulaHead index directory using the exact same pair check as `formula_recall.load_formula_index`!
    any_p2_gen = any(bool(v8_header.get(k)) for k in V14_PASS2_GENERATOR_KEYS)
    if "fh_index_relpath" in checked_paths:
        contract.validate_formula_index_dir(checked_paths["fh_index_relpath"], context=f"{context}:fh_index_relpath")
    elif any_p2_gen and v7_root is not None:
        contract.validate_formula_index_dir(
            v7_root / V7_FH_INDEX_DIR_RELPATH,
            context=f"{context}:package-v7/{V7_FH_INDEX_DIR_RELPATH}",
        )

    # Validate pinned C1 corpus directory + SpectrumStore payload + structures.parquet SHA-256 content pin
    pinned_c1 = contract.resolve_pinned_c1_corpus_name(
        bundle_raw,
        c1_gate_exact_eligible=bool(v8_header.get("c1_gate_exact_eligible", False) or ident.c1_gate_exact_eligible),
    )
    pinned_c1_sha = (
        contract.resolve_pinned_c1_corpus_structures_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(
                v8_header.get("c1_gate_exact_eligible", False) or ident.c1_gate_exact_eligible
            ),
            pinned_corpus_name=pinned_c1,
            context=f"{context}:c1_corpus_relpath",
        )
        if pinned_c1 is not None
        else None
    )
    pinned_c1_meta_sha = (
        contract.resolve_pinned_c1_corpus_spectra_meta_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(
                v8_header.get("c1_gate_exact_eligible", False) or ident.c1_gate_exact_eligible
            ),
            pinned_corpus_name=pinned_c1,
            context=f"{context}:c1_corpus_relpath",
        )
        if pinned_c1 is not None
        else None
    )
    pinned_c1_store_sha = (
        contract.resolve_pinned_c1_corpus_spectra_store_sha256(
            bundle_raw,
            c1_gate_exact_eligible=bool(
                v8_header.get("c1_gate_exact_eligible", False) or ident.c1_gate_exact_eligible
            ),
            pinned_corpus_name=pinned_c1,
            context=f"{context}:c1_corpus_relpath",
        )
        if pinned_c1 is not None
        else None
    )
    if ident.c1_enabled and pinned_c1 is not None:
        if "c1_corpus_relpath" not in checked_paths:
            raise ValueError(
                f"{context}: v14 C1 gating requires explicit c1_corpus_relpath for pinned corpus {pinned_c1!r}"
            )
        c1_rel_norm = checked_paths["c1_corpus_relpath"].relative_to(v8_root).as_posix()
        contract.validate_c1_corpus_dir(
            checked_paths["c1_corpus_relpath"],
            expected_structures_sha256=pinned_c1_sha,
            expected_spectra_meta_sha256=pinned_c1_meta_sha,
            expected_spectra_store_sha256=pinned_c1_store_sha,
            pinned_corpus_name=pinned_c1,
            verify_payload_hashes=verify_c1_payload_hashes,
            release_manifest_files=manifest_files,
            corpus_relpath_prefix=c1_rel_norm,
            context=f"{context}:c1_corpus_relpath",
        )
    elif "c1_corpus_relpath" in checked_paths:
        c1_rel_norm = checked_paths["c1_corpus_relpath"].relative_to(v8_root).as_posix()
        contract.validate_c1_corpus_dir(
            checked_paths["c1_corpus_relpath"],
            verify_payload_hashes=verify_c1_payload_hashes,
            release_manifest_files=manifest_files,
            corpus_relpath_prefix=c1_rel_norm,
            context=f"{context}:c1_corpus_relpath",
        )

    # Validate exact runtime files of SpecGen v4 donor store & Modular NP donor bank when staged
    if "specgen_donor_store_relpath" in checked_paths:
        contract.validate_specgen_donor_store_dir(
            checked_paths["specgen_donor_store_relpath"],
            context=f"{context}:specgen_donor_store_relpath",
        )
    if "modular_np_bank_relpath" in checked_paths:
        contract.validate_modular_np_bank_dir(
            checked_paths["modular_np_bank_relpath"],
            context=f"{context}:modular_np_bank_relpath",
        )

    # Validate any staged embargo JSON files parse cleanly as valid JSON (fail closed on raw text / malformed JSON!)
    if "exclude_keys_global_relpath" in checked_paths:
        contract.validate_staged_exclude_keys_json(
            checked_paths["exclude_keys_global_relpath"],
            kind="global",
            context=f"{context}:exclude_keys_global_relpath",
        )
    if "per_qid_exclude_keys_relpath" in checked_paths:
        contract.validate_staged_exclude_keys_json(
            checked_paths["per_qid_exclude_keys_relpath"],
            kind="per_qid",
            context=f"{context}:per_qid_exclude_keys_relpath",
        )

    return ident, bundle_raw


def _parse_rerun_flag() -> bool:
    """Strictly parse `KAGGLE_IS_COMPETITION_RERUN`: `'1'`/`'true'`/`'yes'` (case-insensitive) -> True,
    unset/empty -> False, ambiguous (`'0'`, `'false'`, `'no'`, etc.) -> raise."""
    raw = os.environ.get(RERUN)
    if raw is None or raw == "":
        return False
    low = raw.strip().lower()
    if low in {"1", "true", "yes"}:
        return True
    raise ValueError(
        f"commit_stub: ambiguous {RERUN}={raw!r} (expected unset/empty for commit or '1'/'true'/'yes' for scoring rerun); "
        "failing fast to protect weekly GPU quota"
    )


def _parse_commit_stub_required_flag() -> bool:
    """Resolve whether non-rerun billed commits must fail-closed into commit-stub mode."""
    raw = os.environ.get(COMMIT_STUB_REQUIRED_ENV)
    if raw is None or raw == "":
        return bool(DEFAULT_COMMIT_STUB_ONLY)
    low = raw.strip().lower()
    if low in {"1", "true", "yes"}:
        return True
    if low in {"0", "false", "no"}:
        return False
    raise ValueError(
        f"commit_stub: ambiguous {COMMIT_STUB_REQUIRED_ENV}={raw!r} (expected '1'/'0' or unset); "
        "failing fast to protect weekly GPU quota"
    )


class CommitStubTimeout(BaseException):
    """Dedicated non-OSError/non-Exception alarm so discovery `except OSError:` can never swallow SIGALRM."""


@contextlib.contextmanager
def _stub_deadline(seconds: int = COMMIT_STUB_DEADLINE_S):
    """Enforce a hard SIGALRM wall-clock bound (default 60s) on stub discovery & preflight."""
    use_alarm = (
        seconds > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if not use_alarm:
        yield
        return

    def _on_timeout(_signum, _frame):
        raise CommitStubTimeout(f"commit_stub exceeded hard {seconds}s quota-protection deadline")

    prev_handler = signal.signal(signal.SIGALRM, _on_timeout)
    prev_alarm = signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)
        if prev_alarm > 0:
            signal.alarm(prev_alarm)


def _resolve_slot_fill_weights_path(
    v8_header: dict,
    v8_root: Path,
    *,
    writer_root: Path | None = None,
) -> Path:
    """Shared `slot_fill.json` resolver used identically by commit-stub preflight AND live Stage-B."""
    _assert_confined_path(v8_root, allow_root=v8_root, context="slot_fill_weights:v8_root", check_forbidden=True)
    candidates: list[tuple[Path, Path]] = []
    sf_rel = v8_header.get("slot_fill_weights_relpath")
    if sf_rel is not None and sf_rel != "":
        contract = _load_release_contract(v8_root)
        manifest_files = _load_v8_manifest_files(v8_root, contract, context="slot_fill_weights")
        candidates.append(
            (
                contract.assert_confined_release_relpath(
                    v8_root,
                    sf_rel,
                    manifest_files=manifest_files,
                    is_dir=False,
                    context="slot_fill_weights_relpath",
                ),
                v8_root,
            )
        )
    v8_default = v8_root / "slot_fill.json"
    if all(p != v8_default for p, _ in candidates):
        candidates.append((v8_default, v8_root))
    if writer_root is not None:
        _assert_confined_path(writer_root, allow_root=writer_root, context="slot_fill_weights:writer_root", check_forbidden=True)
        candidates.append((writer_root / "slot_fill.json", writer_root))
    for cand_p, cand_root in candidates:
        if os.path.islink(cand_p) or cand_p.exists():
            _assert_confined_path(cand_p, allow_root=cand_root, context="slot_fill_weights", check_forbidden=True)
        if cand_p.is_file():
            return cand_p
    raise FileNotFoundError(f"v13-v8contract requires slot_fill.json; checked {[str(p) for p, _ in candidates]}")


def build_stage_b_artifact_manifest(
    v8_header: dict,
    *,
    v7_manifest: dict[str, dict] | None = None,
) -> dict[str, object]:
    """Single source-of-truth checksummed artifact manifest driving preflight, localization, and Stage-B CLI.

    Guarantees that EVERY path verified in preflight is localized into `TREE/input/*` (with SHA-256 check)
    and passed identically to `run_v8_stage.py`, making it impossible for FormulaHead or any donor store/index
    to pass preflight and then crash the live rerun due to omitted localization.
    """
    any_p2_gen = any(bool(v8_header.get(k)) for k in V14_PASS2_GENERATOR_KEYS)
    v7_files: list[str] = list(V7_NEEDED)
    cli_bindings: list[dict[str, object]] = []
    v8_entries: list[dict[str, object]] = []

    bundle_rel = str(v8_header.get("bundle_relpath") or "model_bundle.json")
    fwd45_rel = str(v8_header.get("fwd45_relpath") or "fwd45/ema_fixed.pt")
    v8_entries.append({"role": "bundle_relpath", "relpath": bundle_rel, "is_dir": False, "cli_flag": "--bundle-json", "required_subfiles": ()})
    v8_entries.append({"role": "fwd45_relpath", "relpath": fwd45_rel, "is_dir": False, "cli_flag": "--fwd45-ckpt", "required_subfiles": ()})
    cli_bindings.append({"cli_flag": "--bundle-json", "bundle": "v8", "relpath": bundle_rel, "is_dir": False})
    cli_bindings.append({"cli_flag": "--fwd45-ckpt", "bundle": "v8", "relpath": fwd45_rel, "is_dir": False})

    for hdr_k, cli_flag in (
        ("fwd5_relpath", "--fwd5-ckpt"),
        ("fwd6_relpath", "--fwd6-ckpt"),
        ("e2e_v2_relpath", "--e2e-v2-ckpt"),
        ("tc_v3_relpath", "--tc-v3-ckpt"),
        ("c1_relpath", "--c1-ckpt"),
    ):
        rel = v8_header.get(hdr_k)
        if rel:
            rel_s = str(rel)
            v8_entries.append({"role": hdr_k, "relpath": rel_s, "is_dir": False, "cli_flag": cli_flag, "required_subfiles": ()})
            cli_bindings.append({"cli_flag": cli_flag, "bundle": "v8", "relpath": rel_s, "is_dir": False})

    for hdr_k, cli_flag, is_dir in V14_CLI_PATH_BINDINGS:
        rel = v8_header.get(hdr_k)
        if not rel:
            continue
        rel_s = str(rel)
        req_sub: tuple[str, ...] = ()
        if hdr_k == "distill_se3_cache_relpath":
            req_sub = DISTILL_CACHE_REQUIRED_FILES
        elif hdr_k == "specembed_v3_cache_relpath":
            req_sub = SPECEMBED_CACHE_REQUIRED_FILES
        v8_entries.append({"role": hdr_k, "relpath": rel_s, "is_dir": is_dir, "cli_flag": cli_flag, "required_subfiles": req_sub})
        cli_bindings.append({"cli_flag": cli_flag, "bundle": "v8", "relpath": rel_s, "is_dir": is_dir})

    # Blind FormulaHead paths when any Pass-2 generator is configured: either in v8-release OR localized from package-v7!
    if any_p2_gen:
        if not v8_header.get("fh_writer_relpath"):
            if V7_FH_WRITER_RELPATH not in v7_files:
                v7_files.append(V7_FH_WRITER_RELPATH)
            cli_bindings.append({"cli_flag": "--fh-writer-ckpt", "bundle": "v7", "relpath": V7_FH_WRITER_RELPATH, "is_dir": False})
        if not v8_header.get("fh_index_relpath"):
            if isinstance(v7_manifest, dict):
                prefix = f"{V7_FH_INDEX_DIR_RELPATH}/"
                for m_rel in sorted(v7_manifest.keys()):
                    if isinstance(m_rel, str) and m_rel.startswith(prefix) and m_rel not in V7_FH_INDEX_ALLOWLIST:
                        raise ValueError(
                            f"package-v7 manifest contains non-allowlisted FormulaHead path: {m_rel!r}"
                        )
                selected_fh: list[str] = []
                for mass_f, form_f in (
                    ("formula/index/group_mass.npy", "formula/index/group_formula.npy"),
                    ("formula/index/f_mass.npy", "formula/index/f_formula.npy"),
                ):
                    if mass_f in v7_manifest and form_f in v7_manifest:
                        selected_fh.extend([mass_f, form_f])
                if "formula/index/meta.json" in v7_manifest:
                    selected_fh.append("formula/index/meta.json")
                if not selected_fh:
                    selected_fh = list(V7_FH_INDEX_FILES)
            else:
                selected_fh = list(V7_FH_INDEX_FILES)
            for f_rel in selected_fh:
                if f_rel not in v7_files:
                    v7_files.append(f_rel)
            cli_bindings.append({"cli_flag": "--fh-index-dir", "bundle": "v7", "relpath": V7_FH_INDEX_DIR_RELPATH, "is_dir": True})

    return {
        "any_p2_gen": any_p2_gen,
        "v7_files": tuple(v7_files),
        "v8_entries": v8_entries,
        "cli_bindings": cli_bindings,
    }


def _assert_confined_v7_relpath(
    root: Path,
    rel: object,
    *,
    context: str,
    contract=None,
) -> Path:
    """Validate a `package-v7` relative path against exact allowlist & root confinement BEFORE stat/open/copy."""
    if not isinstance(rel, str) or not rel.strip() or "\x00" in rel:
        raise ValueError(f"{context}: invalid package-v7 relative path {rel!r}")
    rel_p = Path(rel)
    if rel_p.is_absolute() or rel.startswith(("/", "\\")) or ".." in rel_p.parts:
        raise ValueError(f"{context}: unsafe package-v7 relative path escapes root {root}: {rel!r}")
    rel_norm = rel_p.as_posix()
    if rel_norm not in V7_ALLOWED_RELPATHS:
        raise ValueError(f"{context}: package-v7 path {rel_norm!r} is outside explicit FormulaHead/v7 allowlist")
    target = Path(root) / rel_norm
    _assert_confined_path(
        target,
        allow_root=Path(root),
        allowlist=V7_ALLOWED_RELPATHS,
        context=f"{context}:{rel_norm}",
        contract=contract,
    )
    return target


def _verify_v7_manifest_files(
    v7_root: Path,
    v7_manifest: dict[str, dict],
    v7_files: tuple[str, ...],
    *,
    full_hash: bool,
    context: str,
    contract=None,
) -> list[str]:
    """Verify every required `package-v7` file against `casmi-c3-v7.json` (confinement, allowlist, bytes, SHA-256)."""
    if contract is None:
        try:
            contract = _load_release_contract()
        except Exception:
            contract = None
    _assert_confined_path(v7_root, allow_root=v7_root, context=f"{context}:v7_root", contract=contract)

    checked_paths: list[tuple[str, Path]] = []
    for rel in v7_files:
        fp = _assert_confined_v7_relpath(v7_root, rel, context=f"{context}:v7", contract=contract)
        checked_paths.append((str(rel), fp))

    missing = [rel for rel, fp in checked_paths if not fp.is_file()]
    if missing:
        raise FileNotFoundError(f"{context}: package-v7 missing required file(s): {missing}")
    bad: list[str] = []
    for rel, fp in checked_paths:
        entry = v7_manifest.get(rel)
        if not isinstance(entry, dict) or "bytes" not in entry or not _is_hex64(entry.get("sha256")):
            bad.append(f"{rel} (missing bytes/sha256 in {V7_PACKAGE})")
            continue
        obs_sz = fp.stat().st_size
        exp_sz = int(entry["bytes"])
        if obs_sz != exp_sz:
            bad.append(f"{rel} (got {obs_sz}, expected {exp_sz})")
        elif full_hash or obs_sz <= STUB_SMALL_HASH_MAX_BYTES:
            with fp.open("rb") as fh:
                if hashlib.file_digest(fh, "sha256").hexdigest() != str(entry["sha256"]).lower():
                    bad.append(f"{rel} (sha256 mismatch)")
    if bad:
        raise ValueError(f"{context}: package-v7 integrity check failed: {bad[:5]}")
    return list(v7_files)


def _verify_v8_artifact_entries(
    v8_root: Path,
    v8_header: dict,
    manifest: dict[str, object],
    *,
    is_v13_bundle: bool,
    context: str,
) -> dict[str, int]:
    """Verify every required v8/v14 artifact entry + companion dependency contract against `v8_root`."""
    req_ckpt_keys = V13_CHECKPOINT_KEYS if is_v13_bundle else ("fwd45_relpath",)
    checked_ckpts: dict[str, int] = {}
    missing_items: list[str] = []

    for k in V13_CHECKPOINT_KEYS:
        rel = v8_header.get(k)
        if k == "fwd45_relpath" and not rel:
            rel = "fwd45/ema_fixed.pt"
        if not rel:
            if k in req_ckpt_keys:
                missing_items.append(f"{k} (unset in {V8_RELEASE})")
            continue
        p = _assert_confined_manifest_member(v8_root, rel, what=f"{context}:{k}")
        if not p.is_file() or p.stat().st_size <= 0:
            missing_items.append(f"{k}={rel}")
        else:
            checked_ckpts[str(rel)] = p.stat().st_size

    contract = _load_release_contract(v8_root)
    for entry in manifest["v8_entries"]:  # type: ignore[union-attr]
        role = str(entry["role"])
        rel = str(entry["relpath"])
        is_dir = bool(entry["is_dir"])
        req_sub = tuple(entry.get("required_subfiles", ()))
        p = _assert_confined_manifest_member(v8_root, rel, what=f"{context}:{role}")
        if is_dir:
            if not p.is_dir():
                missing_items.append(f"{role}={rel} (missing dir)")
                continue
            if role == "fh_index_relpath":
                try:
                    contract.validate_formula_index_dir(p, context=f"{context}:fh_index_relpath")
                except FileNotFoundError as exc:
                    missing_items.append(str(exc))
            elif role == "c1_corpus_relpath":
                try:
                    contract.validate_c1_corpus_dir(p, context=f"{context}:{role}")
                except FileNotFoundError as exc:
                    missing_items.append(str(exc))
            elif role == "specgen_donor_store_relpath":
                try:
                    contract.validate_specgen_donor_store_dir(p, context=f"{context}:{role}")
                except FileNotFoundError as exc:
                    missing_items.append(str(exc))
            elif role == "modular_np_bank_relpath":
                try:
                    contract.validate_modular_np_bank_dir(p, context=f"{context}:{role}")
                except FileNotFoundError as exc:
                    missing_items.append(str(exc))
            elif role == "data_root_relpath":
                for sub in contract.DATA_ROOT_REQUIRED_RELPATHS:
                    sp = p / sub
                    if not sp.is_file() or sp.stat().st_size <= 0:
                        missing_items.append(f"{role}/{sub} (missing required allowlisted runtime file)")
            for sub in req_sub:
                sp = p / sub
                if not sp.is_file() or sp.stat().st_size <= 0:
                    missing_items.append(f"{role}/{sub} (missing required store file)")
        else:
            if not p.is_file() or p.stat().st_size <= 0:
                missing_items.append(f"{role}={rel}")
            elif role in V14_OPTIONAL_CHECKPOINT_KEYS:
                checked_ckpts[rel] = p.stat().st_size

    def _has_dep(dep_k: str) -> bool:
        dep_rel = v8_header.get(dep_k)
        if not dep_rel:
            return False
        dep_p = _assert_confined_manifest_member(v8_root, dep_rel, what=f"{context}:pass2_dep:{dep_k}")
        return dep_p.exists()

    if v8_header.get("distill_se3_cache_relpath"):
        for dep_k in ("specembed_v3_relpath", "specembed_v3_cache_relpath", "lib_open_structures_relpath"):
            if not _has_dep(dep_k):
                missing_items.append(f"pass2_dep:{dep_k}={v8_header.get(dep_k)}")
    if v8_header.get("specembed_v3_cache_relpath"):
        for dep_k in ("specembed_v3_relpath", "lib_open_structures_relpath"):
            if not _has_dep(dep_k):
                missing_items.append(f"pass2_dep:{dep_k}={v8_header.get(dep_k)}")
    if v8_header.get("isorefine_v2_relpath") or v8_header.get("specgen_v4_relpath"):
        for dep_k in ("specembed_v2_relpath", "specuni_trunk_relpath", "specgen_donor_store_relpath"):
            if not _has_dep(dep_k):
                missing_items.append(f"pass2_dep:{dep_k}={v8_header.get(dep_k)}")
    if v8_header.get("modular_np_relpath"):
        for dep_k in ("modular_np_bank_relpath", "data_root_relpath"):
            if not _has_dep(dep_k):
                missing_items.append(f"pass2_dep:{dep_k}={v8_header.get(dep_k)}")

    if missing_items:
        raise FileNotFoundError(
            f"{context}: missing required artifact(s) for release bundle: {missing_items}"
        )
    return checked_ckpts


def _build_v8_stage_cmd(
    *,
    v8_local: Path,
    v8_header: dict,
    pkg_local: Path,
    writer_work: Path,
    tree_dir: Path,
    slot_fill_weights: Path,
    sample: Path,
    v8_work: Path,
    workers: int,
    artifact_manifest: dict[str, object] | None = None,
) -> list[str]:
    """Build the exact CLI invocation for `scripts/v8_release/run_v8_stage.py` from ONE shared artifact manifest."""
    manifest = artifact_manifest if artifact_manifest is not None else build_stage_b_artifact_manifest(v8_header)
    cmd = [
        sys.executable,
        "-B",
        str(v8_local / "scripts/v8_release/run_v8_stage.py"),
        "--writer-work", str(writer_work),
        "--test-dir", str(tree_dir / "data/test"),
        "--corpus-dir", str(tree_dir / "data/corpus"),
        "--package-v7", str(pkg_local),
        "--slot-fill-weights", str(slot_fill_weights),
        "--sample", str(sample),
        "--work", str(v8_work),
        "--workers", str(workers),
        "--top-k", str(v8_header.get("top_k", 64)),
        "--e2e-max-candidates", str(v8_header.get("e2e_max_candidates", 96)),
        "--e2e-anchor", str(v8_header.get("e2e_anchor", 16)),
        "--max-scans", str(v8_header.get("max_scans", 16)),
        "--e2e-tta-mode", str(v8_header.get("e2e_tta_mode", "fast_v1")),
    ]
    if bool(v8_header.get("no_fwd40", False)):
        cmd.append("--no-fwd40")
    if bool(v8_header.get("fwd5_latent_ce", False)):
        cmd.append("--fwd5-latent-ce")
    if v8_header.get("e2e_v2_relpath"):
        cmd.extend(["--e2e-v2-tta-mode", str(v8_header.get("e2e_v2_tta_mode") or "fast_v2_step_e3_nan")])
    if bool(v8_header.get("c1_gate_exact_eligible", False)):
        cmd.append("--c1-gate-exact-eligible")
    for binding in manifest["cli_bindings"]:  # type: ignore[union-attr]
        base = v8_local if binding["bundle"] == "v8" else pkg_local
        cmd.extend([str(binding["cli_flag"]), str(base / str(binding["relpath"]))])
    return cmd


def _build_staged_stage_parser(stage_source: str) -> argparse.ArgumentParser:
    """Extract and execute ONLY the stdlib `argparse.ArgumentParser` builder from staged `run_v8_stage.py`."""
    tree = ast.parse(stage_source, filename="run_v8_stage.py")
    build_parser_def: ast.FunctionDef | None = None
    main_def: ast.FunctionDef | None = None
    const_stmts: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name == "build_parser":
                build_parser_def = node
            elif node.name == "main":
                main_def = node
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, (ast.Constant, ast.Tuple, ast.List))
        ):
            const_stmts.append(node)

    ns: dict[str, object] = {
        "__builtins__": __builtins__,
        "__doc__": ast.get_docstring(tree) or "",
        "argparse": argparse,
        "Path": Path,
    }
    if build_parser_def is not None:
        mod = ast.Module(body=[*const_stmts, build_parser_def], type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, "run_v8_stage.py", "exec"), ns)  # noqa: S102 - isolated stdlib-only AST slice
        parser = ns["build_parser"]()  # type: ignore[operator]
        if not isinstance(parser, argparse.ArgumentParser):
            raise ValueError("commit_stub preflight: staged run_v8_stage.py build_parser() did not return ArgumentParser")
        return parser

    if main_def is not None:
        parser_var: str | None = None
        parser_stmts: list[ast.stmt] = []
        for stmt in main_def.body:
            if (
                parser_var is None
                and isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and stmt.value.func.attr == "ArgumentParser"
            ):
                parser_var = stmt.targets[0].id
                parser_stmts.append(stmt)
            elif (
                parser_var is not None
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Call)
                and isinstance(stmt.value.func, ast.Attribute)
                and isinstance(stmt.value.func.value, ast.Name)
                and stmt.value.func.value.id == parser_var
                and stmt.value.func.attr == "add_argument"
            ):
                parser_stmts.append(stmt)
        if parser_var is not None and parser_stmts:
            mod = ast.Module(body=[*const_stmts, *parser_stmts], type_ignores=[])
            ast.fix_missing_locations(mod)
            exec(compile(mod, "run_v8_stage.py", "exec"), ns)  # noqa: S102 - isolated stdlib-only AST slice
            parser = ns[parser_var]
            if isinstance(parser, argparse.ArgumentParser):
                return parser

    raise ValueError(
        "commit_stub preflight: staged run_v8_stage.py defines neither build_parser() nor argparse.ArgumentParser"
    )


def _verify_stage_cli_compat(cmd: list[str], stage_source: str) -> list[str]:
    """Validate full launcher argv (flags, choices, types, required args) against staged `run_v8_stage.py` argparse."""
    parser = _build_staged_stage_parser(stage_source)
    script_idx = next(
        (i for i, tok in enumerate(cmd) if isinstance(tok, str) and tok.endswith("run_v8_stage.py")),
        -1,
    )
    argv = [str(tok) for tok in (cmd[script_idx + 1 :] if script_idx >= 0 else cmd)]

    def _raise_cli_error(message: str) -> None:
        if "unrecognized arguments" in message:
            raise ValueError(
                "commit_stub preflight: launcher passes unsupported CLI flag(s) to staged run_v8_stage.py: "
                f"{message}"
            )
        raise ValueError(
            f"commit_stub preflight: staged run_v8_stage.py argparse rejected launcher CLI argv: {message}"
        )

    parser.error = _raise_cli_error  # type: ignore[method-assign]
    try:
        parser.parse_args(argv)
    except SystemExit as exc:
        raise ValueError(
            f"commit_stub preflight: staged run_v8_stage.py argparse exited unexpectedly (code={exc.code!r})"
        ) from exc
    return sorted({tok for tok in argv if tok.startswith("--")})


def check_commit_stub_locks(
    v8_header: dict | None,
    raw_test: Path,
    raw_sample: Path,
    *,
    check: Path | None,
    probe: object,
    token: Path | None,
    stub_required: bool = False,
) -> tuple[bool, dict[str, str]]:
    """Evaluate all safety locks for Kaggle Commit Stub mode with FAIL-CLOSED weekly GPU quota protection."""
    spec = (v8_header or {}).get("commit_stub")
    explicitly_disabled = spec is None or (isinstance(spec, dict) and spec.get("enabled") is False)
    if explicitly_disabled and not stub_required:
        return False, {}

    if _parse_rerun_flag():
        stamp(f"commit_stub: scoring rerun ({RERUN}={os.environ.get(RERUN)!r}) — running full pipeline")
        return False, {}

    # Guaranteed billed non-rerun commit with stub intent: NEVER fall through to full run!
    if v8_header is None:
        raise FileNotFoundError(
            "commit_stub FAIL-FAST (quota guard): v8/v13 release header is missing on a stub-intended commit"
        )
    if not isinstance(spec, dict) or spec.get("enabled") is not True:
        raise ValueError(
            f"commit_stub FAIL-FAST (quota guard): malformed or disabled commit_stub header {spec!r} on billed commit"
        )
    exp_test_sha = str(spec.get("test_sha256", "")).lower()
    exp_sample_sha = str(spec.get("sample_sha256", "")).lower()
    if (
        not _is_hex64(exp_test_sha)
        or not _is_hex64(exp_sample_sha)
        or exp_test_sha != VISIBLE_TEST_SHA256
        or exp_sample_sha != VISIBLE_SAMPLE_SHA256
    ):
        raise ValueError(
            "commit_stub FAIL-FAST (quota guard): commit_stub hashes do not match canonical visible pins "
            f"(got test={exp_test_sha[:12]}, sample={exp_sample_sha[:12]}; "
            f"expected test={VISIBLE_TEST_SHA256[:12]}, sample={VISIBLE_SAMPLE_SHA256[:12]})"
        )
    if check is not None or probe is not None or token is not None:
        raise ValueError(
            "commit_stub FAIL-FAST (quota guard): cannot combine commit_stub with check/probe/token mode on billed commit"
        )
    _assert_confined_discovered_marker(raw_test, allow_root=raw_test.parent, context="commit_stub:raw_test")
    _assert_confined_discovered_marker(raw_sample, allow_root=raw_sample.parent, context="commit_stub:raw_sample")
    if not raw_test.is_file() or not raw_sample.is_file():
        raise FileNotFoundError(
            f"commit_stub FAIL-FAST (quota guard): raw test/sample missing "
            f"(test={raw_test.is_file()}, sample={raw_sample.is_file()})"
        )

    obs_test_sz = raw_test.stat().st_size
    obs_sample_sz = raw_sample.stat().st_size
    if obs_test_sz != VISIBLE_TEST_BYTES or obs_sample_sz != VISIBLE_SAMPLE_BYTES:
        raise ValueError(
            "commit_stub FAIL-FAST (quota guard): test/sample byte size differs from pinned visible placeholder "
            f"(test={obs_test_sz} vs {VISIBLE_TEST_BYTES}, sample={obs_sample_sz} vs {VISIBLE_SAMPLE_BYTES}); "
            "refusing to burn commit GPU quota on full run"
        )

    with raw_test.open("rb") as fh:
        obs_test_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    with raw_sample.open("rb") as fh:
        obs_sample_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    if obs_test_sha != exp_test_sha or obs_sample_sha != exp_sample_sha:
        raise ValueError(
            "commit_stub FAIL-FAST (quota guard): test/sample SHA-256 differs from pinned visible placeholder "
            f"(test={obs_test_sha[:12]} vs {exp_test_sha[:12]}, "
            f"sample={obs_sample_sha[:12]} vs {exp_sample_sha[:12]}); "
            "refusing to burn commit GPU quota on full run"
        )
    stamp(
        "commit_stub: ACTIVATED (all locks passed: billed non-rerun commit, normal mode, "
        f"test={obs_test_sha[:12]} ({obs_test_sz}B) & sample={obs_sample_sha[:12]} ({obs_sample_sz}B) "
        "match canonical visible placeholder) — running <60s preflight & skipping full inference"
    )
    return True, {"test_sha256": obs_test_sha, "sample_sha256": obs_sample_sha}


def _should_stub_hash_file(rel: str, obs_sz: int, max_hash_bytes: int) -> bool:
    """Hash high-leverage control/config/entrypoint files during `<60s` commit-stub preflight."""
    if obs_sz > max_hash_bytes:
        return False
    return (
        rel
        in {
            V8_RELEASE,
            "model_bundle.json",
            "slot_fill.json",
            "casmi-writer.json",
            "w1.py",
            "scripts/v8_release/run_v8_stage.py",
            "scripts/v8_release/serve_v8_on_v7fix.py",
        }
        or rel.startswith("configs/")
        or rel.startswith("exclusions/")
        or rel.endswith("/polarity_manifest.json")
        or rel.endswith("/meta.json")
    )


def _stat_verify_manifest(root: Path, what: str, *, max_hash_bytes: int = STUB_SMALL_HASH_MAX_BYTES) -> int:
    """Verify exact manifest membership, forbidden-path & confinement guards, byte sizes, SHA-256 metadata, and control/entrypoint digests."""
    ctx = f"commit_stub preflight: {what}"
    _assert_confined_path(root, allow_root=root, context=f"{ctx}:root")
    manifest_p = root / "casmi-release.json"
    _assert_confined_path(manifest_p, allow_root=root, context=f"{ctx}:casmi-release.json")
    if not manifest_p.is_file():
        raise FileNotFoundError(f"commit_stub preflight: {what} missing casmi-release.json under {root}")
    data = json.loads(manifest_p.read_text())
    files = data.get("files") if isinstance(data, dict) else None
    if not isinstance(files, dict) or not files:
        raise ValueError(f"commit_stub preflight: {what} casmi-release.json has missing or empty 'files' mapping")

    # Enforce forbidden-path, symlink, & root-confinement guards on EVERY manifest member BEFORE walk/stat/open!
    validated_members: dict[str, Path] = {}
    for rel in files:
        validated_members[rel] = _assert_confined_manifest_member(root, rel, what=ctx)

    actual = _walk_release_files(root, what=ctx)
    expected_keys = set(files.keys())
    missing = sorted(expected_keys - actual)
    unexpected = sorted(actual - expected_keys)
    size_bad: list[str] = []
    sha_bad: list[str] = []
    for rel, entry in files.items():
        if rel in missing:
            continue
        fp = validated_members[rel]
        if not isinstance(entry, dict) or "bytes" not in entry or not _is_hex64(entry.get("sha256")):
            size_bad.append(f"{rel} (missing bytes/sha256 metadata)")
            continue
        obs_sz = fp.stat().st_size
        exp_sz = int(entry["bytes"])
        if obs_sz != exp_sz:
            size_bad.append(f"{rel} (got {obs_sz}, expected {exp_sz})")
            continue
        if _should_stub_hash_file(rel, obs_sz, max_hash_bytes):
            with fp.open("rb") as fh:
                obs_sha = hashlib.file_digest(fh, "sha256").hexdigest()
            if obs_sha != str(entry["sha256"]).lower():
                sha_bad.append(f"{rel} (got {obs_sha[:12]}, expected {str(entry['sha256'])[:12]})")
    if missing or unexpected or size_bad or sha_bad:
        raise ValueError(
            f"commit_stub preflight: {what} manifest verification failed "
            f"(missing={missing[:5]}, unexpected={unexpected[:5]}, size_mismatch={size_bad[:5]}, sha_mismatch={sha_bad[:5]})"
        )
    return len(files)


def _probe_cuda_preflight(timeout_s: float = 10.0) -> dict:
    """Fast timed `nvidia-smi` GPU probe (avoids slow `import torch` under 60s bound)."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        return {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": [], "error": "nvidia-smi not found"}
    except subprocess.TimeoutExpired:
        return {"probe": "nvidia-smi", "available": False, "device_count": 0, "devices": [], "error": f"timeout>{timeout_s}s"}
    if proc.returncode != 0:
        return {
            "probe": "nvidia-smi",
            "available": False,
            "device_count": 0,
            "devices": [],
            "error": (proc.stderr or proc.stdout).strip()[:200],
        }
    devices: list[dict[str, object]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            idx = int(parts[0])
            mem_mib = float(parts[2])
        except ValueError:
            continue
        devices.append({"index": idx, "name": parts[1], "vram_gib": round(mem_mib / 1024.0, 2)})
    return {
        "probe": "nvidia-smi",
        "available": len(devices) > 0,
        "device_count": len(devices),
        "devices": devices,
    }


def _read_csv_header_and_ids(csv_path: Path, *, allow_root: Path | None = None) -> tuple[list[str], list[str]]:
    _assert_confined_path(
        csv_path,
        allow_root=allow_root if allow_root is not None else csv_path.parent,
        context="read_csv_header_and_ids",
        check_forbidden=True,
    )
    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        hdr = next(reader, None)
        if hdr is None:
            raise ValueError(f"commit_stub preflight: empty CSV file {csv_path}")
        ids = [row[0] for row in reader if row]
    return hdr, ids


def inverse_catalogue_env(header: dict, overlay: Path, assets: Path) -> dict[str, str]:
    if (pin := header.get("inverse_catalogue_sha256")) is None:
        return {}
    _assert_confined_path(overlay, allow_root=overlay, context="inverse_catalogue_env:overlay", check_forbidden=True)
    _assert_confined_path(assets, allow_root=assets, context="inverse_catalogue_env:assets", check_forbidden=True)
    marker = find(CATALOGUE_MANIFEST)
    assert marker is not None
    _assert_confined_discovered_marker(marker, allow_root=marker.parent, context="inverse_catalogue_env:marker")
    raw = marker.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("inverse catalogue manifest does not match the W1 overlay pin")
    db = ISOMERS_EXPECTED_DATABASE
    overlay_db = overlay / db
    _assert_confined_path(overlay_db, allow_root=overlay, context="inverse_catalogue_env:overlay_db", check_forbidden=True)
    if overlay_db.is_file():
        bundle = overlay
    else:
        assets_db = assets / db
        _assert_confined_path(assets_db, allow_root=assets, context="inverse_catalogue_env:assets_db", check_forbidden=True)
        bundle = assets
    manifest_p = bundle / "casmi-release.json"
    _assert_confined_path(
        manifest_p,
        allow_root=bundle,
        context="inverse_catalogue_env:casmi-release.json",
        check_forbidden=True,
    )
    receipt = json.loads(manifest_p.read_text())["files"][db]
    if json.loads(raw)["catalogue_sha256"] != receipt["sha256"]:
        raise ValueError("inverse catalogue manifest belongs to another W1 database")
    return {"CASMI_INVERSE_CATALOGUE": str(marker.parent), "CASMI_INVERSE_CATALOGUE_SHA256": pin}


def run_commit_stub_preflight(
    *,
    raw_test: Path,
    raw_sample: Path,
    raw_assets: Path,
    raw_overlay: Path,
    raw_writer: Path,
    raw_v8: Path | None,
    v8_header: dict | None,
    v7_marker: Path | None,
    runtime_marker: Path | None,
    isomers_marker: Path | None = None,
    check: Path | None = None,
    probe: object = None,
    token: Path | None = None,
    out_dir: Path | None = None,
    stub_required: bool = False,
) -> dict | None:
    """Run the fast `<60s` Kaggle Commit Stub + Preflight Suite when stub locks hold."""
    ok, digests = check_commit_stub_locks(
        v8_header,
        raw_test,
        raw_sample,
        check=check,
        probe=probe,
        token=token,
        stub_required=stub_required,
    )
    if not ok:
        return None

    t0 = time.monotonic()
    if raw_v8 is None or v8_header is None:
        raise FileNotFoundError("commit_stub preflight: v8/v13 release bundle or header is missing")

    # 1. Verify required attached bundles + source trees + offline wheels + runtime + package-v7
    bundles_checked: dict[str, bool] = {}
    for name, root, marker_name in (
        ("assets", raw_assets, "casmi-assets.json"),
        ("overlay", raw_overlay, "casmi-overlay.json"),
        ("writer", raw_writer, "casmi-writer.json"),
        ("v8-release", raw_v8, V8_RELEASE),
    ):
        _assert_confined_discovered_marker(root / marker_name, allow_root=root, context=f"commit_stub:{name}:{marker_name}")
        rel_man = root / "casmi-release.json"
        if os.path.islink(rel_man) or rel_man.exists():
            _assert_confined_path(
                rel_man,
                allow_root=root,
                context=f"commit_stub:{name}:casmi-release.json",
                check_forbidden=True,
            )
        if not root.is_dir() or not (root / marker_name).is_file():
            raise FileNotFoundError(
                f"commit_stub preflight: required attached bundle {name!r} missing {marker_name} under {root}"
            )
        bundles_checked[name] = True

    for src_name, src_root, src_dir in (
        ("overlay/src", raw_overlay, raw_overlay / "src"),
        ("writer/src", raw_writer, raw_writer / "src"),
        ("v8-release/src", raw_v8, raw_v8 / "src"),
    ):
        _assert_confined_path(src_dir, allow_root=src_root, context=f"commit_stub:{src_name}")
        if not src_dir.is_dir():
            raise FileNotFoundError(f"commit_stub preflight: missing required source tree {src_name} at {src_dir}")
    _assert_confined_path(raw_assets / "wheels", allow_root=raw_assets, context="commit_stub:assets/wheels")
    if not any((raw_assets / "wheels").glob("*.whl")):
        raise FileNotFoundError(f"commit_stub preflight: missing offline wheels under {raw_assets / 'wheels'}")

    if runtime_marker is None or not runtime_marker.is_file():
        raise FileNotFoundError(f"commit_stub preflight: required torch runtime bundle ({RUNTIME}) is not attached")
    rt_root = runtime_marker.parent
    _assert_confined_discovered_marker(runtime_marker, allow_root=rt_root, context="commit_stub:runtime_marker")
    rt_manifest = json.loads(runtime_marker.read_text())
    runtime_manifest_files = _stat_verify_manifest(rt_root, "torch runtime")
    if (site_rel := rt_manifest.get("site")) is not None:
        site_p = _assert_confined_manifest_member(rt_root, site_rel, what="commit_stub:runtime_site")
        if not site_p.is_file():
            raise FileNotFoundError(f"commit_stub preflight: torch runtime missing site archive {site_rel}")
    else:
        for whl in rt_manifest.get("wheels", ()):
            if not isinstance(whl, str) or not whl.strip() or "\x00" in whl:
                raise ValueError(f"commit_stub:runtime_wheel: invalid wheel name {whl!r}")
            whl_p = _assert_confined_manifest_member(rt_root, f"wheels/{whl}", what="commit_stub:runtime_wheel")
            if not whl_p.is_file():
                raise FileNotFoundError(f"commit_stub preflight: torch runtime missing wheel {whl}")
    bundles_checked["runtime"] = True

    overlay_marker = raw_overlay / "casmi-overlay.json"
    _assert_confined_discovered_marker(overlay_marker, allow_root=raw_overlay, context="commit_stub:overlay_marker")
    w1_header = json.loads(overlay_marker.read_text())
    if w1_header.get("inverse_catalogue_sha256") is not None:
        inverse_catalogue_env(w1_header, raw_overlay, raw_assets)
        bundles_checked["catalogue_pin_verified"] = True
    else:
        bundles_checked["catalogue_pin_verified"] = False

    if v7_marker is None or not v7_marker.is_file():
        raise FileNotFoundError(f"commit_stub preflight: required package-v7 ({V7_PACKAGE}) is not attached")
    v7_root = v7_marker.parent
    _assert_confined_discovered_marker(v7_marker, allow_root=v7_root, context="commit_stub:v7_marker")
    v7_manifest = json.loads(v7_marker.read_text()).get("files", {})
    artifact_manifest = build_stage_b_artifact_manifest(v8_header, v7_manifest=v7_manifest)
    v7_files_verified = _verify_v7_manifest_files(
        v7_root,
        v7_manifest,
        artifact_manifest["v7_files"],  # type: ignore[arg-type]
        full_hash=False,
        context="commit_stub preflight",
        contract=_load_release_contract(raw_v8),
    )
    bundles_checked["package-v7"] = True
    if isomers_marker is not None:
        _validate_isomers_attachment(
            isomers_marker,
            assets=raw_assets,
            overlay=raw_overlay,
            require_db_exists=False,
        )
        bundles_checked["isomers"] = True
    else:
        bundles_checked["isomers"] = False

    # 2. Validate casmi-v8-release.json header, shared v14 bundle identity, FormulaHead index, slot_fill.json, and ALL v14 artifacts
    if v8_header.get("zero_nist") is not True:
        raise ValueError(f"commit_stub preflight: {V8_RELEASE} zero_nist={v8_header.get('zero_nist')!r} != True")
    if v8_header.get("zero_pc_sids") is not True:
        raise ValueError(f"commit_stub preflight: {V8_RELEASE} zero_pc_sids={v8_header.get('zero_pc_sids')!r} != True")

    _v14_ident, bundle_raw = validate_v14_release_bundle(
        raw_v8,
        v8_header,
        v7_root=v7_root,
        verify_c1_payload_hashes=False,
        context="commit_stub preflight",
    )
    eng_cols = list((bundle_raw.get("pure_physics") or {}).get("engine_cols") or [])
    is_v13_bundle = "fwd_v13_family" in eng_cols or "e2e_v2_score" in eng_cols or "tc_v3_norag" in eng_cols

    sf_w_path = _resolve_slot_fill_weights_path(v8_header, raw_v8, writer_root=raw_writer)
    # Verify slot_fill.json parses cleanly
    json.loads(sf_w_path.read_text(encoding="utf-8"))

    # Verify ALL required v8/v14 checkpoints, donor stores, caches, and manifests from the single artifact manifest
    checked_ckpts = _verify_v8_artifact_entries(
        raw_v8,
        v8_header,
        artifact_manifest,
        is_v13_bundle=is_v13_bundle,
        context="commit_stub preflight",
    )

    # 3. Verify exact membership, byte sizes, and control/entrypoint SHA-256s in casmi-release.json
    v8_manifest_files = _stat_verify_manifest(raw_v8, "v8-release")
    writer_manifest_files = _stat_verify_manifest(raw_writer, "writer")
    stamp(
        f"commit_stub preflight: verified manifests "
        f"(v8-release={v8_manifest_files}, writer={writer_manifest_files}, runtime={runtime_manifest_files} files, "
        f"v7_files={len(v7_files_verified)}, ckpts={len(checked_ckpts)})"
    )

    # 4. Syntax-compile staged serving scripts & validate exact launcher argv via real parse-only argparse
    run_stage_py = raw_v8 / "scripts/v8_release/run_v8_stage.py"
    serve_py = raw_v8 / "scripts/v8_release/serve_v8_on_v7fix.py"
    for p in (run_stage_py, serve_py):
        _assert_confined_path(p, allow_root=raw_v8, context=f"commit_stub:staged_script:{p.name}", check_forbidden=True)
        if not p.is_file():
            raise FileNotFoundError(f"commit_stub preflight: missing staged script {p}")
    run_stage_src = run_stage_py.read_text(encoding="utf-8")
    compile(run_stage_src, str(run_stage_py), "exec")
    compile(serve_py.read_text(encoding="utf-8"), str(serve_py), "exec")

    planned_cmd = _build_v8_stage_cmd(
        v8_local=raw_v8,
        v8_header=v8_header,
        pkg_local=v7_root,
        writer_work=TREE / "writer/work",
        tree_dir=TREE,
        slot_fill_weights=sf_w_path,
        sample=raw_sample,
        v8_work=TREE / "v8",
        workers=4,
        artifact_manifest=artifact_manifest,
    )
    checked_cli_flags = _verify_stage_cli_compat(planned_cmd, run_stage_src)
    stamp(
        f"commit_stub preflight: syntax-compiled 2 staged scripts & verified {len(checked_cli_flags)} CLI flags "
        "against staged run_v8_stage.py"
    )

    # 5. Fast timed nvidia-smi probe (enforce 2xT4 profile on Kaggle)
    cuda_info = _probe_cuda_preflight()
    gpu_desc = ", ".join(f"{d['name']} ({d['vram_gib']} GiB)" for d in cuda_info["devices"]) or "none"
    stamp(f"commit_stub preflight: GPUs available={cuda_info['available']} count={cuda_info['device_count']} [{gpu_desc}]")
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and (
        int(cuda_info["device_count"]) < 2
        or not all("T4" in str(d.get("name", "")) for d in cuda_info["devices"][:2])
    ):
        raise RuntimeError(
            f"commit_stub preflight: Kaggle 2xT4 launch profile expected, got device_count={cuda_info['device_count']} "
            f"devices={cuda_info['devices']!r}"
        )

    # 6. Check disk space and emit deduplicated 1x CCO/row submission.csv + receipt atomically
    target_out = out_dir if out_dir is not None else WORK
    target_out.mkdir(parents=True, exist_ok=True)
    free_disk_gb = round(shutil.disk_usage(target_out).free / 1e9, 2)

    sample_hdr, sample_id_list = _read_csv_header_and_ids(raw_sample)
    if sample_hdr != ["molecule_id", "smiles"] or not sample_id_list:
        raise ValueError(
            f"commit_stub preflight: invalid sample_submission.csv (header={sample_hdr!r}, rows={len(sample_id_list)})"
        )

    sub_out = target_out / "submission.csv"
    fd_s, tmp_sub_name = tempfile.mkstemp(dir=target_out, prefix=".commit-stub-sub-")
    tmp_sub = Path(tmp_sub_name)
    try:
        with os.fdopen(fd_s, "w", newline="", encoding="utf-8") as dst:
            writer = csv.writer(dst, lineterminator="\n")
            writer.writerow(["molecule_id", "smiles"])
            for mid in sample_id_list:
                writer.writerow([mid, FALLBACK])
        os.replace(tmp_sub, sub_out)
    except BaseException:
        tmp_sub.unlink(missing_ok=True)
        raise

    sub_hdr, sub_ids = _read_csv_header_and_ids(sub_out)
    if sub_hdr != ["molecule_id", "smiles"] or sub_ids != sample_id_list:
        raise ValueError(
            f"commit_stub preflight: verified submission.csv mismatch "
            f"(header={sub_hdr!r}, rows={len(sub_ids)}, expected={len(sample_id_list)})"
        )

    elapsed_s = round(time.monotonic() - t0, 3)
    rec = {
        "format": "casmi-commit-stub-receipt-v1",
        "stub_active": True,
        "bundle_name": v8_header.get("bundle_name"),
        "bundle_version": v8_header.get("bundle_version"),
        "test_sha256": digests["test_sha256"],
        "sample_sha256": digests["sample_sha256"],
        "submission_rows": len(sub_ids),
        "submission_bytes": sub_out.stat().st_size,
        "bundles_checked": bundles_checked,
        "v7_files_verified": v7_files_verified,
        "checkpoints_verified": checked_ckpts,
        "slot_fill_weights": str(sf_w_path),
        "cli_flags_verified": checked_cli_flags,
        "v8_manifest_files": v8_manifest_files,
        "writer_manifest_files": writer_manifest_files,
        "runtime_manifest_files": runtime_manifest_files,
        "cuda": cuda_info,
        "free_disk_gb": free_disk_gb,
        "elapsed_s": elapsed_s,
    }
    receipt_path = target_out / "commit_stub_receipt.json"
    fd_r, tmp_r_name = tempfile.mkstemp(dir=target_out, prefix=".commit-stub-receipt-")
    tmp_r = Path(tmp_r_name)
    try:
        with os.fdopen(fd_r, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_r, receipt_path)
    except BaseException:
        tmp_r.unlink(missing_ok=True)
        raise

    stamp(
        f"commit_stub COMPLETE in {elapsed_s:.2f}s: wrote {sub_out} ({len(sub_ids)} rows, 1x CCO/row) and {receipt_path}; "
        "exiting 0 without full copy or inference"
    )
    return rec


def harden(test: Path, out: Path) -> Path:
    import polars as pl

    _assert_confined_path(test, allow_root=test.parent, context="harden:test", check_forbidden=True)
    _assert_confined_path(out, allow_root=out.parent, context="harden:out", check_forbidden=True)

    sys.path.insert(0, str(TREE / "src"))
    try:
        from casmi.chem import parse_adduct
    finally:
        sys.path.pop(0)

    def parses(adduct: object) -> bool:
        try:
            return isinstance(adduct, str) and parse_adduct(adduct) is not None
        except Exception:  # noqa: BLE001
            return False

    types = {"str": pl.String, "float": pl.Float64, "list": pl.List(pl.Float64)}
    t = pl.read_parquet(test)
    changes: dict[str, int] = {}
    for name, kind in SCHEMA.items():
        dtype = types[kind]
        if name not in t.columns:
            t = t.with_columns(pl.lit(None, dtype).alias(name))
            changes[f"column {name} added"] = t.height
        elif (was := t.schema[name]) != dtype:
            column = pl.col(name)
            if kind == "list" and not isinstance(t.schema[name], pl.List):
                column = pl.when(column.is_null()).then(None).otherwise(pl.concat_list(column.cast(pl.Float64, strict=False)))
            t = t.with_columns(column.cast(dtype, strict=False).alias(name))
            changes[f"column {name} cast from {was}"] = t.height
    t = t.select(*SCHEMA, *(c for c in t.columns if c not in SCHEMA))
    readable = pl.Series([parses(a) for a in t["adduct"].to_list()], dtype=pl.Boolean)
    keep = t.select(
        pl.col("molecule_id").is_not_null()
        & pl.lit(readable)
        & (pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)).fill_null(False)
    )[:, 0]
    if not keep.all():
        changes["rows dropped (no molecule id, an adduct that does not parse, or no precursor)"] = int((~keep).sum())
        t = t.filter(keep)
    mz, inten = pl.col("ms2_mzs"), pl.col("ms2_normalized_intensities")
    whole = (
        mz.is_not_null()
        & inten.is_not_null()
        & (mz.list.len() == inten.list.len())
        & mz.list.eval(pl.element().is_finite().fill_null(False)).list.all()
        & inten.list.eval(pl.element().is_finite().fill_null(False)).list.all()
    )
    broken = t.select(~whole)[:, 0]
    if broken.any():
        changes["peak lists made whole (null, unequal lengths, or null or non-finite values)"] = int(broken.sum())
        rows = t.with_row_index("_row").with_columns(
            mz.fill_null(pl.lit([], pl.List(pl.Float64))), inten.fill_null(pl.lit([], pl.List(pl.Float64)))
        )
        n = pl.min_horizontal(mz.list.len(), inten.list.len())
        peaks = (
            rows.select("_row", mz.list.head(n), inten.list.head(n))
            .explode("ms2_mzs", "ms2_normalized_intensities", empty_as_null=True)
            .filter(pl.col("ms2_mzs").is_finite() & pl.col("ms2_normalized_intensities").is_finite())
            .group_by("_row")
            .agg("ms2_mzs", "ms2_normalized_intensities")
        )
        t = (
            rows.drop("ms2_mzs", "ms2_normalized_intensities")
            .join(peaks, on="_row", how="left", maintain_order="left")
            .with_columns(mz.fill_null(pl.lit([], pl.List(pl.Float64))), inten.fill_null(pl.lit([], pl.List(pl.Float64))))
            .sort("_row")
            .drop("_row")
            .select(t.columns)
        )
    sid = pl.col("spectrum_id")
    if t["spectrum_id"].null_count() or t["spectrum_id"].is_duplicated().any():
        changes["spectrum ids made unique"] = int(t["spectrum_id"].null_count() + t["spectrum_id"].is_duplicated().sum())
        t = t.with_columns(sid.fill_null(pl.format("spectrum-{}", pl.int_range(pl.len()))))
        t = t.with_columns(
            pl.when(pl.int_range(pl.len()).over(sid) > 0)
            .then(pl.format("{}~{}", sid, pl.int_range(pl.len()).over(sid)))
            .otherwise(sid)
            .alias("spectrum_id")
        )
    if not changes:
        stamp("test set read as given")
        return test
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write_parquet(out)
    stamp(f"test set hardened ({t.height} rows kept): {json.dumps(changes)}")
    return out


def events(ledger: Path) -> list[dict]:
    if os.path.islink(ledger) or ledger.exists():
        _assert_confined_path(ledger, allow_root=ledger.parent, context="events:ledger", check_forbidden=True)
    if not ledger.is_file():
        return []
    out = []
    for line in ledger.read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            out.append(json.loads(line))
    return out


def note(ledger: Path, event: str, stage: str, **detail: object) -> None:
    _assert_confined_path(ledger, allow_root=ledger.parent, context="note:ledger", check_forbidden=True)
    with ledger.open("a") as f:
        f.write(json.dumps({"event": event, "stage": stage, "time": time.time(), **detail}) + "\n")


def _validate_archive_member_path(name: str, *, context: str) -> Path:
    """Validate an archive member path against absolute paths, traversal, backslashes, NULs, and forbidden path parts."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"{context}: invalid archive member name: {name!r}")
    if "\\" in name or name.startswith("/"):
        raise ValueError(f"{context}: unsafe archive member path rejected: {name!r}")
    raw_segments = name.split("/")
    if ".." in raw_segments:
        raise ValueError(f"{context}: parent traversal '..' rejected in archive member: {name!r}")
    posix = PurePosixPath(name)
    if posix.is_absolute():
        raise ValueError(f"{context}: absolute archive member path rejected: {name!r}")
    raw_parts = posix.parts
    if not raw_parts:
        if all(seg in ("", ".") for seg in raw_segments):
            return Path(".")
        raise ValueError(f"{context}: empty archive member path rejected: {name!r}")
    if ":" in raw_parts[0]:
        raise ValueError(f"{context}: drive-qualified archive member path rejected: {name!r}")
    if ".." in raw_parts:
        raise ValueError(f"{context}: parent traversal '..' rejected in archive member: {name!r}")
    _check_forbidden_path_parts_local(Path(*raw_parts), context=context, label="archive-member-raw")
    norm_parts = [p for p in raw_parts if p not in ("", ".")]
    if not norm_parts:
        return Path(".")
    rel = Path(*norm_parts)
    _check_forbidden_path_parts_local(rel, context=context, label="archive-member")
    return rel


def _validate_tar_member(member: tarfile.TarInfo, *, out_res: Path, context: str) -> Path:
    """Validate a single tar member's path, type, and destination confinement BEFORE extracting anything."""
    rel = _validate_archive_member_path(member.name, context=context)
    if member.issym():
        raise ValueError(f"{context}: symlink member rejected in runtime archive: {member.name!r} -> {member.linkname!r}")
    if member.islnk():
        raise ValueError(f"{context}: hardlink member rejected in runtime archive: {member.name!r} -> {member.linkname!r}")
    if member.ischr() or member.isblk() or member.isfifo() or member.isdev():
        raise ValueError(f"{context}: special device/FIFO member rejected in runtime archive: {member.name!r}")
    if not (member.isdir() or member.isreg()):
        raise ValueError(f"{context}: unsupported archive member type ({member.type!r}) rejected: {member.name!r}")
    if member.isreg() and rel == Path("."):
        raise ValueError(f"{context}: regular file member cannot target archive root: {member.name!r}")
    target_res = (out_res / rel).resolve(strict=False)
    _check_forbidden_path_parts_local(target_res, context=context, label="archive-target")
    if not target_res.is_relative_to(out_res):
        raise ValueError(f"{context}: archive member escapes extraction root {out_res}: {member.name!r} -> {target_res}")
    return rel


def _verify_extracted_tree_confined(root: Path, *, context: str) -> None:
    """Re-verify an extracted runtime tree contains zero symlinks, zero special files, and zero forbidden/escaping paths."""
    root_p = Path(root)
    _assert_confined_path(root_p, allow_root=root_p, context=f"{context}:root", check_forbidden=True)
    if not root_p.is_dir():
        raise FileNotFoundError(f"{context}: extracted directory missing: {root_p}")
    root_res = root_p.resolve(strict=False)
    stack: list[Path] = [root_p]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for entry in it:
                ep = Path(entry.path)
                rel = ep.relative_to(root_p)
                _check_forbidden_path_parts_local(ep, context=context, label="extracted-logical")
                _check_forbidden_path_parts_local(rel, context=context, label="extracted-relative")
                if entry.is_symlink():
                    raw_link = Path(os.readlink(ep))
                    _check_forbidden_path_parts_local(raw_link, context=context, label="extracted-symlink-target")
                    ep_res = ep.resolve(strict=False)
                    _check_forbidden_path_parts_local(ep_res, context=context, label="extracted-symlink-resolved")
                    if not ep_res.is_relative_to(root_res):
                        raise ValueError(
                            f"{context}: escaping symlink rejected in extracted tree {root_res}: {ep} -> {ep_res}"
                        )
                    raise ValueError(f"{context}: symlink rejected in extracted runtime tree: {ep} -> {raw_link}")
                if entry.is_dir(follow_symlinks=False):
                    ep_res = ep.resolve(strict=False)
                    if not ep_res.is_relative_to(root_res):
                        raise ValueError(f"{context}: extracted directory escapes root {root_res}: {ep} -> {ep_res}")
                    stack.append(ep)
                elif not entry.is_file(follow_symlinks=False):
                    raise ValueError(f"{context}: non-regular special file rejected in extracted tree: {ep}")


def unpack(archive: Path, sha256: str, out: Path, *, allow_root: Path | None = None) -> None:
    archive_p = Path(archive)
    out_p = Path(out)
    _assert_confined_path(
        archive_p,
        allow_root=allow_root if allow_root is not None else archive_p.parent,
        context="unpack:archive",
        check_forbidden=True,
    )
    _assert_confined_path(
        out_p,
        allow_root=out_p.parent,
        context="unpack:out",
        check_forbidden=True,
    )
    # 1. Verify archive SHA-256 BEFORE inspecting/extracting a single file.
    with archive_p.open("rb") as stream:
        obs_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if obs_sha != str(sha256).lower():
        raise ValueError(f"{archive_p}: SHA256 mismatch")

    out_res = out_p.resolve(strict=False)

    # 2. Inspect EVERY member (paths, types, symlinks/hardlinks, devices/FIFOs, forbidden parts) BEFORE extracting a single file!
    if zipfile.is_zipfile(archive_p):
        with zipfile.ZipFile(archive_p, "r") as zf:
            infos = zf.infolist()
            validated_zip: list[tuple[zipfile.ZipInfo, Path, int]] = []
            for info in infos:
                rel = _validate_archive_member_path(info.filename, context="unpack:zip_member")
                unix_mode = info.external_attr >> 16
                if unix_mode:
                    ftype = stat.S_IFMT(unix_mode)
                    if ftype == stat.S_IFLNK:
                        raise ValueError(f"unpack:zip_member: symlink member rejected in runtime archive: {info.filename!r}")
                    if ftype not in (0, stat.S_IFREG, stat.S_IFDIR):
                        raise ValueError(
                            f"unpack:zip_member: special member rejected in runtime archive: {info.filename!r} (mode={oct(unix_mode)})"
                        )
                if not info.is_dir() and rel == Path("."):
                    raise ValueError(f"unpack:zip_member: regular file cannot target archive root: {info.filename!r}")
                target_res = (out_res / rel).resolve(strict=False)
                _check_forbidden_path_parts_local(target_res, context="unpack:zip_member", label="archive-target")
                if not target_res.is_relative_to(out_res):
                    raise ValueError(
                        f"unpack:zip_member: archive member escapes extraction root {out_res}: {info.filename!r} -> {target_res}"
                    )
                validated_zip.append((info, rel, unix_mode))

            out_p.mkdir(parents=True)
            try:
                for info, rel, unix_mode in validated_zip:
                    if rel == Path("."):
                        continue
                    dst = out_p / rel
                    if info.is_dir():
                        dst.mkdir(parents=True, exist_ok=True)
                    else:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        if os.path.islink(dst):
                            raise ValueError(f"unpack:zip_member: refusing to write through symlink {dst}")
                        with zf.open(info, "r") as src_f, dst.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f, length=1 << 20)
                        if unix_mode and (unix_mode & 0o777):
                            os.chmod(dst, unix_mode & 0o777)
                _verify_extracted_tree_confined(out_p, context="unpack:post_extract")
            except BaseException:
                shutil.rmtree(out_p, ignore_errors=True)
                raise
        return

    with archive_p.open("rb") as head_f:
        magic = head_f.read(4)
    is_zstd = magic == b"\x28\xb5\x2f\xfd"

    if is_zstd:
        # Pass 1: inspect every tar member from streaming zstd BEFORE creating `out_p` or writing anything.
        with subprocess.Popen(["zstd", "-dc", str(archive_p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            assert proc.stdout is not None
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                    for member in tf:
                        _validate_tar_member(member, out_res=out_res, context="unpack:tar_member")
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            _, err = proc.communicate()
            if proc.returncode != 0:
                raise ValueError(f"{archive_p}: zstd exited {proc.returncode}: {err.decode(errors='replace')[-500:]}")
        # Pass 2: extract validated regular files & directories safely.
        out_p.mkdir(parents=True)
        try:
            dir_mtimes: list[tuple[Path, float]] = []
            with subprocess.Popen(["zstd", "-dc", str(archive_p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                assert proc.stdout is not None
                try:
                    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
                        for member in tf:
                            rel = _validate_tar_member(member, out_res=out_res, context="unpack:tar_member")
                            if rel == Path("."):
                                continue
                            dst = out_p / rel
                            if member.isdir():
                                dst.mkdir(parents=True, exist_ok=True)
                                dir_mtimes.append((dst, member.mtime))
                            else:
                                dst.parent.mkdir(parents=True, exist_ok=True)
                                if os.path.islink(dst):
                                    raise ValueError(f"unpack:tar_member: refusing to write through symlink {dst}")
                                src_f = tf.extractfile(member)
                                assert src_f is not None
                                with src_f, dst.open("wb") as dst_f:
                                    shutil.copyfileobj(src_f, dst_f, length=1 << 20)
                                os.chmod(dst, (member.mode & 0o777) or 0o644)
                                os.utime(dst, (member.mtime, member.mtime))
                except BaseException:
                    proc.kill()
                    proc.wait()
                    raise
                _, err = proc.communicate()
                if proc.returncode != 0:
                    raise ValueError(f"{archive_p}: zstd exited {proc.returncode}: {err.decode(errors='replace')[-500:]}")
            for d_path, mtime in sorted(dir_mtimes, key=lambda item: len(item[0].parts), reverse=True):
                with contextlib.suppress(OSError):
                    os.utime(d_path, (mtime, mtime))
            _verify_extracted_tree_confined(out_p, context="unpack:post_extract")
        except BaseException:
            shutil.rmtree(out_p, ignore_errors=True)
            raise
        return

    with tarfile.open(archive_p, mode="r:*") as tf:
        members = tf.getmembers()
        validated_tar: list[tuple[tarfile.TarInfo, Path]] = [
            (m, _validate_tar_member(m, out_res=out_res, context="unpack:tar_member")) for m in members
        ]
        out_p.mkdir(parents=True)
        try:
            dir_mtimes = []
            for member, rel in validated_tar:
                if rel == Path("."):
                    continue
                dst = out_p / rel
                if member.isdir():
                    dst.mkdir(parents=True, exist_ok=True)
                    dir_mtimes.append((dst, member.mtime))
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if os.path.islink(dst):
                        raise ValueError(f"unpack:tar_member: refusing to write through symlink {dst}")
                    src_f = tf.extractfile(member)
                    assert src_f is not None
                    with src_f, dst.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f, length=1 << 20)
                    os.chmod(dst, (member.mode & 0o777) or 0o644)
                    os.utime(dst, (member.mtime, member.mtime))
            for d_path, mtime in sorted(dir_mtimes, key=lambda item: len(item[0].parts), reverse=True):
                with contextlib.suppress(OSError):
                    os.utime(d_path, (mtime, mtime))
            _verify_extracted_tree_confined(out_p, context="unpack:post_extract")
        except BaseException:
            shutil.rmtree(out_p, ignore_errors=True)
            raise


def copy_hashed(
    src: Path,
    dst: Path,
    *,
    src_root: Path | None = None,
    dst_root: Path | None = None,
) -> str:
    _assert_confined_path(
        src,
        allow_root=src_root if src_root is not None else src.parent,
        context="copy_hashed:src",
        check_forbidden=True,
    )
    _assert_confined_path(
        dst,
        allow_root=dst_root if dst_root is not None else dst.parent,
        context="copy_hashed:dst",
        check_forbidden=True,
    )
    digest = hashlib.sha256()
    with src.open("rb", buffering=0) as i, dst.open("wb", buffering=0) as o:
        with contextlib.suppress(OSError, AttributeError):
            os.posix_fadvise(i.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        done = flushed = 0
        while chunk := i.read(COPY_BLOCK):
            digest.update(chunk)
            o.write(chunk)
            done += len(chunk)
            if done - flushed >= 16 * COPY_BLOCK:
                os.fdatasync(o.fileno())
                for f in (i, o):
                    with contextlib.suppress(OSError, AttributeError):
                        os.posix_fadvise(f.fileno(), flushed, done - flushed, os.POSIX_FADV_DONTNEED)
                flushed = done
        os.fdatasync(o.fileno())
        for f in (i, o):
            with contextlib.suppress(OSError, AttributeError):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return digest.hexdigest()


MIRROR_PPM = 20
MIRROR_THREADS = 8
MIRROR = r"""
import inspect, json, sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi.chem import parse_adduct
from casmi.inverse.catalogue import mirror

source, dest, pin, test, db, ppm, threads = sys.argv[1:]
w = float(ppm) * 1e-6


def neutral(adduct, mz):
    try:
        return parse_adduct(adduct).neutral_mass(mz) if adduct and mz is not None else None
    except Exception:
        return None


t = pl.read_parquet(test, columns=["molecule_id", "adduct", "precursor_mz"])
t = t.with_columns(pl.Series("neutral", [neutral(a, m) for a, m in t.select("adduct", "precursor_mz").iter_rows()],
                             dtype=pl.Float64))
m = t.drop_nulls("neutral").group_by("molecule_id").agg(pl.col("neutral").median())["neutral"].to_numpy()
pf = pq.ParquetFile(db)
lo, hi, base = [], [], 0
for g in range(pf.num_row_groups):
    mono = pf.read_row_group(g, columns=["mono"]).column(0).to_numpy()
    a, b = np.searchsorted(mono, m * (1 - w)), np.searchsorted(mono, m * (1 + w), "right")
    lo.append(a[b > a] + base)
    hi.append(b[b > a] + base)
    base += len(mono)
a, b = (
    (np.concatenate(lo).astype(np.int64), np.concatenate(hi).astype(np.int64))
    if lo
    else (np.zeros(0, np.int64), np.zeros(0, np.int64))
)
order = np.argsort(a, kind="stable")
a, b = a[order], b[order]
new = np.r_[True, a[1:] > np.maximum.accumulate(b)[:-1]] if len(a) else np.zeros(0, bool)
spans = np.stack([a[new], np.maximum.reduceat(b, np.flatnonzero(new))], 1) if len(a) else np.zeros((0, 2), np.int64)
mirror_kwargs = {"threads": int(threads)} if "threads" in inspect.signature(mirror).parameters else {}
tally = mirror(Path(source), Path(dest), pin, spans, **mirror_kwargs)
print(json.dumps({"queries": len(m), **tally}))
"""


def _resolve_confined_database_source(
    *,
    tree: Path | None = None,
    assets: Path | None = None,
    overlay: Path | None = None,
    context: str,
    require_exists: bool = True,
) -> tuple[Path | None, Path | None]:
    """Resolve and confine `data/db/structures.parquet` directly from validated attachment roots (never from untrusted header strings)."""
    if overlay is not None or assets is not None:
        if overlay is not None:
            _assert_confined_path(overlay, allow_root=overlay, context=f"{context}:overlay", check_forbidden=True)
            ov_db = overlay / ISOMERS_EXPECTED_DATABASE
            _assert_confined_path(ov_db, allow_root=overlay, context=f"{context}:overlay_database", check_forbidden=True)
            if ov_db.is_file():
                return ov_db, overlay
        if assets is not None:
            _assert_confined_path(assets, allow_root=assets, context=f"{context}:assets", check_forbidden=True)
            as_db = assets / ISOMERS_EXPECTED_DATABASE
            _assert_confined_path(as_db, allow_root=assets, context=f"{context}:assets_database", check_forbidden=True)
            if as_db.is_file():
                return as_db, assets
        if require_exists:
            raise FileNotFoundError(
                f"{context}: missing required {ISOMERS_EXPECTED_DATABASE} under validated overlay/assets attachments"
            )
        return None, None
    if tree is None:
        if require_exists:
            raise FileNotFoundError(f"{context}: no attachment or tree root supplied for {ISOMERS_EXPECTED_DATABASE}")
        return None, None
    _assert_confined_path(tree, allow_root=tree, context=f"{context}:tree", check_forbidden=True)
    tree_db = tree / ISOMERS_EXPECTED_DATABASE
    _assert_confined_path(tree_db, allow_root=tree, context=f"{context}:tree_database", check_forbidden=True)
    if require_exists and not tree_db.is_file():
        raise FileNotFoundError(f"{context}: missing required {ISOMERS_EXPECTED_DATABASE} under {tree}")
    return (tree_db, tree) if tree_db.is_file() else (None, None)


def _validate_isomers_attachment(
    marker: Path,
    *,
    tree: Path | None = None,
    assets: Path | None = None,
    overlay: Path | None = None,
    require_db_exists: bool = True,
) -> tuple[Path, dict, dict, dict[str, Path], Path | None, Path | None]:
    """Validate `casmi-isomers.json`, `casmi-release.json`, all member files, expected `database` relpath,
    and the validated attachment database source BEFORE copying or opening ANY target file."""
    root = marker.parent
    _assert_confined_path(root, allow_root=root, context="mount_isomers:root", check_forbidden=True)
    _assert_confined_path(marker, allow_root=root, context="mount_isomers:marker", check_forbidden=True)
    header = json.loads(marker.read_text())
    if not isinstance(header, dict):
        raise ValueError("mount_isomers: casmi-isomers.json must be a JSON object")

    # Reject arbitrary / absolute / traversal / escaping `database` paths from header BEFORE open()!
    db_rel = header.get("database")
    if not isinstance(db_rel, str) or not db_rel.strip() or "\x00" in db_rel:
        raise ValueError(f"mount_isomers: invalid database path in header: {db_rel!r}")
    db_rel_p = Path(db_rel)
    if db_rel_p.is_absolute() or db_rel.startswith(("/", "\\")) or ".." in db_rel_p.parts:
        raise ValueError(f"mount_isomers: unsafe database path in header escapes root: {db_rel!r}")
    _check_forbidden_path_parts_local(db_rel_p, context="mount_isomers:database", label="logical")
    if db_rel_p.as_posix() != ISOMERS_EXPECTED_DATABASE:
        raise ValueError(
            f"mount_isomers: unexpected database path {db_rel!r} (expected {ISOMERS_EXPECTED_DATABASE!r})"
        )

    files_list = header.get("files")
    if not isinstance(files_list, list) or not files_list:
        raise ValueError("mount_isomers: casmi-isomers.json has missing or empty 'files' list")

    man_p = root / "casmi-release.json"
    _assert_confined_path(man_p, allow_root=root, context="mount_isomers:casmi-release.json", check_forbidden=True)
    receipts_raw = json.loads(man_p.read_text())
    receipts = receipts_raw.get("files") if isinstance(receipts_raw, dict) else None
    if not isinstance(receipts, dict):
        raise ValueError("mount_isomers: casmi-release.json has missing or invalid 'files' mapping")

    validated_isomer_srcs: dict[str, Path] = {}
    for name in files_list:
        validated_isomer_srcs[name] = _assert_confined_manifest_member(root, name, what="mount_isomers")
        if name not in receipts:
            raise ValueError(f"mount_isomers: header file {name!r} missing from casmi-release.json")

    db_source, db_allow_root = _resolve_confined_database_source(
        tree=tree,
        assets=assets,
        overlay=overlay,
        context="mount_isomers",
        require_exists=require_db_exists,
    )
    return root, header, receipts, validated_isomer_srcs, db_source, db_allow_root


class _FailClosedThread(threading.Thread):
    """Thread whose `join()` re-raises any uncaught exception from its worker target."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            super().run()
        except BaseException as exc:  # noqa: BLE001
            self.error = exc

    def join(self, timeout: float | None = None) -> None:
        super().join(timeout)
        if not self.is_alive() and self.error is not None:
            raise self.error


def _validate_inverse_catalogue_payloads(cat_dir: Path, expected_sha256: str, *, context: str = "start_mirror") -> dict:
    """Confine `cat_dir`, `casmi-inverse-catalogue.json`, payload dirs, EVERY shard/index/key payload file,
    and optional `mirror-spans.npy` to `cat_dir` + forbidden-path guard BEFORE `stat()`, `mmap`, or handoff."""
    cat_root = Path(cat_dir)
    _assert_confined_path(cat_root, allow_root=cat_root, context=f"{context}:catalogue_dir", check_forbidden=True)
    manifest_p = cat_root / CATALOGUE_MANIFEST
    _assert_confined_path(manifest_p, allow_root=cat_root, context=f"{context}:manifest", check_forbidden=True)
    raw = manifest_p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"{context}: inverse catalogue manifest digest mismatch")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError(f"{context}: inverse catalogue manifest must be a JSON object")

    shards = manifest.get("shards")
    files_map = manifest.get("files")
    if not isinstance(shards, list) or not shards or not isinstance(files_map, dict) or not files_map:
        raise ValueError(f"{context}: inverse catalogue manifest missing valid 'shards' or 'files'")

    for s in shards:
        sp = s.get("path") if isinstance(s, dict) else None
        if not isinstance(sp, str) or not sp or sp in {".", ".."} or Path(sp).name != sp or int(s.get("rows", 0)) <= 0:
            raise ValueError(f"{context}: invalid inverse catalogue shard spec: {s!r}")
        _check_forbidden_path_parts_local(Path(sp), context=f"{context}:shard", label="logical")

    keys_direct = cat_root / "keys"
    if os.path.islink(keys_direct) or keys_direct.exists():
        _assert_confined_path(keys_direct, allow_root=cat_root, context=f"{context}:keys_dir", check_forbidden=True)
    if keys_direct.is_dir():
        payload = dict.fromkeys([*(s["path"] for s in shards), "keys"], cat_root)
    else:
        width = -(-len(shards) // 48)
        count = -(-len(shards) // width)
        payload = {s["path"]: cat_root / f"payload-{i // width:03d}" for i, s in enumerate(shards)}
        payload["keys"] = cat_root / f"payload-{count:03d}"
        for label, p_dir in payload.items():
            _assert_confined_path(p_dir, allow_root=cat_root, context=f"{context}:payload_root:{label}", check_forbidden=True)

    for name in files_map:
        if not isinstance(name, str) or not name.strip() or "\x00" in name or "\\" in name:
            raise ValueError(f"{context}: invalid inverse catalogue payload path: {name!r}")
        rel_p = Path(name)
        if rel_p.is_absolute() or ".." in rel_p.parts or not rel_p.parts or rel_p.parts[0] not in payload:
            raise ValueError(f"{context}: unsafe inverse catalogue payload path: {name!r}")
        _check_forbidden_path_parts_local(rel_p, context=f"{context}:payload", label="logical")
        member_p = payload[rel_p.parts[0]] / rel_p
        _assert_confined_path(member_p, allow_root=cat_root, context=f"{context}:payload:{name}", check_forbidden=True)

    keys_root = payload["keys"] / "keys"
    _assert_confined_path(keys_root, allow_root=cat_root, context=f"{context}:keys_root", check_forbidden=True)
    if keys_root.is_dir():
        with os.scandir(keys_root) as it:
            for entry in it:
                ep = Path(entry.path)
                _assert_confined_path(ep, allow_root=cat_root, context=f"{context}:keys_entry:{entry.name}", check_forbidden=True)
                if entry.name[:1].isdigit() and ep.is_dir():
                    for kfile in ("keys.json", "hash.npy", "check.npy", "row.npy"):
                        kp = ep / kfile
                        if os.path.islink(kp) or kp.exists():
                            _assert_confined_path(
                                kp,
                                allow_root=cat_root,
                                context=f"{context}:key_file:{entry.name}/{kfile}",
                                check_forbidden=True,
                            )

    spans_p = cat_root / "mirror-spans.npy"
    if os.path.islink(spans_p) or spans_p.exists():
        _assert_confined_path(spans_p, allow_root=cat_root, context=f"{context}:spans", check_forbidden=True)
    return manifest


def start_mirror(
    env: dict[str, str],
    test: Path,
    tree: Path,
    *,
    assets: Path | None = None,
    overlay: Path | None = None,
) -> tuple[threading.Thread | None, dict[str, str]]:
    ready: dict[str, str] = {}
    if not env:
        return None, ready
    cat_dir = Path(env["CASMI_INVERSE_CATALOGUE"])
    pin = env["CASMI_INVERSE_CATALOGUE_SHA256"]
    _validate_inverse_catalogue_payloads(cat_dir, pin, context="start_mirror")
    _assert_confined_path(test, allow_root=test.parent, context="start_mirror:test", check_forbidden=True)
    db_source, _db_root = _resolve_confined_database_source(
        tree=tree,
        assets=assets,
        overlay=overlay,
        context="start_mirror",
        require_exists=True,
    )
    assert db_source is not None
    dest = tree / "data/inverse-catalogue"
    _assert_confined_path(dest, allow_root=tree, context="start_mirror:dest", check_forbidden=True)

    def copy() -> None:
        t0 = time.monotonic()
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                MIRROR,
                str(cat_dir),
                str(dest),
                pin,
                str(test),
                str(db_source),
                str(MIRROR_PPM),
                str(MIRROR_THREADS),
            ],
            cwd=tree,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": str(tree / "src")},
        )
        seconds = time.monotonic() - t0
        if done.returncode:
            msg = f"inverse catalogue mirror FAILED (exit {done.returncode}, {seconds:.0f} s): {done.stderr[-2000:]}"
            stamp(msg)
            raise RuntimeError(msg)
        lines = done.stdout.strip().splitlines()
        if not lines:
            msg = f"inverse catalogue mirror FAILED (empty stdout, {seconds:.0f} s): {done.stderr[-2000:]}"
            stamp(msg)
            raise RuntimeError(msg)
        tally = json.loads(lines[-1])
        ready.update(env, CASMI_INVERSE_CATALOGUE=str(dest))
        moved = tally["bytes"]
        stamp(f"inverse catalogue mirror LOADED: {moved / 1e9:.1f} GB in {seconds:.0f} s ({moved / max(seconds, 1e-3) / 1e6:.0f} MB/s)")

    thread = _FailClosedThread(target=copy, name="catalogue-mirror", daemon=True)
    thread.start()
    return thread, ready


def mount_isomers(
    tree: Path,
    after: threading.Thread | None = None,
    *,
    assets: Path | None = None,
    overlay: Path | None = None,
) -> threading.Thread | None:
    marker = find(ISOMERS, required=False)
    if marker is None:
        stamp("isomers catalogue: not attached; guided seeds compute fingerprints")
        return None

    # Fail-closed synchronous validation BEFORE spawning thread or opening any target/database path!
    root, header, receipts, validated_isomer_srcs, db_source, db_allow_root = _validate_isomers_attachment(
        marker,
        tree=tree,
        assets=assets,
        overlay=overlay,
        require_db_exists=True,
    )
    assert db_source is not None and db_allow_root is not None

    def copy() -> None:
        staging = tree / "data/e2s/.isomers-partial"
        if after is not None:
            after.join()
        try:
            need = sum(receipts[name]["bytes"] for name in header["files"])
            free = shutil.disk_usage(next(p for p in (tree, *tree.parents) if p.exists())).free
            if free < need + (16 << 30):
                stamp(f"isomers catalogue: NOT COPIED, {free / 2**30:.0f} GiB free for {need / 2**30:.0f} GiB")
                return
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            t0 = time.monotonic()
            for name in sorted(header["files"], key=lambda n: receipts[n]["bytes"]):
                src_f = validated_isomer_srcs[name]
                dst_f = staging / Path(name)
                _assert_confined_path(dst_f, allow_root=staging, context=f"mount_isomers:dst:{name}", check_forbidden=True)
                dst_f.parent.mkdir(parents=True, exist_ok=True)
                if copy_hashed(src_f, dst_f, src_root=root, dst_root=staging) != receipts[name]["sha256"]:
                    raise ValueError(f"{name}: SHA256 mismatch")
            # Hash the already-validated attachment database source directly (NEVER `tree / header["database"]`!)
            _assert_confined_path(db_source, allow_root=db_allow_root, context="mount_isomers:db_source", check_forbidden=True)
            with db_source.open("rb") as db:
                mounted = hashlib.file_digest(db, "sha256").hexdigest()
            meta_p = staging / "meta.json"
            _assert_confined_path(meta_p, allow_root=staging, context="mount_isomers:meta.json", check_forbidden=True)
            built = json.loads(meta_p.read_text())["database"]["sha256"]
            (staging.parent / "isomers").unlink(missing_ok=True)
            staging.rename(staging.parent / "isomers")
            seconds = time.monotonic() - t0
            if mounted == built:
                stamp(f"isomers catalogue LOADED: {need / 1e9:.1f} GB in {seconds:.0f} s")
            else:
                stamp(f"isomers catalogue IGNORED: db {mounted[:8]} != catalogue {built[:8]}")
        except Exception as error:  # noqa: BLE001
            shutil.rmtree(staging, ignore_errors=True)
            stamp(f"isomers catalogue FAILED ({type(error).__name__}: {error})")

    thread = threading.Thread(target=copy, name="isomers", daemon=True)
    thread.start()
    return thread


def install_runtime() -> None:
    manifest = find(RUNTIME)
    assert manifest is not None
    _assert_confined_discovered_marker(manifest, allow_root=manifest.parent, context="install_runtime:manifest")
    runtime = json.loads(manifest.read_text())
    pinned = runtime["packages"]
    if (site := runtime.get("site")) is not None:
        verify(manifest.parent, "torch runtime", streamed=frozenset({site}))
        site_p = _assert_confined_manifest_member(manifest.parent, site, what="torch runtime")
        rt_man_p = manifest.parent / "casmi-release.json"
        _assert_confined_path(rt_man_p, allow_root=manifest.parent, context="install_runtime:casmi-release.json", check_forbidden=True)
        receipt = json.loads(rt_man_p.read_text())["files"][site]
        unpack(site_p, receipt["sha256"], TREE / "site", allow_root=manifest.parent)
        _verify_extracted_tree_confined(TREE / "site", context="install_runtime:site")
        pth = Path(sysconfig.get_paths()["purelib"]) / SITE_PTH
        pth.write_text(f"import sys; sys.path.insert(0, {str(TREE / 'site')!r})\n")
        stamp(f"torch runtime unpacked: {site} into {TREE / 'site'}")
    else:
        verify(manifest.parent, "torch runtime")
        wheels = [
            str(_assert_confined_manifest_member(manifest.parent, f"wheels/{name}", what="torch runtime"))
            for name in runtime["wheels"]
        ]
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
        stamp(f"torch runtime installed: {len(wheels)} wheels")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    check = subprocess.run(
        [sys.executable, "-c", RUNTIME_REPORT, json.dumps(sorted(pinned))],
        env=env,
        capture_output=True,
        text=True,
    )
    if check.returncode:
        raise RuntimeError(f"torch does not import as served:\n{check.stderr[-4000:]}")
    report = json.loads(check.stdout.strip().splitlines()[-1])
    print("torch runtime:", manifest.parent, json.dumps(report), flush=True)
    wrong = {n: (v, report["packages"][n]) for n, v in pinned.items() if report["packages"][n] != v}
    if report["torch"] != pinned["torch"]:
        wrong["torch (imported)"] = (pinned["torch"], f"{report['torch']} from {report['torch_file']}")
    if wrong:
        raise ValueError(f"the torch runtime's install did not take: {wrong} (pinned, installed)")
    for device in report["devices"]:
        major, minor = device["capability"]
        ptx = [int(a.removeprefix("compute_")) for a in report["arch"] if a.startswith("compute_")]
        if f"sm_{major}{minor}" not in report["arch"] and not any(p <= 10 * major + minor for p in ptx):
            raise ValueError(f"torch {report['torch']} has no kernels for {device['name']} (sm_{major}{minor})")


def mount_entropy_reference(header: dict, overlay: Path, assets: Path, tree: Path) -> None:
    if (binding := header.get("entropy_reference")) is None:
        return
    _assert_confined_path(overlay, allow_root=overlay, context="mount_entropy_reference:overlay", check_forbidden=True)
    _assert_confined_path(assets, allow_root=assets, context="mount_entropy_reference:assets", check_forbidden=True)
    _assert_confined_path(tree, allow_root=tree, context="mount_entropy_reference:tree", check_forbidden=True)
    reference = overlay / ENTROPY_REFERENCE
    _assert_confined_path(reference, allow_root=overlay, context="mount_entropy_reference:reference", check_forbidden=True)
    complete_p = reference / "complete.json"
    _assert_confined_path(complete_p, allow_root=overlay, context="mount_entropy_reference:complete.json", check_forbidden=True)
    assets_man_p = assets / "casmi-release.json"
    _assert_confined_path(assets_man_p, allow_root=assets, context="mount_entropy_reference:assets_manifest", check_forbidden=True)
    raw = complete_p.read_bytes()
    assets_manifest = assets_man_p.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest() != binding["receipt_sha256"]
        or hashlib.sha256(assets_manifest).hexdigest() != binding["assets_sha256"]
    ):
        raise ValueError("entropy reference does not match the W1 overlay and base pins")
    for name, receipt in json.loads(raw)["outputs"].items():
        mounted = _assert_confined_manifest_member(reference, name, what="mount_entropy_reference")
        _assert_confined_path(mounted, allow_root=overlay, context=f"mount_entropy_reference:{name}", check_forbidden=True)
        path = Path(name)
        check_digest = path.name in {"usable.sha256", "information.json"}
        if mounted.stat().st_size != receipt["bytes"] or (
            check_digest and hashlib.sha256(mounted.read_bytes()).hexdigest() != receipt["sha256"]
        ):
            raise ValueError(f"entropy reference payload mismatch: {name}")
    index = tree / "data/test/work/analog_index"
    _assert_confined_path(index.parent, allow_root=tree, context="mount_entropy_reference:index_parent", check_forbidden=True)
    if index.is_symlink() and index.resolve() == reference.resolve():
        return
    index.parent.mkdir(parents=True, exist_ok=True)
    index.symlink_to(reference.resolve(), target_is_directory=True)


def _plan_safe_copy_tree(
    src_dir: Path,
    dst_dir: Path,
    *,
    allow_root: Path,
    context: str,
) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """Validate EVERY entry under `src_dir` against attachment confinement & forbidden-path policy BEFORE copying."""
    _assert_confined_path(allow_root, allow_root=allow_root, context=f"{context}:allow_root")
    _assert_confined_path(src_dir, allow_root=allow_root, context=f"{context}:src_dir")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"{context}: missing source directory {src_dir}")

    root_res = allow_root.resolve(strict=False)
    dirs_to_create: list[Path] = [dst_dir]
    files_to_copy: list[tuple[Path, Path]] = []
    visited_dirs: set[Path] = {src_dir.resolve(strict=False)}
    stack: list[Path] = [src_dir]

    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            ep = Path(entry.path)
            rel = ep.relative_to(src_dir)
            _check_forbidden_path_parts_local(ep, context=context, label="logical")
            _check_forbidden_path_parts_local(rel, context=context, label="relative")
            if entry.is_symlink():
                raw_link = Path(os.readlink(ep))
                _check_forbidden_path_parts_local(raw_link, context=context, label="symlink-target")
                ep_res = ep.resolve(strict=False)
                _check_forbidden_path_parts_local(ep_res, context=context, label="symlink-resolved")
                if not ep_res.is_relative_to(root_res):
                    raise ValueError(
                        f"{context}: symlink escapes attachment root {root_res}: {ep} -> {ep_res}"
                    )
                _assert_confined_path(ep, allow_root=allow_root, context=f"{context}:{rel.as_posix()}")
                if ep_res.is_dir():
                    if ep_res in visited_dirs:
                        raise ValueError(f"{context}: cyclic directory symlink inside {allow_root}: {ep} -> {ep_res}")
                    visited_dirs.add(ep_res)
                    dirs_to_create.append(dst_dir / rel)
                    stack.append(ep)
                elif ep_res.is_file():
                    files_to_copy.append((ep, dst_dir / rel))
                else:
                    raise ValueError(f"{context}: broken or unsupported symlink inside {allow_root}: {ep} -> {ep_res}")
            elif entry.is_dir(follow_symlinks=False):
                ep_res = ep.resolve(strict=False)
                visited_dirs.add(ep_res)
                dirs_to_create.append(dst_dir / rel)
                stack.append(ep)
            elif entry.is_file(follow_symlinks=False):
                files_to_copy.append((ep, dst_dir / rel))

    return dirs_to_create, files_to_copy


def _safe_copy_tree(src_dir: Path, dst_dir: Path, *, allow_root: Path, context: str) -> int:
    """Two-pass confined directory copy: validates 100% of source entries BEFORE creating/copying anything."""
    dirs_to_create, files_to_copy = _plan_safe_copy_tree(
        src_dir, dst_dir, allow_root=allow_root, context=context
    )
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)
    for src_f, dst_f in files_to_copy:
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f)
    return len(files_to_copy)


def _plan_safe_link_data_trees(assets: Path, overlay: Path, tree: Path) -> list[tuple[Path, Path]]:
    """Validate EVERY entry under `assets/data` and `overlay/data` BEFORE creating ANY symlink in `tree`."""
    _assert_confined_path(assets, allow_root=assets, context="rerun_payload:assets")
    _assert_confined_path(overlay, allow_root=overlay, context="rerun_payload:overlay")

    overlay_models = overlay / "data/models"
    if os.path.islink(overlay_models) or overlay_models.exists():
        _assert_confined_path(overlay_models, allow_root=overlay, context="rerun_payload:overlay:data/models")
    own_models = overlay_models.exists()

    links_to_create: list[tuple[Path, Path]] = []
    for label, root in (("assets", assets), ("overlay", overlay)):
        ctx = f"rerun_payload:{label}/data"
        data_dir = root / "data"
        if os.path.islink(data_dir) or data_dir.exists():
            _assert_confined_path(data_dir, allow_root=root, context=ctx)
        if not data_dir.is_dir():
            continue
        root_res = root.resolve(strict=False)
        visited_dirs: set[Path] = {data_dir.resolve(strict=False)}
        stack: list[Path] = [data_dir]
        while stack:
            cur = stack.pop()
            with os.scandir(cur) as it:
                entries = sorted(it, key=lambda e: e.name)
            for entry in entries:
                ep = Path(entry.path)
                rel_from_root = ep.relative_to(root)
                rel_from_data = ep.relative_to(data_dir)
                # Enforce forbidden-path & confinement on EVERY entry BEFORE any `own_models` skip or symlink!
                _check_forbidden_path_parts_local(ep, context=ctx, label="logical")
                _check_forbidden_path_parts_local(rel_from_root, context=ctx, label="relative")
                if entry.is_symlink():
                    raw_link = Path(os.readlink(ep))
                    _check_forbidden_path_parts_local(raw_link, context=ctx, label="symlink-target")
                    ep_res = ep.resolve(strict=False)
                    _check_forbidden_path_parts_local(ep_res, context=ctx, label="symlink-resolved")
                    if not ep_res.is_relative_to(root_res):
                        raise ValueError(
                            f"{ctx}: symlink escapes attachment root {root_res}: {ep} -> {ep_res}"
                        )
                    _assert_confined_path(ep, allow_root=root, context=f"{ctx}:{rel_from_root.as_posix()}")
                    if ep_res.is_dir():
                        if ep_res in visited_dirs:
                            raise ValueError(f"{ctx}: cyclic directory symlink inside {root}: {ep} -> {ep_res}")
                        visited_dirs.add(ep_res)
                        stack.append(ep)
                    elif ep_res.is_file():
                        if root == assets and own_models and "models" in rel_from_data.parts[:1]:
                            continue
                        links_to_create.append((ep, tree / rel_from_root))
                    else:
                        raise ValueError(f"{ctx}: broken or unsupported symlink inside {root}: {ep} -> {ep_res}")
                elif entry.is_dir(follow_symlinks=False):
                    visited_dirs.add(ep.resolve(strict=False))
                    stack.append(ep)
                elif entry.is_file(follow_symlinks=False):
                    if root == assets and own_models and "models" in rel_from_data.parts[:1]:
                        continue
                    links_to_create.append((ep, tree / rel_from_root))
    return links_to_create


def _collect_confined_wheels(assets: Path) -> list[str]:
    """Validate `assets/wheels` and every wheel entry against attachment confinement & forbidden-path policy."""
    wheels_dir = assets / "wheels"
    _assert_confined_path(wheels_dir, allow_root=assets, context="rerun_payload:assets/wheels")
    if not wheels_dir.is_dir():
        return []
    wheels: list[str] = []
    with os.scandir(wheels_dir) as it:
        entries = sorted(it, key=lambda e: e.name)
    for entry in entries:
        ep = Path(entry.path)
        _check_forbidden_path_parts_local(ep, context="rerun_payload:assets/wheels", label="logical")
        if entry.is_symlink() or ep.suffix == ".whl":
            _assert_confined_path(ep, allow_root=assets, context=f"rerun_payload:assets/wheels:{entry.name}")
        if ep.suffix == ".whl" and ep.is_file():
            wheels.append(str(ep))
    return wheels


def stage_rerun_payloads(assets: Path, overlay: Path, writer: Path, tree: Path) -> Path:
    """Confined, atomic two-pass rerun payload transfer for overlay/src, assets+overlay data, and writer/src.

    Validates 100% of source entries (logical path, raw symlink target, resolved target) against
    each bundle's attachment root AND forbidden-path policy BEFORE copying or symlinking anything.
    """
    _assert_confined_path(assets, allow_root=assets, context="rerun_payload:assets")
    _assert_confined_path(overlay, allow_root=overlay, context="rerun_payload:overlay")
    _assert_confined_path(writer, allow_root=writer, context="rerun_payload:writer")

    source = tree / "src-writer"
    ov_dirs, ov_files = _plan_safe_copy_tree(
        overlay / "src", tree / "src", allow_root=overlay, context="rerun_payload:overlay/src"
    )
    data_links = _plan_safe_link_data_trees(assets, overlay, tree)
    wr_dirs, wr_files = _plan_safe_copy_tree(
        writer / "src", source, allow_root=writer, context="rerun_payload:writer/src"
    )

    for d in (*ov_dirs, *wr_dirs):
        d.mkdir(parents=True, exist_ok=True)
    for src_f, dst_f in (*ov_files, *wr_files):
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_f, dst_f)
    for src_f, dst_f in data_links:
        dst_f.parent.mkdir(parents=True, exist_ok=True)
        dst_f.unlink(missing_ok=True)
        dst_f.symlink_to(src_f)
    return source


def localize_v8_assets(
    v7_root: Path,
    v8_root: Path,
    *,
    v8_header: dict | None = None,
    artifact_manifest: dict[str, object] | None = None,
) -> tuple[Path, Path]:
    """Copy & SHA-256-verify EVERY artifact from the single Stage-B manifest (package-v7 + v14 release)."""
    t0 = time.monotonic()
    moved = 0
    contract = _load_release_contract(v8_root)
    contract.assert_safe_staging_path(v7_root, context="localize_v8_assets:v7_root")
    v7_pkg_p = v7_root / V7_PACKAGE
    contract.assert_safe_staging_path(v7_pkg_p, allow_root=v7_root, context="localize_v8_assets:v7_package")
    v7_files_manifest = json.loads(v7_pkg_p.read_text()).get("files", {})
    if v8_header is not None:
        hdr = v8_header
    else:
        v8_rel_p = v8_root / V8_RELEASE
        contract.assert_safe_staging_path(v8_rel_p, allow_root=v8_root, context="localize_v8_assets:v8_release")
        hdr = json.loads(v8_rel_p.read_text())
    manifest = (
        artifact_manifest
        if artifact_manifest is not None
        else build_stage_b_artifact_manifest(hdr, v7_manifest=v7_files_manifest)
    )
    pkg_local = TREE / "input/package-v7"
    shutil.rmtree(pkg_local, ignore_errors=True)
    pkg_local.mkdir(parents=True, exist_ok=True)
    for rel in manifest["v7_files"]:  # type: ignore[union-attr]
        src = _assert_confined_v7_relpath(
            v7_root,
            rel,
            context="localize_v8_assets:src",
            contract=contract,
        )
        dst = _assert_confined_v7_relpath(
            pkg_local,
            rel,
            context="localize_v8_assets:dst",
            contract=contract,
        )
        if not src.is_file():
            raise FileNotFoundError(f"Missing required package-v7 file: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        entry = v7_files_manifest.get(str(rel))
        if not isinstance(entry, dict) or "bytes" not in entry or not _is_hex64(entry.get("sha256")):
            raise ValueError(f"package-v7 manifest missing bytes/sha256 for required file {rel}")
        with dst.open("rb") as fh:
            obs_sha = hashlib.file_digest(fh, "sha256").hexdigest()
        if dst.stat().st_size != int(entry["bytes"]) or obs_sha != str(entry["sha256"]).lower():
            raise ValueError(f"package-v7 SHA256 mismatch after localize for {rel}")
        moved += dst.stat().st_size

    # Validate confinement & manifest membership on v8_root BEFORE copying (never follow escaping/forbidden symlinks!)
    validate_v14_release_bundle(
        v8_root,
        hdr,
        v7_root=v7_root,
        context="localize_v8_assets:pre",
    )
    v8_local = TREE / "input/v8-release"
    shutil.rmtree(v8_local, ignore_errors=True)
    _safe_copy_tree(v8_root, v8_local, allow_root=v8_root, context="localize_v8_assets:v8_root")
    # Re-verify shared v14 bundle identity + FormulaHead index + every required artifact after localization
    _loc_ident, bundle_raw = validate_v14_release_bundle(
        v8_local,
        hdr,
        v7_root=pkg_local,
        context="localize_v8_assets",
    )
    eng_cols = list((bundle_raw.get("pure_physics") or {}).get("engine_cols") or [])
    is_v13_bundle = "fwd_v13_family" in eng_cols or "e2e_v2_score" in eng_cols or "tc_v3_norag" in eng_cols
    _verify_v8_artifact_entries(
        v8_local,
        hdr,
        manifest,
        is_v13_bundle=is_v13_bundle,
        context="localize_v8_assets",
    )
    # Assert every CLI path binding resolves cleanly on the localized filesystem
    for binding in manifest["cli_bindings"]:  # type: ignore[union-attr]
        base = v8_local if binding["bundle"] == "v8" else pkg_local
        target = base / str(binding["relpath"])
        ok = target.is_dir() if binding["is_dir"] else target.is_file()
        if not ok:
            raise FileNotFoundError(
                f"localize_v8_assets: localized CLI binding {binding['cli_flag']} missing at {target}"
            )
    moved += sum(f.stat().st_size for f in v8_local.rglob("*") if f.is_file())
    dt = max(time.monotonic() - t0, 1e-3)
    stamp(
        f"v14-specworld-clean-issuer assets localized & verified "
        f"({len(manifest['v7_files'])} v7 files): {moved / 1e6:.1f} MB in {dt:.1f} s ({moved / dt / 1e6:.0f} MB/s)"
    )
    return pkg_local, v8_local


def atomic_publish(candidate: Path, out: Path, expected_sha256: str, expected_bytes: int) -> None:
    """Atomically replace `out` ONLY after verifying exact candidate byte length and SHA-256."""
    _assert_confined_path(candidate, allow_root=candidate.parent, context="atomic_publish:candidate", check_forbidden=True)
    if not candidate.is_file():
        raise FileNotFoundError(f"atomic_publish: missing candidate submission {candidate}")
    if not _is_hex64(expected_sha256) or int(expected_bytes) <= 0:
        raise ValueError(f"atomic_publish: invalid expected receipt digest/size ({expected_sha256!r}, {expected_bytes!r})")
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=out.parent, prefix=".v13-sub-")
    stage = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, candidate.open("rb") as src:
            shutil.copyfileobj(src, dst)
        with stage.open("rb") as fh:
            obs_sha = hashlib.file_digest(fh, "sha256").hexdigest()
        if stage.stat().st_size != int(expected_bytes) or obs_sha != expected_sha256.lower():
            raise ValueError(
                f"atomic_publish digest mismatch for {candidate.name}: "
                f"got ({stage.stat().st_size}B, {obs_sha[:12]}), expected ({expected_bytes}B, {expected_sha256[:12]})"
            )
        stage.replace(out)
    except BaseException:
        stage.unlink(missing_ok=True)
        raise


def _parse_unique_qid_list(raw: object, *, label: str) -> list[int] | None:
    """Strictly parse an optional JSON list of unique integer query IDs."""
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise RuntimeError(f"FAIL-CLOSED Stage-B: {label} must be a list of integer query IDs, got {type(raw).__name__}")
    out: list[int] = []
    seen: set[int] = set()
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise RuntimeError(f"FAIL-CLOSED Stage-B: {label} contains non-integer query ID {item!r}")
        if item in seen:
            raise RuntimeError(f"FAIL-CLOSED Stage-B: {label} contains duplicate query ID {item}")
        seen.add(item)
        out.append(item)
    return sorted(out)


def validate_and_publish_stage_b(
    *,
    v8_work: Path,
    out: Path,
    ledger: Path,
    rerun: bool,
    expected_rows: int | None = None,
    expected_bundle_version: str | None = None,
    expected_bundle_sha256: str | None = None,
    expect_pass2: bool = True,
) -> dict:
    """FAIL-CLOSED v14 Stage-B receipt validation + atomic publication.

    Requires:
      1. `v8_stage_receipt.json` exists and parses cleanly;
      2. Exact v14 bundle identity & SHA-256 digest pin (rejects legacy v13 receipts!);
      3. Explicit `displacement_audit` with `policy_enabled=True` + full required audit sections
         AND explicit `pass2_v14` telemetry (when `expect_pass2=True`);
      4. `receipt.nan_scores == 0` and `submission.duplicate_metric_keys == 0`;
      5. Exact active-query ID accounting cleanly distinguishing processed-empty queries (queries
         that ran through Stage-B with 0 valid nominees and received the bounded fallback) from
         dropped/unprocessed queries (which ALWAYS fail closed!), plus exact row count and
         bounded `const_cco_rows` accounting;
      6. `out/submission.csv` exists and matches exact SHA-256 & byte size in `v8_stage_receipt.json`.
    Raises on ANY defect without publishing `out`.
    """
    _assert_confined_path(v8_work, allow_root=v8_work, context="validate_and_publish_stage_b:v8_work", check_forbidden=True)
    stage_rec_p = v8_work / "v8_stage_receipt.json"
    _assert_confined_path(stage_rec_p, allow_root=v8_work, context="validate_and_publish_stage_b:receipt", check_forbidden=True)
    if not stage_rec_p.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED Stage-B: missing required receipt {stage_rec_p}")
    stage_rec = json.loads(stage_rec_p.read_text(encoding="utf-8"))
    rec_inner = stage_rec.get("receipt") or {}
    sub_info = stage_rec.get("submission") or {}

    # 1. Pin exact v14 bundle identity & SHA-256 digest (rejects synthetic/legacy v13 receipts!)
    rec_bundle_ver = str(stage_rec.get("bundle_version") or rec_inner.get("bundle_version") or "").strip()
    if not rec_bundle_ver or not rec_bundle_ver.startswith("v14"):
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: expected v14 bundle_version, got {rec_bundle_ver!r} (rejecting non-v14/legacy receipt)"
        )
    if expected_bundle_version is not None and rec_bundle_ver != str(expected_bundle_version):
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: bundle_version={rec_bundle_ver!r} != expected {expected_bundle_version!r}"
        )
    rec_bundle_sha = str(stage_rec.get("bundle_sha256") or rec_inner.get("bundle_sha256") or "").strip().lower()
    if not _is_hex64(rec_bundle_sha):
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: receipt missing valid bundle_sha256 digest (got {rec_bundle_sha!r})"
        )
    if expected_bundle_sha256 is not None and rec_bundle_sha != str(expected_bundle_sha256).strip().lower():
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: bundle_sha256={rec_bundle_sha[:12]} != expected {str(expected_bundle_sha256)[:12]}"
        )

    # 2. Numeric & key integrity checks
    nan_scores = rec_inner.get("nan_scores")
    if nan_scores != 0:
        raise RuntimeError(f"FAIL-CLOSED Stage-B: expected nan_scores == 0, got {nan_scores!r}")
    dup_mk = sub_info.get("duplicate_metric_keys")
    if dup_mk != 0:
        raise RuntimeError(f"FAIL-CLOSED Stage-B: expected duplicate_metric_keys == 0, got {dup_mk!r}")
    sub_rows = int(sub_info.get("rows", 0))
    if sub_rows <= 0:
        raise RuntimeError(f"FAIL-CLOSED Stage-B: invalid submission row count {sub_info.get('rows')!r}")
    if expected_rows is not None and sub_rows != int(expected_rows):
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: submission rows={sub_rows} != expected sample rows={expected_rows}"
        )

    # 3. Full active-query coverage distinguishing processed-empty queries from dropped/unprocessed queries!
    issued_q = int(rec_inner.get("queries", -1))
    slot_q = stage_rec.get("slot_fill_queries")
    active_q_raw = stage_rec.get("active_queries", rec_inner.get("active_queries"))
    if active_q_raw is None:
        raise RuntimeError("FAIL-CLOSED Stage-B: receipt missing required active_queries accounting")
    active_q = int(active_q_raw)
    if active_q <= 0:
        raise RuntimeError(f"FAIL-CLOSED Stage-B: expected active_queries > 0, got {active_q!r}")

    active_qids = _parse_unique_qid_list(
        stage_rec.get("active_qids", rec_inner.get("active_qids")),
        label="active_qids",
    )
    upstream_processed_qids = _parse_unique_qid_list(
        stage_rec.get("upstream_processed_qids", rec_inner.get("upstream_processed_qids")),
        label="upstream_processed_qids",
    )
    upstream_empty_qids = _parse_unique_qid_list(
        stage_rec.get("upstream_empty_qids", rec_inner.get("upstream_empty_qids")),
        label="upstream_empty_qids",
    )
    declared_dropped_qids = _parse_unique_qid_list(
        stage_rec.get("dropped_qids", rec_inner.get("dropped_qids")),
        label="dropped_qids",
    )
    if declared_dropped_qids:
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: dropped/unprocessed active queries recorded in receipt "
            f"(count={len(declared_dropped_qids)}, qids={declared_dropped_qids[:10]})"
        )
    processed_qids = _parse_unique_qid_list(
        stage_rec.get("processed_qids", rec_inner.get("processed_qids")),
        label="processed_qids",
    )
    processed_empty_qids = _parse_unique_qid_list(
        stage_rec.get("processed_empty_qids", rec_inner.get("processed_empty_qids")),
        label="processed_empty_qids",
    )
    slot_fill_qids = _parse_unique_qid_list(stage_rec.get("slot_fill_qids"), label="slot_fill_qids")
    declared_empty_raw = stage_rec.get("processed_empty_queries", rec_inner.get("processed_empty_queries"))
    declared_nonempty_raw = stage_rec.get("nonempty_issued_queries", rec_inner.get("nonempty_issued_queries"))
    disp_raw_early = rec_inner.get("displacement_audit")
    disp_up_processed = _parse_unique_qid_list(
        disp_raw_early.get("upstream_processed_qids") if isinstance(disp_raw_early, dict) else None,
        label="displacement_audit.upstream_processed_qids",
    )

    if active_qids is not None:
        if len(active_qids) != active_q:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: len(active_qids)={len(active_qids)} != active_queries={active_q}"
            )
        if upstream_processed_qids is None:
            raise RuntimeError(
                "FAIL-CLOSED Stage-B: receipt supplies active_qids but is missing required upstream_processed_qids "
                "(recorded before issue_top25_from_scores padding)"
            )
        if processed_qids is None:
            raise RuntimeError(
                "FAIL-CLOSED Stage-B: receipt supplies active_qids but is missing required processed_qids"
            )
        active_set = set(active_qids)
        upstream_set = set(upstream_processed_qids)
        upstream_dropped = sorted(active_set - upstream_set)
        if upstream_dropped:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: upstream-dropped active queries detected before padding "
                f"(count={len(upstream_dropped)}, qids={upstream_dropped[:10]})"
            )
        if disp_up_processed is not None:
            disp_dropped = sorted(active_set - set(disp_up_processed))
            if disp_dropped:
                raise RuntimeError(
                    f"FAIL-CLOSED Stage-B: displacement_audit missed upstream active queries "
                    f"(count={len(disp_dropped)}, qids={disp_dropped[:10]})"
                )
        processed_set = set(processed_qids)
        dropped_qids = sorted(active_set - processed_set)
        if dropped_qids:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: dropped/unprocessed active queries detected "
                f"(count={len(dropped_qids)}, qids={dropped_qids[:10]})"
            )
        untracked_processed = sorted(processed_set - upstream_set)
        if untracked_processed:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: processed_qids contains queries absent from upstream_processed_qids "
                f"(count={len(untracked_processed)}, qids={untracked_processed[:10]})"
            )
        if slot_fill_qids is not None:
            if slot_q is not None and len(slot_fill_qids) != int(slot_q):
                raise RuntimeError(
                    f"FAIL-CLOSED Stage-B: len(slot_fill_qids)={len(slot_fill_qids)} != slot_fill_queries={slot_q}"
                )
            dropped_slot_qids = sorted(set(slot_fill_qids) - upstream_set)
            if dropped_slot_qids:
                raise RuntimeError(
                    f"FAIL-CLOSED Stage-B: dropped/unprocessed Stage-A slot_fill queries detected "
                    f"(count={len(dropped_slot_qids)}, qids={dropped_slot_qids[:10]})"
                )
        if processed_empty_qids is None:
            if declared_empty_raw is not None and int(declared_empty_raw) > 0:
                raise RuntimeError(
                    "FAIL-CLOSED Stage-B: processed_empty_queries > 0 requires explicit processed_empty_qids list"
                )
            processed_empty_qids = []
        invalid_empty_qids = sorted(set(processed_empty_qids) - upstream_set)
        if invalid_empty_qids:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: processed_empty_qids contains queries not in upstream_processed_qids: "
                f"{invalid_empty_qids[:10]}"
            )
        if upstream_empty_qids is not None:
            invalid_up_empty = sorted(set(upstream_empty_qids) - upstream_set)
            if invalid_up_empty:
                raise RuntimeError(
                    f"FAIL-CLOSED Stage-B: upstream_empty_qids not in upstream_processed_qids: {invalid_up_empty[:10]}"
                )
            if set(processed_empty_qids) != set(upstream_empty_qids):
                raise RuntimeError(
                    f"FAIL-CLOSED Stage-B: processed_empty_qids={processed_empty_qids[:10]} != "
                    f"upstream_empty_qids={upstream_empty_qids[:10]}"
                )
        n_processed = len(processed_qids)
        n_processed_empty = len(processed_empty_qids)
        if declared_empty_raw is not None and int(declared_empty_raw) != n_processed_empty:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: processed_empty_queries={declared_empty_raw} != len(processed_empty_qids)={n_processed_empty}"
            )
        if declared_nonempty_raw is not None:
            nonempty_q = int(declared_nonempty_raw)
        else:
            nonempty_q = (issued_q - n_processed_empty) if issued_q == n_processed else issued_q
        if nonempty_q < 0 or (nonempty_q + n_processed_empty) != n_processed:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: inconsistent query partition nonempty_issued_queries={nonempty_q} + "
                f"processed_empty_queries={n_processed_empty} != processed_queries={n_processed}"
            )
        if slot_q is not None and n_processed < int(slot_q):
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: incomplete Stage-B coverage processed_queries={n_processed} < slot_fill_queries={slot_q}"
            )
    else:
        if (
            processed_qids is not None
            or processed_empty_qids is not None
            or upstream_processed_qids is not None
            or upstream_empty_qids is not None
        ):
            raise RuntimeError(
                "FAIL-CLOSED Stage-B: processed_qids/upstream_processed_qids/empty_qids require matching active_qids"
            )
        if declared_empty_raw is not None and int(declared_empty_raw) > 0:
            raise RuntimeError(
                "FAIL-CLOSED Stage-B: processed_empty_queries > 0 requires explicit active_qids and upstream_processed_qids"
            )
        if issued_q <= 0:
            raise RuntimeError(f"FAIL-CLOSED Stage-B: expected issued queries > 0, got {issued_q!r}")
        if issued_q < active_q:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: incomplete active-query coverage issued_queries={issued_q} < active_queries={active_q}"
            )
        if slot_q is not None and issued_q < int(slot_q):
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: incomplete Stage-B coverage issued_queries={issued_q} < slot_fill_queries={slot_q}"
            )
        n_processed = issued_q
        n_processed_empty = 0
        nonempty_q = issued_q

    # 4. Require explicit v14 displacement_audit + pass2_v14 telemetry
    disp = rec_inner.get("displacement_audit")
    if not isinstance(disp, dict) or disp.get("policy_enabled") is not True:
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: receipt missing enabled v14 displacement_audit (got {disp!r})"
        )
    for req_audit_k in ("mean_at_25", "rank1_rates", "old_writer_retention"):
        if not isinstance(disp.get(req_audit_k), dict):
            raise RuntimeError(f"FAIL-CLOSED Stage-B: displacement_audit missing required section {req_audit_k!r}")
    disp_n_q = int(disp.get("n_queries", -1))
    min_disp_q = active_q - n_processed_empty
    if disp_n_q < min_disp_q:
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: displacement_audit.n_queries={disp_n_q} < expected processed non-empty queries={min_disp_q} "
            f"(active_queries={active_q}, processed_empty_queries={n_processed_empty})"
        )

    p2_tel = rec_inner.get("pass2_v14")
    if expect_pass2:
        if not isinstance(p2_tel, dict) or not p2_tel:
            raise RuntimeError("FAIL-CLOSED Stage-B: receipt missing required pass2_v14 telemetry")
        if "gate" not in p2_tel and "source" not in p2_tel:
            raise RuntimeError(
                f"FAIL-CLOSED Stage-B: pass2_v14 telemetry missing 'gate' or 'source' summary: {sorted(p2_tel)}"
            )
        if isinstance(p2_tel.get("gate"), dict):
            gate_total = int(p2_tel["gate"].get("n_total", -1))
            if gate_total < active_q:
                raise RuntimeError(
                    f"FAIL-CLOSED Stage-B: pass2_v14.gate.n_total={gate_total} < active_queries={active_q}"
                )

    # Total rows legitimately receiving bounded FALLBACK ("CCO"):
    #   unreadable molecules dropped before Stage-A (sub_rows - active_q)
    #   + processed-empty active queries with 0 valid nominees (n_processed_empty)
    #   == sub_rows - nonempty_q (when processed_qids == active_qids)
    total_fallback_rows = max(0, sub_rows - nonempty_q)
    const_cco = sub_info.get("const_cco_rows")
    if const_cco is None:
        raise RuntimeError("FAIL-CLOSED Stage-B: receipt missing required submission.const_cco_rows accounting")
    if int(const_cco) > total_fallback_rows:
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: const_cco_rows={const_cco} exceeds fallback rows={total_fallback_rows} "
            f"(sub_rows={sub_rows}, nonempty_issued_queries={nonempty_q}, processed_empty_queries={n_processed_empty})"
        )
    max_unreadable = max(5, int(math.ceil(0.05 * sub_rows)))
    if total_fallback_rows > max_unreadable:
        raise RuntimeError(
            f"FAIL-CLOSED Stage-B: too many fallback/unissued queries ({total_fallback_rows} > {max_unreadable}; "
            f"sub_rows={sub_rows}, nonempty_issued_queries={nonempty_q}, processed_empty_queries={n_processed_empty})"
        )
    sub_sha = str(sub_info.get("sha256", ""))
    sub_bytes = int(sub_info.get("bytes", -1))

    candidate_csv = v8_work / "out/submission.csv"
    _assert_confined_path(candidate_csv, allow_root=v8_work, context="validate_and_publish_stage_b:submission.csv", check_forbidden=True)
    atomic_publish(candidate_csv, out, sub_sha, sub_bytes)
    note(
        ledger,
        "reached",
        "v14_specworld_clean_issuer",
        wall_s=stage_rec.get("wall_s"),
        devices=stage_rec.get("devices"),
        bundle_version=rec_bundle_ver,
        bundle_sha256=rec_bundle_sha,
        issued_queries=nonempty_q,
        processed_queries=n_processed,
        processed_empty_queries=n_processed_empty,
        active_queries=active_q,
        const_cco_rows=int(const_cco),
    )
    if not rerun:
        shutil.copy2(stage_rec_p, WORK / "v8_stage_receipt.json")
    stamp(f"v14-specworld-clean-issuer published (FAIL-CLOSED verified): wall={stage_rec.get('wall_s')}s sub={json.dumps(sub_info)}")
    return stage_rec


def run_v8_release_stage(
    *,
    writer: Path,
    work: Path,
    sample: Path,
    out: Path,
    workers: int,
    ledger: Path,
    rerun: bool,
) -> dict:
    """Run Stage B (`v13-v8contract-cleanlib`) FAIL-CLOSED. Never falls back to publishing `fsi-fix`."""
    earlier_fallbacks = [e["stage"] for e in events(ledger) if e.get("event") in ("fell_back", "raised")]
    if earlier_fallbacks:
        raise RuntimeError(f"FAIL-CLOSED Stage-B: refusing to publish because Stage-A fell back: {earlier_fallbacks}")

    v8_marker = find(V8_RELEASE)
    v7_marker = find(V7_PACKAGE)
    assert v8_marker is not None and v7_marker is not None
    v8_root = v8_marker.parent
    v7_root = v7_marker.parent
    _assert_confined_discovered_marker(v8_marker, allow_root=v8_root, context="run_v8_release_stage:v8_marker")
    _assert_confined_discovered_marker(v7_marker, allow_root=v7_root, context="run_v8_release_stage:v7_marker")
    verify(v8_root, "v14-specworld-clean-issuer bundle")
    v8_header = json.loads(v8_marker.read_text())
    validate_v14_release_bundle(
        v8_root,
        v8_header,
        v7_root=v7_root,
        context="run_v8_release_stage",
    )
    stamp(
        "v13-v8contract bundle verified: "
        + json.dumps(
            {
                k: v8_header[k]
                for k in (
                    "bundle_name",
                    "bundle_version",
                    "git_head",
                    "no_fwd40",
                    "fwd5_latent_ce",
                    "e2e_tta_mode",
                    "e2e_v2_tta_mode",
                    "e2e_max_candidates",
                    "max_scans",
                )
                if k in v8_header
            }
        )
    )

    v7_files_manifest = json.loads(v7_marker.read_text()).get("files", {})
    artifact_manifest = build_stage_b_artifact_manifest(v8_header, v7_manifest=v7_files_manifest)
    pkg_local, v8_local = localize_v8_assets(
        v7_root, v8_root, v8_header=v8_header, artifact_manifest=artifact_manifest
    )
    v8_work = TREE / "v8"
    v8_src = v8_local / "src"
    budget_s = LIMIT_S - 20 * 60 - (time.monotonic() - START)
    if budget_s < 600:
        raise TimeoutError(f"FAIL-CLOSED Stage-B: insufficient time budget ({budget_s:.0f}s left)")

    bundle_rel = str(v8_header.get("bundle_relpath") or "model_bundle.json")
    bundle_local_p = _assert_confined_manifest_member(v8_local, bundle_rel, what="run_v8_release_stage:bundle")
    bundle_local_bytes = bundle_local_p.read_bytes()
    expected_bundle_sha = hashlib.sha256(bundle_local_bytes).hexdigest()
    bundle_local_obj = json.loads(bundle_local_bytes.decode("utf-8"))
    expected_bundle_ver = str(bundle_local_obj.get("version") or v8_header.get("bundle_version") or "")
    expect_pass2 = bool((bundle_local_obj.get("displacement_policy") or {}).get("pass2_enabled", True))

    sf_w_path = _resolve_slot_fill_weights_path(v8_header, v8_local, writer_root=writer)
    cmd = _build_v8_stage_cmd(
        v8_local=v8_local,
        v8_header=v8_header,
        pkg_local=pkg_local,
        writer_work=work,
        tree_dir=TREE,
        slot_fill_weights=sf_w_path,
        sample=sample,
        v8_work=v8_work,
        workers=workers,
        artifact_manifest=artifact_manifest,
    )
    env = {
        **os.environ,
        "CASMI_SRC": str(v8_src),
        "PYTHONPATH": str(v8_src),
        "CASMI_CACHE_ROOT": str(TREE / "data/cache"),
        "NUMBA_CACHE_DIR": str(v8_work / "numba"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CASMI_RECOMPILE_FAIL": "0",
        "TORCHINDUCTOR_COMPILE_THREADS": "2",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    print("+", *cmd, flush=True)
    stamp(f"v13-v8contract Stage-B deadline budget: {budget_s:.0f}s")
    proc = subprocess.Popen(cmd, cwd=TREE, env=env, start_new_session=True)
    try:
        rc = proc.wait(timeout=budget_s)
    except subprocess.TimeoutExpired as exc:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        raise TimeoutError(f"FAIL-CLOSED Stage-B: exceeded {budget_s:.0f}s safety budget") from exc
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

    return validate_and_publish_stage_b(
        v8_work=v8_work,
        out=out,
        ledger=ledger,
        rerun=rerun,
        expected_rows=len(_read_csv_header_and_ids(sample)[1]),
        expected_bundle_version=expected_bundle_ver,
        expected_bundle_sha256=expected_bundle_sha,
        expect_pass2=expect_pass2,
    )


def main() -> None:
    stub_required = _parse_commit_stub_required_flag()
    rerun = _parse_rerun_flag()

    # Wrap discovery + commit-stub preflight in a hard 60s SIGALRM on billed non-rerun commits
    with _stub_deadline(0 if rerun else COMMIT_STUB_DEADLINE_S):
        allow_fb = rerun
        test = find("test.parquet", allow_recursive_fallback=allow_fb)
        assert test is not None
        assets = find("casmi-assets.json", allow_recursive_fallback=allow_fb).parent  # type: ignore[union-attr]
        overlay = find("casmi-overlay.json", allow_recursive_fallback=allow_fb).parent  # type: ignore[union-attr]
        writer = find("casmi-writer.json", allow_recursive_fallback=allow_fb).parent  # type: ignore[union-attr]
        check = find("casmi-ranked.json", required=False, allow_recursive_fallback=False)
        archive = find(WRITER_COMPILER_MANIFEST, required=False, allow_recursive_fallback=False)
        if archive is not None:
            _validate_writer_compiler_archive(archive, input_root=INPUT, context="main:writer_compiler_archive")
        marker = find("casmi-probe.json", required=False, allow_recursive_fallback=False)
        if marker is not None:
            _assert_confined_discovered_marker(marker, input_root=INPUT, context="main:casmi-probe.json")
        probe = None if marker is None else json.loads(marker.read_text())["probe"]
        token = find(TOKEN_PROBE, required=False, allow_recursive_fallback=False)
        if (probe is not None or token is not None) and check is not None:
            raise ValueError("a probe cuts a submission; a writer-stage check writes none")
        isomers_marker = find(ISOMERS, required=False, allow_recursive_fallback=False)
        v8_marker = find(V8_RELEASE, required=False, allow_recursive_fallback=False)
        v7_marker = find(V7_PACKAGE, required=False, allow_recursive_fallback=False)
        runtime_marker = find(RUNTIME, required=False, allow_recursive_fallback=False)

        raw_v8 = v8_marker.parent if v8_marker is not None else None
        if v8_marker is not None:
            _assert_confined_discovered_marker(v8_marker, input_root=INPUT, context=f"main:{V8_RELEASE}")
        raw_v8_header = json.loads(v8_marker.read_text()) if v8_marker is not None and v8_marker.is_file() else None
        sample = test.parent / "sample_submission.csv"
        _assert_confined_discovered_marker(sample, input_root=INPUT, context="main:sample_submission.csv")

        if (
            run_commit_stub_preflight(
                raw_test=test,
                raw_sample=sample,
                raw_assets=assets,
                raw_overlay=overlay,
                raw_writer=writer,
                raw_v8=raw_v8,
                v8_header=raw_v8_header,
                v7_marker=v7_marker,
                runtime_marker=runtime_marker,
                isomers_marker=isomers_marker,
                check=check,
                probe=probe,
                token=token,
                out_dir=WORK,
                stub_required=stub_required,
            )
            is not None
        ):
            return

    # Full scoring rerun path (or explicit CASMI_COMMIT_STUB_ONLY=0 rehearsal):
    # Enforce the EXACT same shared v14 identity & FormulaHead index check BEFORE Stage-A!
    if raw_v8 is None or raw_v8_header is None:
        raise FileNotFoundError("rerun entry: required v14 release bundle (casmi-v8-release.json) is missing")
    for b_name, b_root in (("assets", assets), ("overlay", overlay), ("writer", writer)):
        _assert_confined_path(b_root, allow_root=b_root, context=f"rerun entry:{b_name}", check_forbidden=True)
        rel_man = b_root / "casmi-release.json"
        if os.path.islink(rel_man) or rel_man.exists():
            _assert_confined_path(
                rel_man,
                allow_root=b_root,
                context=f"rerun entry:{b_name}:casmi-release.json",
                check_forbidden=True,
            )
    validate_v14_release_bundle(
        raw_v8,
        raw_v8_header,
        v7_root=v7_marker.parent if v7_marker is not None else None,
        context="rerun entry",
    )
    verify(writer, "writer release")
    writer_hdr_p = writer / "casmi-writer.json"
    _assert_confined_path(writer_hdr_p, allow_root=writer, context="main:casmi-writer.json", check_forbidden=True)
    header = json.loads(writer_hdr_p.read_text())
    wheels = _collect_confined_wheels(assets)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
    install_runtime()

    source = stage_rerun_payloads(assets, overlay, writer, TREE)
    overlay_hdr_p = overlay / "casmi-overlay.json"
    _assert_confined_path(overlay_hdr_p, allow_root=overlay, context="main:casmi-overlay.json", check_forbidden=True)
    w1_header = json.loads(overlay_hdr_p.read_text())
    mode = w1_header["mode"]
    workers = int(os.environ.get("CASMI_WORKERS", min(len(os.sched_getaffinity(0)), 8)))
    compiler = writer / "compile_cache.py"
    _assert_confined_path(compiler, allow_root=writer, context="main:compile_cache.py", check_forbidden=True)
    work, keep = TREE / "writer/work", WORK / "writer"
    writer_env: dict[str, str] = {}
    if archive is not None:
        if not compiler.is_file():
            raise ValueError("attached compiler archive requires a writer bundle with compile_cache.py")
        archive_root = _validate_writer_compiler_archive(
            archive, input_root=INPUT, context="main:writer_compiler_handoff"
        )
        writer_env["CASMI_WRITER_COMPILER_ARCHIVE"] = str(archive_root)
    print("W1:", overlay, "mode:", mode, "writer:", json.dumps(header), "rerun:", rerun, flush=True)

    def run(*args: object, path: Path = TREE / "src", module: bool = True, extra_env: dict | None = None) -> None:
        print("+", *args, flush=True)
        subprocess.run(
            [sys.executable, *(["-m"] if module else []), *map(str, args)],
            check=True,
            cwd=TREE,
            env={**os.environ, **writer_env, **(extra_env or {}), "PYTHONPATH": str(path)},
        )

    out = WORK / "submission.csv"
    out.unlink(missing_ok=True)  # FAIL-CLOSED: never leave a stale CSV in WORK
    stage_a_out = TREE / "writer/stage_a_submission.csv"
    stage_a_out.parent.mkdir(parents=True, exist_ok=True)

    ledger = TREE / "ledger.jsonl"
    ledger.unlink(missing_ok=True)
    writer_env[LEDGER] = str(ledger)

    mirroring, catalogue = start_mirror(
        inverse_catalogue_env(w1_header, overlay, assets),
        test,
        TREE,
        assets=assets,
        overlay=overlay,
    )
    isomers = mount_isomers(TREE, after=mirroring, assets=assets, overlay=overlay)
    hardened = harden(test, TREE / "hardened/test.parquet")
    run("casmi.data.test_set", "--src", hardened)
    stamp("test set converted")
    mount_entropy_reference(w1_header, overlay, assets, TREE)
    if mirroring is not None:
        mirroring.join()

    # Stage A writes ONLY to TREE/writer/stage_a_submission.csv (never WORK/submission.csv!)
    run(
        writer / "w1.py",
        "--release", writer,
        "--source", source,
        "--test", TREE / "data/test",
        "--work", work,
        "--workers", workers,
        *([] if probe is None else ["--probe", probe]),
        *([] if rerun else ["--keep", keep]),
        "--",
        "--mode", mode,
        "--sample", sample,
        "--workers", workers,
        "--out", stage_a_out,
        module=False,
        extra_env={**catalogue},
    )
    stamp("Stage-A (fsi-fix) complete; starting FAIL-CLOSED Stage-B (v14-specworld-clean-issuer)")
    run_v8_release_stage(
        writer=writer,
        work=work,
        sample=sample,
        out=out,
        workers=workers,
        ledger=ledger,
        rerun=rerun,
    )
    if isomers is not None and isomers.is_alive():
        stamp("isomers catalogue: still copying when the pipeline ended")


if __name__ == "__main__":
    main()
