from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import importlib.util
import json
import keyword
import math
import multiprocessing as mp
import os
import resource
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

MANIFEST_NAME = "casmi-release.json"
SCHEMA = "casmi.release.v1"
FALLBACK_SMILES = "CCO"
DEFAULT_SHARD_TIMEOUT_S = 28800.0
DEFAULT_SOFT_DEADLINE_S = 23400.0
DEFAULT_COMMIT_TIMEOUT_S = 900.0
BAD_SMILES_TOKENS = frozenset({"nan", "none", "null", "inf", "-inf"})


def _sha256(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            total += len(chunk)
    return total, h.hexdigest()


def verify_bundle(bundle: Path) -> dict:
    manifest_path = bundle / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"unsupported release schema: {manifest.get('schema')}")
    serve = manifest.get("serve") or {}
    entry = serve.get("entrypoint")
    if not isinstance(entry, str) or not entry or not all(
        part.isidentifier() and not keyword.iskeyword(part) for part in entry.split(".")
    ):
        raise ValueError(f"manifest has invalid serve.entrypoint: {entry!r}")
    files = manifest.get("files") or {}
    for rel, spec in files.items():
        path = bundle / rel
        if not path.is_file():
            if rel == "src.tar.gz" and ((bundle / "src/casmi").is_dir() or (bundle / "src/src/casmi").is_dir()):
                continue
            raise FileNotFoundError(f"missing staged file: {rel}")
        size, digest = _sha256(path)
        if size != spec["bytes"] or digest != spec["sha256"]:
            raise ValueError(f"integrity mismatch for {rel}")
    return manifest


def _find_all(root: Path, filename: str) -> list[Path]:
    if (root / filename).is_file():
        return [root / filename]
    found: dict[Path, Path] = {}
    if root.is_dir():
        seen_dirs: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            st = os.stat(dirpath)
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames.clear()
                continue
            seen_dirs.add(key)
            dirnames.sort()
            if filename in filenames:
                p = Path(dirpath) / filename
                if p.is_file():
                    found.setdefault(p.resolve(), p)
    return list(found.values())


def _find_unique(root: Path, filename: str) -> Path:
    hits = _find_all(root, filename)
    if len(hits) != 1:
        raise FileNotFoundError(f"expected 1 {filename} under {root}, found {len(hits)}")
    return hits[0]


def discover_bundle(input_root: Path) -> Path:
    candidates = _find_all(input_root, MANIFEST_NAME)
    valid: list[Path] = []
    for p in candidates:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and data.get("schema") == SCHEMA and isinstance(data.get("serve"), dict):
            valid.append(p)
    if len(valid) != 1:
        raise FileNotFoundError(f"expected 1 {SCHEMA} {MANIFEST_NAME} under {input_root}, found {len(valid)} (of {len(candidates)} total)")
    return valid[0].parent


def prepare_runtime(bundle: Path, work: Path) -> tuple[Path, Path | None]:
    src_dir = work / "src"
    if src_dir.exists():
        shutil.rmtree(src_dir)
    src_tar = bundle / "src.tar.gz"
    if src_tar.is_file():
        src_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(src_tar, "r:gz") as tf:
            tf.extractall(src_dir, filter="data")
        nested = src_dir / "src"
        if (nested / "casmi").is_dir():
            src_dir = nested
    elif (bundle / "src").is_dir():
        shutil.copytree(bundle / "src", src_dir)
        nested = src_dir / "src"
        if (nested / "casmi").is_dir():
            src_dir = nested
    else:
        raise FileNotFoundError("bundle has neither src.tar.gz nor src/")

    wheels = sorted((bundle / "wheels").glob("*.whl")) if (bundle / "wheels").is_dir() else []
    wheels_site: Path | None = None
    if wheels:
        wheels_site = work / "wheels_site"
        if wheels_site.exists():
            shutil.rmtree(wheels_site)
        wheels_site.mkdir(parents=True, exist_ok=True)
        wheel_args = [str(w) for w in wheels]
        if importlib.util.find_spec("pip") is not None:
            cmd = [
                sys.executable, "-m", "pip", "install",
                "--no-deps", "--no-index", "--no-compile", "--no-cache-dir",
                "--disable-pip-version-check", "--quiet",
                "--target", str(wheels_site), *wheel_args,
            ]
        elif shutil.which("uv"):
            cmd = [
                "uv", "pip", "install",
                "--python", sys.executable, "--no-deps", "--no-index",
                "--target", str(wheels_site), *wheel_args,
            ]
        else:
            raise RuntimeError("neither pip nor uv available to install staged wheels")
        subprocess.run(cmd, check=True)
    return src_dir, wheels_site


def _visible_gpus(gpus: int | None) -> list[str]:
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpus is not None:
        if gpus <= 0:
            return []
        if env_vis is not None:
            avail = [d.strip() for d in env_vis.split(",") if d.strip()]
            if avail:
                return avail[:gpus]
        return [str(i) for i in range(gpus)]
    if env_vis is not None:
        return [d.strip() for d in env_vis.split(",") if d.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10, check=True).stdout
        n = sum(1 for line in out.splitlines() if line.strip().startswith("GPU "))
        return [str(i) for i in range(n)]
    except Exception:
        return []


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        with contextlib.suppress(OSError):
            proc.kill()


def _format_rc(rc: int) -> str:
    if rc < 0:
        try:
            name = signal.Signals(-rc).name
            return f"signal {-rc} ({name})"
        except ValueError:
            return f"signal {-rc}"
    return f"code {rc}"


def _wait_proc_rusage(proc: subprocess.Popen, timeout_s: float | None) -> tuple[int, float]:
    scale = 1.0 / (1024.0 * 1024.0) if sys.platform == "darwin" else 1.0 / 1024.0
    if not hasattr(os, "wait4"):
        rc = proc.wait(timeout=timeout_s)
        return rc, 0.0
    if timeout_s is None:
        _, status, ru = os.wait4(proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        proc.returncode = rc
        return rc, round(float(ru.ru_maxrss) * scale, 1)
    deadline = time.monotonic() + timeout_s
    step = 0.01
    while True:
        pid, status, ru = os.wait4(proc.pid, os.WNOHANG)
        if pid != 0:
            rc = os.waitstatus_to_exitcode(status)
            proc.returncode = rc
            return rc, round(float(ru.ru_maxrss) * scale, 1)
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise subprocess.TimeoutExpired(proc.args, timeout_s)
        time.sleep(min(step, rem))
        step = min(0.05, step * 1.5)


class _ShardTracker:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active: set[subprocess.Popen] = set()
        self._cancelled = False

    def run(
        self,
        cmd: list[str],
        env: dict[str, str],
        timeout_s: float | None,
        *,
        log_path: Path | None = None,
        label: str = "shard",
    ) -> tuple[float, float]:
        t0 = time.monotonic()
        with self._lock:
            if self._cancelled:
                raise RuntimeError(f"{label} cancelled before start")

        io_lock = threading.Lock()
        tail: deque[str] = deque(maxlen=60)
        log_fh = log_path.open("w", encoding="utf-8") if log_path is not None else None
        proc: subprocess.Popen | None = None
        reader: threading.Thread | None = None

        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                if self._cancelled:
                    _kill_group(proc)
                    with contextlib.suppress(Exception):
                        proc.wait(timeout=5)
                    raise RuntimeError(f"{label} cancelled during start")
                self._active.add(proc)

            def _pump() -> None:
                nonlocal log_fh
                assert proc is not None and proc.stdout is not None
                try:
                    for line in proc.stdout:
                        with io_lock:
                            tail.append(line.rstrip("\n"))
                            if log_fh is not None:
                                try:
                                    log_fh.write(line)
                                except OSError:
                                    with contextlib.suppress(OSError):
                                        log_fh.close()
                                    log_fh = None
                        with contextlib.suppress(OSError):
                            sys.stderr.write(f"[{label}] {line}")
                            sys.stderr.flush()
                finally:
                    with contextlib.suppress(Exception):
                        proc.stdout.close()

            reader = threading.Thread(target=_pump, daemon=True)
            reader.start()

            rc, os_rss_mb = _wait_proc_rusage(proc, timeout_s)
            reader.join(timeout=5.0)
            elapsed = time.monotonic() - t0
            if rc != 0:
                with io_lock:
                    excerpt = "\n".join(list(tail)[-40:])
                msg = (
                    f"{label} exited with {_format_rc(rc)} after {elapsed:.1f}s: {' '.join(cmd)}"
                    + (f"\n--- {label} tail ---\n{excerpt}" if excerpt else "")
                )
                print(msg, flush=True)
                raise RuntimeError(msg)
            return elapsed, os_rss_mb
        except subprocess.TimeoutExpired as exc:
            if proc is not None:
                _kill_group(proc)
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5)
            if reader is not None:
                reader.join(timeout=2.0)
            elapsed = time.monotonic() - t0
            with io_lock:
                excerpt = "\n".join(list(tail)[-40:])
            raise RuntimeError(
                f"{label} timed out after {elapsed:.1f}s (limit {timeout_s}s): {' '.join(cmd)}"
                + (f"\n--- {label} tail ---\n{excerpt}" if excerpt else "")
            ) from exc
        except BaseException:
            if proc is not None and proc.returncode is None:
                _kill_group(proc)
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5)
            if reader is not None:
                reader.join(timeout=2.0)
            raise
        finally:
            if proc is not None:
                if proc.stdout is not None and reader is None:
                    with contextlib.suppress(Exception):
                        proc.stdout.close()
                with self._lock:
                    self._active.discard(proc)
            with io_lock:
                if log_fh is not None:
                    with contextlib.suppress(OSError):
                        log_fh.close()
                    log_fh = None

    def cancel_all(self) -> None:
        with self._lock:
            self._cancelled = True
            procs = list(self._active)
        for proc in procs:
            _kill_group(proc)


@contextlib.contextmanager
def _install_signal_cleanup(tracker: _ShardTracker):
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)

    def _handler(signum, _frame):
        tracker.cancel_all()
        raise RuntimeError(f"interrupted by signal {signum}")

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)


def _read_sample_ids(sample_csv: Path) -> list[str]:
    with sample_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:2] != ["molecule_id", "smiles"]:
            raise ValueError(f"unexpected sample header: {header}")
        ids: list[str] = []
        seen: set[str] = set()
        for row in reader:
            if not row:
                continue
            if len(row) < 2:
                raise ValueError(f"malformed sample row in {sample_csv}: {row!r}")
            mid = row[0]
            if not mid:
                raise ValueError(f"empty molecule_id in {sample_csv}")
            if mid in seen:
                raise ValueError(f"duplicate molecule_id in {sample_csv}: {mid!r}")
            seen.add(mid)
            ids.append(mid)
    if not ids:
        raise ValueError(f"empty sample submission: {sample_csv}")
    return ids


def _validate_smiles_field(mid: str, raw: str) -> str:
    if not raw or not raw.strip():
        raise ValueError(f"empty prediction for {mid}")
    parts = raw.split(";")
    if not (1 <= len(parts) <= 25):
        raise ValueError(f"invalid prediction count ({len(parts)}) for {mid}")
    seen: set[str] = set()
    for p in parts:
        if not p or p != p.strip() or any(ch.isspace() for ch in p) or "," in p:
            raise ValueError(f"malformed SMILES token {p!r} for {mid}")
        if p.lower() in BAD_SMILES_TOKENS:
            raise ValueError(f"invalid sentinel SMILES token {p!r} for {mid}")
        if p in seen:
            raise ValueError(f"duplicate SMILES token {p!r} for {mid}")
        seen.add(p)
    return ";".join(parts)


def _read_pred_csv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:2] != ["molecule_id", "smiles"]:
            raise ValueError(f"unexpected prediction header in {path}: {header}")
        for row in reader:
            if not row:
                continue
            if len(row) < 2:
                raise ValueError(f"malformed prediction row in {path}: {row!r}")
            mid, smi = row[0], row[1]
            if mid in out:
                raise ValueError(f"duplicate molecule_id {mid!r} in {path}")
            out[mid] = _validate_smiles_field(mid, smi)
    return out


_NONMETAL_Z = frozenset({1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 51, 52, 53, 54, 85, 86})


def _make_rd_skel():
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolHash
    except Exception:
        return None
    RDLogger.DisableLog("rdApp.*")

    def _rd_skel(smi: str) -> str | int:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return 0
        Chem.RemoveStereochemistry(mol)
        metal_bonds = [
            (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            for b in mol.GetBonds()
            if b.GetBeginAtom().GetAtomicNum() not in _NONMETAL_Z or b.GetEndAtom().GetAtomicNum() not in _NONMETAL_Z
        ]
        if metal_bonds:
            rw = Chem.RWMol(mol)
            for i, j in metal_bonds:
                rw.RemoveBond(i, j)
            mol = rw.GetMol()
        if any(a.GetIsotope() for a in mol.GetAtoms()):
            rw = Chem.RWMol(mol)
            for a in rw.GetAtoms():
                a.SetIsotope(0)
            mol = Chem.RemoveHs(rw.GetMol(), sanitize=False)
        return rdMolHash.MolHash(mol, rdMolHash.HashFunction.ElementGraph)

    return _rd_skel


def _load_metric_key_fns(src_dir: Path | None = None):
    added_path: str | None = None
    try:
        try:
            from casmi.core.chem import metric_key as mk_fn
        except Exception:
            if src_dir is not None and str(src_dir) not in sys.path:
                added_path = str(src_dir)
                sys.path.insert(0, added_path)
                from casmi.core.chem import metric_key as mk_fn
            else:
                raise
        try:
            from casmi.core.structure.skeleton import skeleton_digest as skel_fn
        except Exception:
            skel_fn = _make_rd_skel()
        return mk_fn, skel_fn
    except Exception:
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem.MolStandardize import rdMolStandardize

            RDLogger.DisableLog("rdApp.*")
            taut = rdMolStandardize.TautomerEnumerator()

            def _rd_mk(smi: str) -> str | None:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    return None
                Chem.RemoveStereochemistry(mol)
                try:
                    return Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] or None
                except (ValueError, RuntimeError):
                    return None

            return _rd_mk, _make_rd_skel()
        except Exception:
            return None
    finally:
        if added_path is not None:
            with contextlib.suppress(ValueError):
                sys.path.remove(added_path)


def _rd_skel_chunk(smis: list[str]) -> list[object]:
    skel_fn = _make_rd_skel()
    if skel_fn is None:
        return [0] * len(smis)
    out: list[object] = []
    for s in smis:
        try:
            sk = skel_fn(s)
        except Exception:
            sk = 0
        out.append(sk if sk else 0)
    return out


def _rd_mk_chunk(smis: list[str]) -> list[str | None]:
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except Exception:
        return [None] * len(smis)
    RDLogger.DisableLog("rdApp.*")
    taut = rdMolStandardize.TautomerEnumerator()
    out: list[str | None] = []
    for smi in smis:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append(None)
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            out.append(Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] or None)
        except (ValueError, RuntimeError):
            out.append(None)
    return out


@contextlib.contextmanager
def _with_src_dir(src_dir: Path | None):
    added_sys: str | None = None
    prev_pypath: str | None = None
    changed_env = False
    if src_dir is not None:
        sd = str(src_dir)
        if sd not in sys.path:
            added_sys = sd
            sys.path.insert(0, sd)
        prev_pypath = os.environ.get("PYTHONPATH")
        cur_parts = prev_pypath.split(os.pathsep) if prev_pypath else []
        if sd not in cur_parts:
            os.environ["PYTHONPATH"] = f"{sd}{os.pathsep}{prev_pypath}" if prev_pypath else sd
            changed_env = True
    try:
        yield
    finally:
        if changed_env:
            if prev_pypath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = prev_pypath
        if added_sys is not None:
            with contextlib.suppress(ValueError):
                sys.path.remove(added_sys)


def _batch_skeletons(uniq_smis: list[str], skel_fn, src_dir: Path | None, workers: int) -> dict[str, object]:
    n = len(uniq_smis)
    if n >= 512 and workers > 1:
        chunk_fn = None
        use_u64 = False
        with _with_src_dir(src_dir):
            if getattr(skel_fn, "__module__", "") == "casmi.core.structure.skeleton":
                try:
                    from casmi.core.chem import _skeleton_column

                    chunk_fn = _skeleton_column
                    use_u64 = True
                except Exception:
                    chunk_fn = None
            elif getattr(skel_fn, "__name__", "") == "_rd_skel":
                chunk_fn = _rd_skel_chunk
            if chunk_fn is not None:
                try:
                    step = max(128, (n + workers * 4 - 1) // (workers * 4))
                    chunks = [uniq_smis[i : i + step] for i in range(0, n, step)]
                    ctx = mp.get_context("forkserver")
                    with ProcessPoolExecutor(max_workers=min(workers, len(chunks)), mp_context=ctx) as ex:
                        parts = list(ex.map(chunk_fn, chunks))
                    vals: list[object] = []
                    if use_u64:
                        for arr in parts:
                            vals.extend(int(v) for v in arr.tolist())
                    else:
                        for part in parts:
                            vals.extend(part)
                    return dict(zip(uniq_smis, vals, strict=True))
                except Exception:
                    pass
    out: dict[str, object] = {}
    for s in uniq_smis:
        try:
            sk = skel_fn(s)
        except Exception:
            sk = 0
        out[s] = sk if sk else 0
    return out


def _batch_metric_keys(uniq_smis: list[str], mk_fn, src_dir: Path | None, workers: int) -> dict[str, str | None]:
    n = len(uniq_smis)
    if n >= 512 and workers > 1:
        chunk_fn = None
        use_bytes = False
        with _with_src_dir(src_dir):
            if getattr(mk_fn, "__module__", "") == "casmi.core.chem":
                try:
                    from casmi.core.chem import _key_column

                    chunk_fn = _key_column
                    use_bytes = True
                except Exception:
                    chunk_fn = None
            elif getattr(mk_fn, "__name__", "") == "_rd_mk":
                chunk_fn = _rd_mk_chunk
            if chunk_fn is not None:
                try:
                    step = max(128, (n + workers * 4 - 1) // (workers * 4))
                    chunks = [uniq_smis[i : i + step] for i in range(0, n, step)]
                    ctx = mp.get_context("forkserver")
                    with ProcessPoolExecutor(max_workers=min(workers, len(chunks)), mp_context=ctx) as ex:
                        parts = list(ex.map(chunk_fn, chunks))
                    vals: list[str | None] = []
                    if use_bytes:
                        for arr in parts:
                            for raw in arr.tolist():
                                dec = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw or "")
                                vals.append(dec or None)
                    else:
                        for part in parts:
                            vals.extend(part)
                    return dict(zip(uniq_smis, vals, strict=True))
                except Exception:
                    pass
    out: dict[str, str | None] = {}
    for s in uniq_smis:
        raw_mk = mk_fn(s)
        out[s] = raw_mk.decode("utf-8") if isinstance(raw_mk, bytes) else raw_mk
    return out


def _check_duplicate_metric_keys(rows: list[tuple[str, str]], src_dir: Path | None = None) -> int | None:
    fns = _load_metric_key_fns(src_dir)
    if fns is None:
        return None
    mk_fn, skel_fn = fns
    row_parts: list[tuple[str, list[str]]] = []
    uniq_smis_d: dict[str, None] = {}
    for mid, smi_str in rows:
        parts = smi_str.split(";")
        if len(parts) <= 1:
            continue
        row_parts.append((mid, parts))
        for s in parts:
            uniq_smis_d[s] = None
    if not row_parts:
        return 0
    uniq_smis = list(uniq_smis_d.keys())
    n_workers = min(8, max(1, os.cpu_count() or 1))
    skel_cache = _batch_skeletons(uniq_smis, skel_fn, src_dir, n_workers) if skel_fn is not None else {}
    row_candidates: list[tuple[str, list[list[str]]]] = []
    collide_smis_d: dict[str, None] = {}
    for mid, parts in row_parts:
        if skel_fn is not None:
            buckets: dict[object, list[str]] = {}
            for s in parts:
                buckets.setdefault(skel_cache[s], []).append(s)
            candidates = [b for b in buckets.values() if len(b) > 1]
        else:
            candidates = [parts]
        if candidates:
            row_candidates.append((mid, candidates))
            for grp in candidates:
                for s in grp:
                    collide_smis_d[s] = None
    mk_cache = _batch_metric_keys(list(collide_smis_d.keys()), mk_fn, src_dir, n_workers) if collide_smis_d else {}
    dup_count = 0
    first_dup: tuple[str, str, str] | None = None
    for mid, candidates in row_candidates:
        seen_keys: set[str] = set()
        for grp in candidates:
            for s in grp:
                mk = mk_cache[s]
                if not mk:
                    continue
                if mk in seen_keys:
                    dup_count += 1
                    if first_dup is None:
                        first_dup = (mid, s, mk)
                else:
                    seen_keys.add(mk)
    if dup_count > 0 and first_dup is not None:
        raise RuntimeError(
            f"duplicate canonical metric_key(s) in submission: {dup_count} "
            f"(first: {first_dup[0]} {first_dup[1]!r} -> {first_dup[2]})"
        )
    return dup_count


def _atomic_write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["molecule_id", "smiles"])
            writer.writerows(rows)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def prepare_torch_site(input_root: Path, work: Path) -> Path | None:
    hits = _find_all(input_root, "casmi-torch.json")
    valid: list[tuple[Path, str]] = []
    for manifest_path in hits:
        try:
            runtime = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        site = runtime.get("site") if isinstance(runtime, dict) else None
        if isinstance(site, str) and site.strip():
            valid.append((manifest_path, site.strip()))
    if not valid:
        return None
    if len(valid) > 1:
        raise FileNotFoundError(
            f"expected at most 1 casmi-torch.json with 'site' under {input_root}, found {len(valid)}: {[str(p) for p, _ in valid]}"
        )
    manifest_path, site = valid[0]
    archive = manifest_path.parent / site
    if not archive.is_file():
        raise FileNotFoundError(f"missing torch runtime archive: {archive}")
    rel_manifest = manifest_path.parent / MANIFEST_NAME
    if rel_manifest.is_file():
        try:
            rel_data = json.loads(rel_manifest.read_text(encoding="utf-8"))
            spec = (rel_data.get("files") or {}).get(site)
            if isinstance(spec, dict) and "bytes" in spec:
                expected_bytes = int(spec["bytes"])
                actual_bytes = archive.stat().st_size
                if actual_bytes != expected_bytes:
                    raise ValueError(
                        f"torch runtime archive size mismatch for {archive}: {actual_bytes} != {expected_bytes}"
                    )
        except ValueError:
            raise
        except Exception:
            pass
    out = work / "torch_site"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-x", "--no-same-owner", "-C", str(out), "-f", str(archive)], check=True)
    return out


def _base_env(
    src_dir: Path,
    wheels_site: Path | None,
    torch_site: Path | None = None,
    *,
    force_fp16: bool = False,
    force_stage_gpu: bool = False,
) -> dict[str, str]:
    env = dict(os.environ)
    paths = [str(src_dir)]
    if torch_site is not None:
        paths.append(str(torch_site))
    if wheels_site is not None:
        paths.append(str(wheels_site))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["CASMI_SRC"] = str(src_dir)
    env.pop("CASMI_PARENT_SRC", None)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("CASMI_RECOMPILE_FAIL", "0")
    if force_fp16:
        env["CASMI_FORCE_FP16"] = "1"
    else:
        env.pop("CASMI_FORCE_FP16", None)
    if force_stage_gpu:
        env["CASMI_FORCE_STAGE_GPU"] = "1"
        env["CASMI_SIMULATE_T4"] = "1"
    else:
        env.pop("CASMI_FORCE_STAGE_GPU", None)
        env.pop("CASMI_SIMULATE_T4", None)
    return env


def _available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
            if n > 0:
                return n
        except OSError:
            pass
    return os.cpu_count() or 4


def _apply_shard_env(
    env: dict[str, str],
    *,
    n_shards: int,
    soft_deadline_s: float | None = None,
    gpu_id: str | None = None,
    work_dir: Path | None = None,
    shard_idx: int | str | None = None,
) -> dict[str, str]:
    out = dict(env)
    threads = max(1, _available_cpus() // max(1, n_shards))
    t_str = str(threads)
    out["CASMI_SHARD_WORKERS"] = t_str
    out["OMP_NUM_THREADS"] = t_str
    out["OPENBLAS_NUM_THREADS"] = t_str
    out["MKL_NUM_THREADS"] = t_str
    out["NUMBA_NUM_THREADS"] = t_str
    out["POLARS_MAX_THREADS"] = t_str
    out["TORCH_NUM_THREADS"] = t_str
    out.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    out.setdefault("TORCHINDUCTOR_MAX_WORKERS", "1")
    if soft_deadline_s is not None and soft_deadline_s > 0.0:
        out["CASMI_DEADLINE_EPOCH"] = f"{time.time() + soft_deadline_s:.3f}"
        out["CASMI_SOFT_DEADLINE_S"] = f"{soft_deadline_s:.3f}"
    else:
        out.pop("CASMI_DEADLINE_EPOCH", None)
        out.pop("CASMI_SOFT_DEADLINE_S", None)
    if gpu_id is not None:
        out["CUDA_VISIBLE_DEVICES"] = gpu_id
    if work_dir is not None:
        tag = "smoke" if shard_idx is None else str(shard_idx)
        numba_dir = Path(work_dir) / f"numba_cache_{tag}"
        numba_dir.mkdir(parents=True, exist_ok=True)
        out["NUMBA_CACHE_DIR"] = str(numba_dir)
        out["CASMI_NUMBA_CACHE"] = str(numba_dir)
        triton_dir = Path(work_dir) / f"triton_cache_{tag}"
        triton_dir.mkdir(parents=True, exist_ok=True)
        out["TRITON_CACHE_DIR"] = str(triton_dir)
        inductor_dir = Path(work_dir) / f"inductor_cache_{tag}"
        inductor_dir.mkdir(parents=True, exist_ok=True)
        out["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_dir)
    return out


def _resolve_timeouts(serve: dict) -> tuple[float | None, float | None, float]:
    raw_shard = serve.get("shard_timeout_s", DEFAULT_SHARD_TIMEOUT_S)
    shard_timeout_s = None if (raw_shard is None or float(raw_shard) <= 0.0) else float(raw_shard)
    if "soft_deadline_s" in serve:
        raw_soft = serve["soft_deadline_s"]
        soft_deadline_s = None if (raw_soft is None or float(raw_soft) <= 0.0) else float(raw_soft)
    elif shard_timeout_s is None:
        soft_deadline_s = DEFAULT_SOFT_DEADLINE_S
    elif shard_timeout_s > 1800.0:
        soft_deadline_s = min(DEFAULT_SOFT_DEADLINE_S, shard_timeout_s - 900.0)
    else:
        soft_deadline_s = shard_timeout_s * 0.85
    commit_timeout_s = max(float(serve.get("commit_timeout_s", DEFAULT_COMMIT_TIMEOUT_S)), DEFAULT_COMMIT_TIMEOUT_S)
    return shard_timeout_s, soft_deadline_s, commit_timeout_s


def _build_shard_groups(test_df, sample_ids: list[str], n_shards: int) -> tuple[list[list[str]], list[str]]:
    import polars as pl

    mol_col = pl.col("molecule_id").cast(pl.String)
    if "precursor_mz" in test_df.columns:
        agg = (
            test_df.select(
                mol_col.alias("_mid"),
                pl.col("precursor_mz").cast(pl.Float64, strict=False).alias("_pmz"),
            )
            .group_by("_mid")
            .agg(pl.col("_pmz").drop_nans().median().alias("_med"))
        )
        mass_map = {
            str(mid): (float(med) if (med is not None and math.isfinite(float(med))) else 0.0)
            for mid, med in zip(agg["_mid"].to_list(), agg["_med"].to_list(), strict=True)
        }
    else:
        uniq = test_df.select(mol_col.unique().alias("_mid"))["_mid"].to_list()
        mass_map = {str(mid): 0.0 for mid in uniq}

    if "instrument_type" in test_df.columns:
        inst_agg = (
            test_df.select(
                mol_col.alias("_mid"),
                pl.col("instrument_type").cast(pl.String).fill_null("").alias("_inst"),
            )
            .group_by("_mid")
            .agg(pl.col("_inst").first().alias("_inst"))
        )
        inst_map = {
            str(mid): str(inst or "")
            for mid, inst in zip(inst_agg["_mid"].to_list(), inst_agg["_inst"].to_list(), strict=True)
        }
    else:
        inst_map = {}

    present_ids = [mid for mid in sample_ids if mid in mass_map]
    missing_in_test = [mid for mid in sample_ids if mid not in mass_map]
    if not present_ids:
        return [], missing_in_test
    present_ids.sort(key=lambda mid: (mass_map[mid], mid))
    k = max(1, min(n_shards, len(present_ids)))
    if k == 1:
        return [present_ids], missing_in_test

    groups: list[list[str]] = [[] for _ in range(k)]
    by_inst: dict[str, list[str]] = {}
    for mid in present_ids:
        by_inst.setdefault(inst_map.get(mid, ""), []).append(mid)
    slot_cursor = 0
    for inst_key in sorted(by_inst):
        inst_ids = by_inst[inst_key]
        n_tot = len(inst_ids)
        n_blocks = min(n_tot, max(k, k * 4))
        for b in range(n_blocks):
            lo = (b * n_tot) // n_blocks
            hi = ((b + 1) * n_tot) // n_blocks
            block = inst_ids[lo:hi]
            if not block:
                continue
            cyc = slot_cursor // k
            pos = slot_cursor % k
            slot = pos if (cyc % 2 == 0) else (k - 1 - pos)
            groups[slot].extend(block)
            slot_cursor += 1
    return [g for g in groups if g], missing_in_test


def _clean_stale_shards(work_dir: Path) -> None:
    for pat in ("shard_*.parquet", "shard_*.csv", "shard_*.json", "shard_*.log"):
        for p in work_dir.glob(pat):
            with contextlib.suppress(OSError):
                p.unlink()
    for pat in ("numba_cache_*", "triton_cache_*", "inductor_cache_*"):
        for p in work_dir.glob(pat):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)


def _project_wall_s(
    setup_s: float,
    max_shard_s: float,
    total_queries: int,
    *,
    load_s: float = 0.0,
    predict_s: float | None = None,
) -> dict[str, float]:
    denom = max(total_queries, 1)
    if predict_s is not None:
        return {
            str(n): round(setup_s + load_s + predict_s * (n / denom), 1)
            for n in (400, 2000, 5000, 10000)
        }
    return {
        str(n): round(setup_s + max_shard_s * (n / denom), 1)
        for n in (400, 2000, 5000, 10000)
    }


def _parent_rss_mb() -> float:
    scale = 1.0 / (1024.0 * 1024.0) if sys.platform == "darwin" else 1.0 / 1024.0
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * scale, 1)


def _rep_rss_mb(rss_info) -> float:
    if isinstance(rss_info, dict):
        return max(float(rss_info.get("self_mb", 0.0)), float(rss_info.get("children_max_mb", 0.0)))
    if isinstance(rss_info, (int, float)):
        return float(rss_info)
    return 0.0


def run(
    *,
    input_root: Path,
    bundle: Path | None,
    test_path: Path,
    sample_csv: Path,
    out_csv: Path,
    work_dir: Path,
    full_rerun: bool,
    gpus: int | None = None,
    shards: int | None = None,
    force_fp16: bool = False,
    force_stage_gpu: bool = False,
) -> dict:
    t_run0 = time.monotonic()
    bundle_dir = discover_bundle(input_root) if bundle is None else bundle
    manifest = verify_bundle(bundle_dir)
    serve = manifest["serve"]
    entrypoint = serve["entrypoint"]
    extra_args = [str(x) for x in serve.get("args", [])]
    max_fallback_rate = float(serve.get("max_fallback_rate", 0.05))
    commit_smoke_n = int(serve.get("commit_smoke_n", 5))
    shard_timeout_s, soft_deadline_s, commit_timeout_s = _resolve_timeouts(serve)
    fallback_smiles = _validate_smiles_field("fallback", str(serve.get("fallback_smiles", FALLBACK_SMILES)))

    work_dir.mkdir(parents=True, exist_ok=True)
    src_dir, wheels_site = prepare_runtime(bundle_dir, work_dir)
    torch_site = prepare_torch_site(input_root, work_dir)
    setup_s = time.monotonic() - t_run0
    if wheels_site is not None:
        ws = str(wheels_site)
        if ws not in sys.path:
            sys.path.insert(0, ws)
        cur_pp = os.environ.get("PYTHONPATH")
        pp_parts = cur_pp.split(os.pathsep) if cur_pp else []
        if ws not in pp_parts:
            os.environ["PYTHONPATH"] = f"{ws}{os.pathsep}{cur_pp}" if cur_pp else ws
    import polars as pl

    env = _base_env(src_dir, wheels_site, torch_site, force_fp16=force_fp16, force_stage_gpu=force_stage_gpu)
    sample_ids = _read_sample_ids(sample_csv)
    sample_set = set(sample_ids)
    test_df = pl.read_parquet(test_path)

    if not full_rerun:
        counts = (
            test_df.with_columns(pl.col("molecule_id").cast(pl.String).alias("_mid"))
            .filter(pl.col("_mid").is_in(list(sample_set)))
            .group_by("_mid")
            .len()
            .sort(["len", "_mid"], descending=[True, False])
        )
        smoke_ids = [str(x) for x in counts["_mid"].head(commit_smoke_n).to_list()]
        if not smoke_ids:
            raise ValueError("test parquet has no molecules matching sample_submission for commit smoke")
        smoke_parquet = work_dir / "smoke_test.parquet"
        smoke_out = work_dir / "smoke_pred.csv"
        smoke_report = work_dir / "smoke_report.json"
        smoke_log = work_dir / "smoke.log"
        for stale in (smoke_parquet, smoke_out, smoke_report, smoke_log):
            with contextlib.suppress(OSError):
                stale.unlink()
        for cache_name in ("numba_cache_smoke", "triton_cache_smoke", "inductor_cache_smoke"):
            stale_cache = work_dir / cache_name
            if stale_cache.is_dir():
                shutil.rmtree(stale_cache, ignore_errors=True)
        test_df.filter(pl.col("molecule_id").cast(pl.String).is_in(smoke_ids)).write_parquet(smoke_parquet)
        del test_df
        gc.collect()
        smoke_gpus = _visible_gpus(gpus)
        smoke_gpu = "" if (gpus is not None and gpus <= 0) else (smoke_gpus[0] if (gpus is not None and smoke_gpus) else None)
        smoke_env = _apply_shard_env(
            env,
            n_shards=1,
            soft_deadline_s=max(float(commit_timeout_s), 3600.0),
            gpu_id=smoke_gpu,
            work_dir=work_dir,
            shard_idx="smoke",
        )
        smoke_env.setdefault("CASMI_C1_PEAK_MMAP", "0")
        smoke_env.setdefault("CASMI_ANALOG_INDEX_CACHE_WRITE", "0")
        cmd = [
            sys.executable, "-m", entrypoint,
            "--bundle", str(bundle_dir),
            "--static-root", str(input_root),
            "--test", str(smoke_parquet),
            "--out", str(smoke_out),
            "--report", str(smoke_report),
            "--strict",
            *extra_args,
        ]
        tracker = _ShardTracker()
        with _install_signal_cleanup(tracker):
            smoke_elapsed_s, smoke_os_rss_mb = tracker.run(cmd, smoke_env, commit_timeout_s, log_path=smoke_log, label="smoke")
        rep = json.loads(smoke_report.read_text(encoding="utf-8"))
        if int(rep.get("n_queries", 0)) != len(smoke_ids):
            raise RuntimeError(f"commit smoke query count mismatch: {rep.get('n_queries')} != {len(smoke_ids)}")
        if int(rep.get("n_fallbacks", 0)) > 0:
            raise RuntimeError(f"commit smoke had {rep['n_fallbacks']} fallbacks")
        preds = _read_pred_csv(smoke_out)
        missing_smoke = [mid for mid in smoke_ids if mid not in preds]
        if missing_smoke:
            raise RuntimeError(f"commit smoke missing predictions for {missing_smoke}")
        rows = [(mid, preds.get(mid, fallback_smiles)) for mid in sample_ids]
        dup_metric_keys = _check_duplicate_metric_keys(rows, src_dir=src_dir)
        _atomic_write_csv(out_csv, rows)
        total_elapsed_s = time.monotonic() - t_run0
        raw_smoke_pred = rep.get("predict_elapsed_s")
        if raw_smoke_pred is None:
            raw_smoke_pred = rep.get("elapsed_s")
        smoke_predict_s = float(raw_smoke_pred) if raw_smoke_pred is not None else None
        raw_smoke_load = rep.get("load_elapsed_s")
        if raw_smoke_load is not None:
            smoke_load_s = max(float(raw_smoke_load), max(0.0, smoke_elapsed_s - (smoke_predict_s or 0.0)))
        else:
            smoke_load_s = max(0.0, smoke_elapsed_s - smoke_predict_s) if smoke_predict_s is not None else 0.0
        out_smoke_rep = {
            "mode": "commit_smoke",
            "smoke_queries": len(smoke_ids),
            "duplicate_metric_keys": dup_metric_keys,
            "setup_s": round(setup_s, 3),
            "smoke_elapsed_s": round(smoke_elapsed_s, 3),
            "smoke_load_s": round(smoke_load_s, 3),
            "smoke_peak_rss_mb": round(max(smoke_os_rss_mb, _rep_rss_mb(rep.get("rss_mb"))), 1),
            "elapsed_s": round(total_elapsed_s, 3),
            "projected_1gpu_s": _project_wall_s(
                setup_s,
                smoke_elapsed_s,
                len(smoke_ids),
                load_s=smoke_load_s,
                predict_s=smoke_predict_s,
            ),
            "report": rep,
        }
        if smoke_predict_s is not None:
            out_smoke_rep["predict_elapsed_s"] = round(smoke_predict_s, 3)
        return out_smoke_rep

    gpu_ids = _visible_gpus(gpus)
    requested_shards = shards if shards is not None else (len(gpu_ids) if gpu_ids else 1)
    n_target_shards = max(1, min(requested_shards, len(sample_ids)))
    shard_groups, missing_in_test = _build_shard_groups(test_df, sample_ids, n_target_shards)

    pre_fallback_rate = len(missing_in_test) / len(sample_ids)
    if pre_fallback_rate > max_fallback_rate:
        raise RuntimeError(
            f"missing_in_test fallback rate {pre_fallback_rate:.4f} ({len(missing_in_test)}/{len(sample_ids)}) "
            f"exceeded limit {max_fallback_rate:.4f} before shard launch"
        )

    _clean_stale_shards(work_dir)
    n_shards = len(shard_groups)
    shard_outputs: list[tuple[int, int, Path, Path]] = []
    jobs: list[tuple[int, list[str], dict[str, str], Path]] = []
    for shard_idx, ids in enumerate(shard_groups):
        shard_parquet = work_dir / f"shard_{shard_idx}.parquet"
        shard_out = work_dir / f"shard_{shard_idx}.csv"
        shard_report = work_dir / f"shard_{shard_idx}.json"
        shard_log = work_dir / f"shard_{shard_idx}.log"
        test_df.filter(pl.col("molecule_id").cast(pl.String).is_in(ids)).write_parquet(shard_parquet)
        gpu_id = gpu_ids[shard_idx % len(gpu_ids)] if gpu_ids else ("" if (gpus is not None and gpus <= 0) else None)
        shard_env = _apply_shard_env(
            env,
            n_shards=n_shards,
            soft_deadline_s=soft_deadline_s,
            gpu_id=gpu_id,
            work_dir=work_dir,
            shard_idx=shard_idx,
        )
        cmd = [
            sys.executable, "-m", entrypoint,
            "--bundle", str(bundle_dir),
            "--static-root", str(input_root),
            "--test", str(shard_parquet),
            "--out", str(shard_out),
            "--report", str(shard_report),
            *extra_args,
        ]
        jobs.append((shard_idx, cmd, shard_env, shard_log))
        shard_outputs.append((shard_idx, len(ids), shard_out, shard_report))

    del test_df
    gc.collect()

    shard_elapsed: dict[int, float] = {}
    shard_os_rss: dict[int, float] = {}
    if jobs:
        tracker = _ShardTracker()
        with _install_signal_cleanup(tracker), ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futs = {
                pool.submit(
                    tracker.run,
                    cmd,
                    senv,
                    shard_timeout_s,
                    log_path=slog,
                    label=f"shard-{sidx}",
                ): sidx
                for sidx, cmd, senv, slog in jobs
            }
            try:
                for fut in as_completed(futs):
                    sidx = futs[fut]
                    el_s, os_rss_mb = fut.result()
                    shard_elapsed[sidx] = el_s
                    shard_os_rss[sidx] = os_rss_mb
            except BaseException:
                tracker.cancel_all()
                raise

    merged: dict[str, str] = {}
    total_queries = 0
    total_fallbacks = len(missing_in_test)
    total_degraded = 0
    shard_reports: list[dict] = []
    consistency: dict[str, set[object]] = {}
    shift_vals: set[bool] = set()
    inst_shift_strong: dict[str, set[bool]] = {}
    inst_shift_all: dict[str, set[bool]] = {}
    n_shift_shards = 0
    n_inst_shift_shards = 0
    peak_shard_rss_mb = 0.0
    peak_cuda_alloc_mb = 0.0
    peak_cuda_resv_mb = 0.0

    for shard_idx, expected_n, shard_out, shard_report in shard_outputs:
        rep = json.loads(shard_report.read_text(encoding="utf-8"))
        n_q = int(rep.get("n_queries", 0))
        if n_q != expected_n:
            raise RuntimeError(f"shard-{shard_idx} query count mismatch: reported {n_q}, expected {expected_n}")
        total_queries += n_q
        shard_fb = int(rep.get("n_fallbacks", 0))
        shard_deg = int(rep.get("deadline_degraded_queries", rep.get("degraded_queries", 0)))
        total_fallbacks += shard_fb
        total_degraded += shard_deg
        for flag in (
            "has_isophys",
            "has_c1_gate",
            "has_c1_extlib",
            "has_c1_massbank2026",
            "has_analog",
            "has_analog_extlib",
            "has_c3",
            "has_c3_writer",
            "staged_gpu_models",
        ):
            if flag in rep and rep[flag] is not None:
                consistency.setdefault(flag, set()).add(bool(rep[flag]))
        for int_key in ("n_bag_models", "n_iso_models"):
            if int_key in rep and rep[int_key] is not None:
                consistency.setdefault(int_key, set()).add(int(rep[int_key]))
        for str_key in ("amp_dtype", "c3_mode"):
            if str_key in rep and rep[str_key] is not None:
                consistency.setdefault(str_key, set()).add(str(rep[str_key]))
        if "resolved_electron_shift" in rep and rep["resolved_electron_shift"] is not None:
            shift_vals.add(bool(rep["resolved_electron_shift"]))
            n_shift_shards += 1
        raw_inst_shift = rep.get("electron_shift_by_instrument")
        raw_inst_sup = rep.get("electron_shift_support_by_instrument")
        if isinstance(raw_inst_shift, dict) and isinstance(raw_inst_sup, dict):
            n_inst_shift_shards += 1
            for inst_k, sh_v in raw_inst_shift.items():
                inst_s = str(inst_k)
                sh_b = bool(sh_v)
                inst_shift_all.setdefault(inst_s, set()).add(sh_b)
                if int(raw_inst_sup.get(inst_k, 0)) >= 5:
                    inst_shift_strong.setdefault(inst_s, set()).add(sh_b)
        rss_info = rep.get("rss_mb")
        shard_rss = max(shard_os_rss.get(shard_idx, 0.0), _rep_rss_mb(rss_info))
        peak_shard_rss_mb = max(peak_shard_rss_mb, shard_rss)
        raw_alloc = (
            rep.get("peak_cuda_allocated_mb")
            if rep.get("peak_cuda_allocated_mb") is not None
            else rep.get("cuda_peak_alloc_mb")
        )
        raw_resv = (
            rep.get("peak_cuda_reserved_mb")
            if rep.get("peak_cuda_reserved_mb") is not None
            else rep.get("cuda_peak_reserved_mb")
        )
        if raw_alloc is not None:
            peak_cuda_alloc_mb = max(peak_cuda_alloc_mb, float(raw_alloc))
        if raw_resv is not None:
            peak_cuda_resv_mb = max(peak_cuda_resv_mb, float(raw_resv))
        shard_preds = _read_pred_csv(shard_out)
        for mid, val in shard_preds.items():
            if mid in merged:
                raise RuntimeError(f"duplicate molecule_id across shards: {mid!r}")
            merged[mid] = val
        srep: dict[str, object] = {
            "shard": shard_idx,
            "n_queries": n_q,
            "n_fallbacks": shard_fb,
            "deadline_degraded_queries": shard_deg,
            "elapsed_s": round(shard_elapsed.get(shard_idx, 0.0), 3),
            "peak_rss_mb": round(shard_rss, 1),
            "rss_mb": rss_info,
        }
        raw_pred_s = rep.get("predict_elapsed_s")
        if raw_pred_s is None:
            raw_pred_s = rep.get("elapsed_s")
        if raw_pred_s is not None:
            srep["predict_elapsed_s"] = round(float(raw_pred_s), 3)
        if rep.get("load_elapsed_s") is not None:
            srep["load_elapsed_s"] = round(float(rep["load_elapsed_s"]), 3)
        for bkey in ("has_c1_massbank2026", "has_c3_writer", "staged_gpu_models", "iso_skipped_deadline"):
            if bkey in rep and rep[bkey] is not None:
                srep[bkey] = bool(rep[bkey])
        for ikey in ("n_bag_models", "n_iso_models"):
            if ikey in rep and rep[ikey] is not None:
                srep[ikey] = int(rep[ikey])
        for skey in ("amp_dtype", "c3_mode"):
            if skey in rep and rep[skey] is not None:
                srep[skey] = str(rep[skey])
        if raw_alloc is not None:
            srep["peak_cuda_allocated_mb"] = round(float(raw_alloc), 1)
        if raw_resv is not None:
            srep["peak_cuda_reserved_mb"] = round(float(raw_resv), 1)
        if "c3_online_stats" in rep and rep["c3_online_stats"] is not None:
            srep["c3_online_stats"] = rep["c3_online_stats"]
        if "resolved_electron_shift" in rep and rep["resolved_electron_shift"] is not None:
            srep["resolved_electron_shift"] = bool(rep["resolved_electron_shift"])
        if isinstance(raw_inst_shift, dict):
            srep["electron_shift_by_instrument"] = {str(k): bool(v) for k, v in raw_inst_shift.items()}
        if isinstance(raw_inst_sup, dict):
            srep["electron_shift_support_by_instrument"] = {str(k): int(v) for k, v in raw_inst_sup.items()}
        shard_reports.append(srep)

    for flag, vals in consistency.items():
        if len(vals) > 1:
            raise RuntimeError(f"inconsistent {flag} across shards: {sorted(vals, key=str)}")
    shift_warnings: list[str] = []
    has_inst_shift_meta = n_inst_shift_shards > 0 and n_inst_shift_shards == n_shift_shards
    if has_inst_shift_meta:
        for inst_s, vals in sorted(inst_shift_strong.items()):
            if len(vals) > 1:
                msg = f"inconsistent resolved_electron_shift across shards for instrument {inst_s!r}: {sorted(vals)}"
                shift_warnings.append(msg)
                print(f"[submit] WARNING: {msg}", file=sys.stderr, flush=True)
        for inst_s, vals in sorted(inst_shift_all.items()):
            if len(vals) > 1 and inst_s not in inst_shift_strong:
                msg = f"minority-instrument electron shift differed across shards for {inst_s!r}: {sorted(vals)}"
                shift_warnings.append(msg)
                print(f"[submit] {msg}", file=sys.stderr, flush=True)
        if not shift_warnings and len(shift_vals) > 1:
            msg = f"per-instrument electron shift presence differed across shards: {sorted(shift_vals)}"
            shift_warnings.append(msg)
            print(f"[submit] {msg}", file=sys.stderr, flush=True)
    elif total_queries >= 50 and len(shift_vals) > 1:
        msg = f"inconsistent resolved_electron_shift across shards: {sorted(shift_vals)}"
        shift_warnings.append(msg)
        print(f"[submit] WARNING: {msg}", file=sys.stderr, flush=True)

    for mid in missing_in_test:
        merged[mid] = fallback_smiles

    if total_queries + len(missing_in_test) != len(sample_ids):
        raise RuntimeError(
            f"query count mismatch: shards reported {total_queries} + {len(missing_in_test)} missing, "
            f"sample has {len(sample_ids)}"
        )

    rate = total_fallbacks / len(sample_ids)
    if rate > max_fallback_rate:
        raise RuntimeError(f"fallback rate {rate:.4f} ({total_fallbacks}/{len(sample_ids)}) exceeded limit {max_fallback_rate:.4f}")

    if total_queries > 0 and total_degraded >= total_queries:
        raise RuntimeError(f"all {total_degraded}/{total_queries} scored queries were deadline-degraded")

    missing = [mid for mid in sample_ids if mid not in merged]
    if missing:
        raise RuntimeError(f"missing predictions for {len(missing)} sample_submission IDs (first: {missing[0]})")

    out_rows = [(mid, merged[mid]) for mid in sample_ids]
    dup_metric_keys = _check_duplicate_metric_keys(out_rows, src_dir=src_dir)
    _atomic_write_csv(out_csv, out_rows)
    max_shard_s = max(shard_elapsed.values(), default=0.0)
    has_all_predict = bool(shard_reports) and all(sr.get("predict_elapsed_s") is not None for sr in shard_reports)
    if has_all_predict:
        proj_load_s = max(
            max(
                float(sr.get("load_elapsed_s") or 0.0),
                max(0.0, float(sr["elapsed_s"]) - float(sr["predict_elapsed_s"])),
            )
            for sr in shard_reports
        )
        proj_predict_s: float | None = max(float(sr["predict_elapsed_s"]) for sr in shard_reports)
    else:
        proj_load_s = 0.0
        proj_predict_s = None
    total_elapsed_s = time.monotonic() - t_run0
    return {
        "mode": "full_rerun",
        "shards": n_shards,
        "visible_gpus": len(gpu_ids),
        "total_queries": len(sample_ids),
        "scored_queries": total_queries,
        "missing_in_test": len(missing_in_test),
        "total_fallbacks": total_fallbacks,
        "fallback_rate": rate,
        "degraded_queries": total_degraded,
        "duplicate_metric_keys": dup_metric_keys,
        "setup_s": round(setup_s, 3),
        "max_shard_elapsed_s": round(max_shard_s, 3),
        "elapsed_s": round(total_elapsed_s, 3),
        "parent_rss_mb": _parent_rss_mb(),
        "peak_shard_rss_mb": round(peak_shard_rss_mb, 1),
        "peak_cuda_allocated_mb": round(peak_cuda_alloc_mb, 1),
        "peak_cuda_reserved_mb": round(peak_cuda_resv_mb, 1),
        "projected_s": _project_wall_s(
            setup_s,
            max_shard_s,
            max(total_queries, 1),
            load_s=proj_load_s,
            predict_s=proj_predict_s,
        ),
        "shard_reports": shard_reports,
        **({"electron_shift_warnings": shift_warnings} if shift_warnings else {}),
    }


def _is_rerun() -> bool:
    return os.environ.get("KAGGLE_IS_COMPETITION_RERUN", "").strip().lower() in ("1", "true", "yes")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--test", type=Path, default=None)
    ap.add_argument("--sample", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working/submission.csv"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/_casmi_work"))
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--gpus", type=int, default=None)
    ap.add_argument("--shards", type=int, default=None)
    ap.add_argument("--force-fp16", action="store_true")
    ap.add_argument("--force-stage-gpu", action="store_true")
    a, _ = ap.parse_known_args()

    test_path = a.test or _find_unique(a.input_root, "test.parquet")
    sample_csv = a.sample or _find_unique(a.input_root, "sample_submission.csv")
    report = run(
        input_root=a.input_root,
        bundle=a.bundle,
        test_path=test_path,
        sample_csv=sample_csv,
        out_csv=a.out,
        work_dir=a.work,
        full_rerun=a.full or _is_rerun(),
        gpus=a.gpus,
        shards=a.shards,
        force_fp16=a.force_fp16,
        force_stage_gpu=a.force_stage_gpu,
    )
    print(json.dumps(report, indent=2), flush=True)
    if report.get("mode") == "commit_smoke":
        print(f"commit-stub preflight PASS in {float(report.get('elapsed_s', 0.0)):.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()
        raise
    if rc:
        raise SystemExit(rc)
