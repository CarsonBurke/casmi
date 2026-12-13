from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import keyword
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MANIFEST_NAME = "casmi-release.json"
SCHEMA = "casmi.release.v1"
FALLBACK_SMILES = "CCO"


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
            cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(wheels_site), *wheel_args]
        elif shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable, "--no-deps", "--no-index", "--target", str(wheels_site), *wheel_args]
        else:
            raise RuntimeError("neither pip nor uv available to install staged wheels")
        subprocess.run(cmd, check=True)
    return src_dir, wheels_site


def _visible_gpus(gpus: int | None) -> list[str]:
    if gpus is not None:
        return [str(i) for i in range(max(0, gpus))]
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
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


class _ShardTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: set[subprocess.Popen] = set()
        self._cancelled = False

    def run(self, cmd: list[str], env: dict[str, str], timeout_s: float) -> None:
        with self._lock:
            if self._cancelled:
                raise RuntimeError("cancelled before shard start")
            proc = subprocess.Popen(cmd, env=env, start_new_session=True)
            self._active.add(proc)
        try:
            rc = proc.wait(timeout=timeout_s)
            if rc != 0:
                raise RuntimeError(f"shard exited with code {rc}: {' '.join(cmd)}")
        except BaseException:
            _kill_group(proc)
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
            raise
        finally:
            with self._lock:
                self._active.discard(proc)

    def cancel_all(self) -> None:
        with self._lock:
            self._cancelled = True
            procs = list(self._active)
        for proc in procs:
            _kill_group(proc)


def _read_sample_ids(sample_csv: Path) -> list[str]:
    with sample_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:2] != ["molecule_id", "smiles"]:
            raise ValueError(f"unexpected sample header: {header}")
        ids = [row[0] for row in reader if row]
    if not ids:
        raise ValueError(f"empty sample submission: {sample_csv}")
    return ids


def _read_pred_csv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:2] != ["molecule_id", "smiles"]:
            raise ValueError(f"unexpected prediction header in {path}: {header}")
        for row in reader:
            if not row:
                continue
            mid, smi = row[0], row[1]
            if not smi.strip():
                raise ValueError(f"empty prediction for {mid}")
            parts = [p for p in smi.split(";") if p]
            if not (1 <= len(parts) <= 25):
                raise ValueError(f"invalid prediction count ({len(parts)}) for {mid}")
            out[mid] = ";".join(parts)
    return out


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
    if not hits:
        return None
    manifest_path = hits[0]
    runtime = json.loads(manifest_path.read_text(encoding="utf-8"))
    site = runtime.get("site")
    if not site:
        return None
    archive = manifest_path.parent / site
    if not archive.is_file():
        raise FileNotFoundError(f"missing torch runtime archive: {archive}")
    out = work / "torch_site"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-x", "-C", str(out), "-f", str(archive)], check=True)
    return out


def _base_env(src_dir: Path, wheels_site: Path | None, torch_site: Path | None = None) -> dict[str, str]:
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
    return env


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
) -> dict:
    bundle_dir = discover_bundle(input_root) if bundle is None else bundle
    manifest = verify_bundle(bundle_dir)
    serve = manifest["serve"]
    entrypoint = serve["entrypoint"]
    extra_args = [str(x) for x in serve.get("args", [])]
    max_fallback_rate = float(serve.get("max_fallback_rate", 0.05))
    commit_smoke_n = int(serve.get("commit_smoke_n", 5))
    shard_timeout_s = float(serve.get("shard_timeout_s", 7200.0))
    commit_timeout_s = max(float(serve.get("commit_timeout_s", 300.0)), 900.0)
    fallback_smiles = str(serve.get("fallback_smiles", FALLBACK_SMILES))

    work_dir.mkdir(parents=True, exist_ok=True)
    src_dir, wheels_site = prepare_runtime(bundle_dir, work_dir)
    torch_site = prepare_torch_site(input_root, work_dir)
    if wheels_site is not None and str(wheels_site) not in sys.path:
        sys.path.insert(0, str(wheels_site))
    import polars as pl

    env = _base_env(src_dir, wheels_site, torch_site)
    sample_ids = _read_sample_ids(sample_csv)
    test_df = pl.read_parquet(test_path)

    if not full_rerun:
        counts = test_df.group_by("molecule_id").len().sort("len", descending=True)
        smoke_ids = [str(x) for x in counts["molecule_id"].head(commit_smoke_n).to_list()]
        if not smoke_ids:
            raise ValueError("test parquet has no molecules for commit smoke")
        smoke_parquet = work_dir / "smoke_test.parquet"
        test_df.filter(pl.col("molecule_id").cast(pl.String).is_in(smoke_ids)).write_parquet(smoke_parquet)
        smoke_out = work_dir / "smoke_pred.csv"
        smoke_report = work_dir / "smoke_report.json"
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
        _ShardTracker().run(cmd, env, commit_timeout_s)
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
        _atomic_write_csv(out_csv, rows)
        return {"mode": "commit_smoke", "smoke_queries": len(smoke_ids), "report": rep}

    gpu_ids = _visible_gpus(gpus)
    n_shards = max(1, min(len(gpu_ids) if gpu_ids else 1, len(sample_ids)))
    shard_groups = [sample_ids[i::n_shards] for i in range(n_shards)]

    tracker = _ShardTracker()
    shard_outputs: list[tuple[Path, Path]] = []
    jobs: list[tuple[list[str], dict[str, str]]] = []
    for shard_idx, ids in enumerate(shard_groups):
        shard_parquet = work_dir / f"shard_{shard_idx}.parquet"
        shard_out = work_dir / f"shard_{shard_idx}.csv"
        shard_report = work_dir / f"shard_{shard_idx}.json"
        test_df.filter(pl.col("molecule_id").cast(pl.String).is_in(ids)).write_parquet(shard_parquet)
        shard_env = dict(env)
        if gpu_ids:
            shard_env["CUDA_VISIBLE_DEVICES"] = gpu_ids[shard_idx]
        cmd = [
            sys.executable, "-m", entrypoint,
            "--bundle", str(bundle_dir),
            "--static-root", str(input_root),
            "--test", str(shard_parquet),
            "--out", str(shard_out),
            "--report", str(shard_report),
            *extra_args,
        ]
        jobs.append((cmd, shard_env))
        shard_outputs.append((shard_out, shard_report))

    with ThreadPoolExecutor(max_workers=n_shards) as pool:
        futs = [pool.submit(tracker.run, cmd, senv, shard_timeout_s) for cmd, senv in jobs]
        try:
            for fut in as_completed(futs):
                fut.result()
        except BaseException:
            tracker.cancel_all()
            raise

    merged: dict[str, str] = {}
    total_queries = 0
    total_fallbacks = 0
    for shard_out, shard_report in shard_outputs:
        rep = json.loads(shard_report.read_text(encoding="utf-8"))
        total_queries += int(rep.get("n_queries", 0))
        total_fallbacks += int(rep.get("n_fallbacks", 0))
        merged.update(_read_pred_csv(shard_out))

    if total_queries != len(sample_ids):
        raise RuntimeError(f"query count mismatch: shards reported {total_queries}, sample has {len(sample_ids)}")

    rate = total_fallbacks / len(sample_ids)
    if rate > max_fallback_rate:
        raise RuntimeError(f"fallback rate {rate:.4f} ({total_fallbacks}/{len(sample_ids)}) exceeded limit {max_fallback_rate:.4f}")

    missing = [mid for mid in sample_ids if mid not in merged]
    if missing:
        raise RuntimeError(f"missing predictions for {len(missing)} sample_submission IDs (first: {missing[0]})")

    _atomic_write_csv(out_csv, [(mid, merged[mid]) for mid in sample_ids])
    return {
        "mode": "full_rerun",
        "shards": n_shards,
        "total_queries": total_queries,
        "total_fallbacks": total_fallbacks,
        "fallback_rate": rate,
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
    a = ap.parse_args()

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
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
