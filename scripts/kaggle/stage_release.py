from __future__ import annotations

import argparse
import hashlib
import json
import keyword
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WHEELS = ROOT / "data/kaggle/assets/wheels"
MANIFEST_NAME = "casmi-release.json"
SCHEMA = "casmi.release.v1"
DEFAULT_SHARD_TIMEOUT_S = 28800.0
DEFAULT_SOFT_DEADLINE_S = 23400.0
DEFAULT_COMMIT_TIMEOUT_S = 900.0


def _sha256(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            total += len(chunk)
    return total, h.hexdigest()


def _git_head(repo: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _check_clean_src(repo: Path) -> None:
    out = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--", "src/casmi"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if out:
        sample = "; ".join(out.splitlines()[:5])
        raise RuntimeError(f"uncommitted changes under src/casmi ({sample}); commit them or pass --live-tree")


def _archive_src(repo: Path, dst_tar: Path, *, live_tree: bool = False) -> None:
    if not live_tree:
        _check_clean_src(repo)
        subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(dst_tar), "HEAD", "src/casmi"],
            check=True,
        )
        return
    src_casmi = repo / "src/casmi"
    with tarfile.open(dst_tar, "w:gz") as tf:
        for path in sorted(src_casmi.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            tf.add(path, arcname=str(path.relative_to(repo)), recursive=False)


def _verify_archived_entrypoint(src_tar: Path, entrypoint: str) -> None:
    parts = entrypoint.split(".")
    if parts[0] != "casmi":
        return
    rel_py = Path("src", *parts).with_suffix(".py").as_posix()
    rel_pkg = (Path("src", *parts) / "__main__.py").as_posix()
    with tarfile.open(src_tar, "r:gz") as tf:
        names = set(tf.getnames())
    if rel_py not in names and rel_pkg not in names:
        raise FileNotFoundError(f"entrypoint {entrypoint!r} not found in {src_tar} (checked {rel_py}, {rel_pkg})")


def _validate_artifact_rel(rel: str) -> Path:
    p = Path(rel)
    if not rel or p.is_absolute() or not p.parts or ".." in p.parts:
        raise ValueError(f"invalid artifact relative path: {rel!r}")
    return p


def stage_release(
    *,
    out_dir: Path,
    name: str,
    entrypoint: str,
    artifacts: dict[str, Path],
    wheels_dir: Path | None = None,
    serve_args: list[str] | None = None,
    max_fallback_rate: float = 0.05,
    commit_smoke_n: int = 5,
    shard_timeout_s: float = DEFAULT_SHARD_TIMEOUT_S,
    soft_deadline_s: float | None = DEFAULT_SOFT_DEADLINE_S,
    commit_timeout_s: float = DEFAULT_COMMIT_TIMEOUT_S,
    repo: Path = ROOT,
    live_tree: bool = False,
) -> dict:
    parts = entrypoint.split(".")
    if not entrypoint or not all(part.isidentifier() and not keyword.iskeyword(part) for part in parts):
        raise ValueError(f"invalid dotted module entrypoint: {entrypoint!r}")
    norm_soft_deadline = None if (soft_deadline_s is None or soft_deadline_s <= 0.0) else float(soft_deadline_s)
    if shard_timeout_s > 0.0 and norm_soft_deadline is not None and norm_soft_deadline >= shard_timeout_s:
        raise ValueError(f"soft_deadline_s ({norm_soft_deadline}) must be smaller than shard_timeout_s ({shard_timeout_s})")
    for rel in artifacts:
        _validate_artifact_rel(rel)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_tar = out_dir / "src.tar.gz"
    _archive_src(repo, src_tar, live_tree=live_tree)
    _verify_archived_entrypoint(src_tar, entrypoint)

    art_dir = out_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    for rel, src in sorted(artifacts.items()):
        src = Path(src)
        if not src.exists():
            raise FileNotFoundError(f"artifact not found: {src}")
        dst = art_dir / _validate_artifact_rel(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    if wheels_dir is not None:
        wdir = Path(wheels_dir)
        wheels = sorted(wdir.glob("*.whl"))
        if not wheels:
            raise FileNotFoundError(f"no .whl files in {wdir}")
        dst_wheels = out_dir / "wheels"
        dst_wheels.mkdir(parents=True, exist_ok=True)
        for whl in wheels:
            shutil.copy2(whl, dst_wheels / whl.name)

    files: dict[str, dict[str, int | str]] = {}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name == MANIFEST_NAME:
            continue
        size, digest = _sha256(p)
        files[p.relative_to(out_dir).as_posix()] = {"bytes": size, "sha256": digest}

    serve_cfg: dict[str, object] = {
        "entrypoint": entrypoint,
        "args": list(serve_args or ()),
        "max_fallback_rate": max_fallback_rate,
        "commit_smoke_n": commit_smoke_n,
        "shard_timeout_s": shard_timeout_s,
        "soft_deadline_s": norm_soft_deadline,
        "commit_timeout_s": commit_timeout_s,
    }

    manifest = {
        "schema": SCHEMA,
        "name": name,
        "git_head": _git_head(repo),
        "live_tree": bool(live_tree),
        "serve": serve_cfg,
        "files": files,
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--entrypoint", required=True)
    ap.add_argument("--artifact", action="append", default=[], help="relpath=srcpath")
    ap.add_argument("--wheels-dir", type=Path, default=None)
    ap.add_argument("--include-wheels", action="store_true")
    ap.add_argument("--serve-arg", action="append", default=[])
    ap.add_argument("--max-fallback-rate", type=float, default=0.05)
    ap.add_argument("--commit-smoke-n", type=int, default=5)
    ap.add_argument("--shard-timeout-s", type=float, default=DEFAULT_SHARD_TIMEOUT_S)
    ap.add_argument("--soft-deadline-s", type=float, default=DEFAULT_SOFT_DEADLINE_S)
    ap.add_argument("--commit-timeout-s", type=float, default=DEFAULT_COMMIT_TIMEOUT_S)
    ap.add_argument("--live-tree", action="store_true")
    a = ap.parse_args()

    wheels_dir = a.wheels_dir
    if wheels_dir is None and a.include_wheels:
        wheels_dir = DEFAULT_WHEELS

    artifacts: dict[str, Path] = {}
    for item in a.artifact:
        rel, sep, src = item.partition("=")
        if not sep:
            raise ValueError(f"expected rel=src for --artifact, got {item!r}")
        if rel in artifacts:
            raise ValueError(f"duplicate --artifact key: {rel!r}")
        artifacts[rel] = Path(src)

    soft_deadline = None if a.soft_deadline_s <= 0.0 else a.soft_deadline_s
    manifest = stage_release(
        out_dir=a.out,
        name=a.name,
        entrypoint=a.entrypoint,
        artifacts=artifacts,
        wheels_dir=wheels_dir,
        serve_args=a.serve_arg,
        max_fallback_rate=a.max_fallback_rate,
        commit_smoke_n=a.commit_smoke_n,
        shard_timeout_s=a.shard_timeout_s,
        soft_deadline_s=soft_deadline,
        commit_timeout_s=a.commit_timeout_s,
        live_tree=a.live_tree,
    )
    print(
        json.dumps(
            {
                "staged": str(a.out),
                "files": len(manifest["files"]),
                "git_head": manifest["git_head"],
                "live_tree": manifest["live_tree"],
                "shard_timeout_s": manifest["serve"]["shard_timeout_s"],
                "soft_deadline_s": manifest["serve"].get("soft_deadline_s"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
