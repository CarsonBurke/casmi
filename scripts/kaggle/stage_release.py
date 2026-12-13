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


def _archive_src(repo: Path, dst_tar: Path, *, live_tree: bool = False) -> None:
    if not live_tree:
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
    shard_timeout_s: float = 7200.0,
    commit_timeout_s: float = 300.0,
    repo: Path = ROOT,
    live_tree: bool = False,
) -> dict:
    parts = entrypoint.split(".")
    if not entrypoint or not all(part.isidentifier() and not keyword.iskeyword(part) for part in parts):
        raise ValueError(f"invalid dotted module entrypoint: {entrypoint!r}")
    if parts[0] == "casmi":
        rel_mod = repo / "src" / Path(*parts)
        if not (rel_mod.with_suffix(".py").is_file() or (rel_mod / "__init__.py").is_file()):
            raise FileNotFoundError(f"entrypoint module not found under {repo / 'src'}: {entrypoint!r}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _archive_src(repo, out_dir / "src.tar.gz", live_tree=live_tree)

    art_dir = out_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    for rel, src in sorted(artifacts.items()):
        src = Path(src)
        if not src.exists():
            raise FileNotFoundError(f"artifact not found: {src}")
        dst = art_dir / rel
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

    manifest = {
        "schema": SCHEMA,
        "name": name,
        "git_head": _git_head(repo),
        "serve": {
            "entrypoint": entrypoint,
            "args": list(serve_args or ()),
            "max_fallback_rate": max_fallback_rate,
            "commit_smoke_n": commit_smoke_n,
            "shard_timeout_s": shard_timeout_s,
            "commit_timeout_s": commit_timeout_s,
        },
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
        artifacts[rel] = Path(src)

    manifest = stage_release(
        out_dir=a.out,
        name=a.name,
        entrypoint=a.entrypoint,
        artifacts=artifacts,
        wheels_dir=wheels_dir,
        serve_args=a.serve_arg,
        max_fallback_rate=a.max_fallback_rate,
        commit_smoke_n=a.commit_smoke_n,
        live_tree=a.live_tree,
    )
    print(json.dumps({"staged": str(a.out), "files": len(manifest["files"]), "git_head": manifest["git_head"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
