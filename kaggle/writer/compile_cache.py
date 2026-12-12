"""Run the frozen writer with an optional, device-bound compiler archive."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

MANIFEST = "casmi-writer-compiler.json"
PAYLOAD = "writer-compiler.bin"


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
    """Confine `path` (logical path, raw symlink target, resolved target + forbidden-path guard) to `allow_root` BEFORE open()."""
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


def writer_binding(release: Path) -> str:
    _assert_confined_path(release, allow_root=release, context="compile_cache.writer_binding:release")
    manifest_p = release / "casmi-release.json"
    _assert_confined_path(manifest_p, allow_root=release, context="compile_cache.writer_binding:casmi-release.json")
    files = json.loads(manifest_p.read_text())["files"]
    model = {name: receipt for name, receipt in files.items() if name.startswith("src/") or name == "run/best.pt"}
    return hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()


def gpu_binding(device) -> list:
    import torch

    gpu = torch.cuda.get_device_properties(device)
    return [gpu.name, gpu.major, gpu.minor]


def runtime_binding(gpu: list) -> dict:
    import torch
    import triton

    source = importlib.util.find_spec("casmi.models.aligned.serve").origin
    return {
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": sys.implementation.cache_tag,
        "machine": platform.machine(),
        "gpu": gpu,
        "source": str(Path(source).resolve()),
    }


def restore(release: Path, archive: Path, gpu: list) -> None:
    archive_root = Path(archive)
    release_root = Path(release)
    # Enforce attachment confinement + forbidden-path guard on BOTH manifest AND `writer-compiler.bin` BEFORE open()!
    _assert_confined_path(archive_root, allow_root=archive_root, context="compile_cache.restore:archive")
    manifest_p = archive_root / MANIFEST
    _assert_confined_path(manifest_p, allow_root=archive_root, context="compile_cache.restore:manifest")
    payload_p = archive_root / PAYLOAD
    _assert_confined_path(payload_p, allow_root=archive_root, context="compile_cache.restore:payload")
    if not manifest_p.is_file():
        raise FileNotFoundError(f"writer compiler descriptor missing or not a regular file: {manifest_p}")
    if not payload_p.is_file() or payload_p.stat().st_size <= 0:
        raise FileNotFoundError(f"writer compiler payload missing, empty, or not a regular file: {payload_p}")
    _assert_confined_path(release_root, allow_root=release_root, context="compile_cache.restore:release")
    _assert_confined_path(
        release_root / "casmi-release.json",
        allow_root=release_root,
        context="compile_cache.restore:release_manifest",
    )

    import torch

    manifest = json.loads(manifest_p.read_text())
    if manifest["writer"] != writer_binding(release_root) or manifest["runtime"] != runtime_binding(gpu):
        print("writer compiler archive does not match the writer or runtime", flush=True)
        return
    # Re-verify confinement right before opening `writer-compiler.bin`
    _assert_confined_path(payload_p, allow_root=archive_root, context="compile_cache.restore:payload")
    payload = payload_p.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError("writer compiler archive digest mismatch")
    if torch.compiler.load_cache_artifacts(payload) is None:
        raise ValueError("writer compiler archive could not be loaded")
    print(f"restored writer compiler archive ({len(payload)} bytes)", flush=True)


def export(release: Path, out: Path, gpu: list) -> None:
    import torch

    saved = torch.compiler.save_cache_artifacts()
    if saved is None:
        raise ValueError("the writer produced no compiler cache")
    payload, _ = saved
    out.mkdir(parents=True, exist_ok=False)
    (out / PAYLOAD).write_bytes(payload)
    record = {"writer": writer_binding(release), "runtime": runtime_binding(gpu),
              "sha256": hashlib.sha256(payload).hexdigest()}
    (out / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    print(f"exported writer compiler archive ({len(payload)} bytes)", flush=True)


def main(release: Path, arguments: list[str]) -> None:
    archive = os.environ.get("CASMI_WRITER_COMPILER_ARCHIVE")
    destination = os.environ.get("CASMI_WRITER_COMPILER_OUT")
    if archive is not None:
        # Restore before the writer loads a model or imports its scoring code.
        # A child probes the visible device without initialising CUDA here.
        gpu = json.loads(subprocess.check_output([sys.executable, __file__, "--gpu-binding"]))
        restore(release, Path(archive), gpu)

    from casmi.models.aligned import serve

    sys.argv = [serve.__file__, *arguments]
    if destination is None:
        serve.main()
        return
    if not hasattr(serve, "Served"):
        raise ValueError("this frozen writer does not support compiler archive setup")
    original = serve.Served.load
    device = None

    def load(*args, **kwargs):
        nonlocal device
        served = original(*args, **kwargs)
        device = served.device
        return served

    serve.Served.load = staticmethod(load)
    serve.main()
    if destination is not None:
        if device is None:
            raise ValueError("writer did not load a model for compiler archive export")
        export(release, Path(destination), gpu_binding(device))


if __name__ == "__main__":
    if sys.argv[1:] == ["--gpu-binding"]:
        print(json.dumps(gpu_binding("cuda")))
    else:
        main(Path(sys.argv[1]), sys.argv[2:])
