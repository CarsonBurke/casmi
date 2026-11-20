"""Run the frozen writer with an optional, device-bound compiler archive."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

MANIFEST = "casmi-writer-compiler.json"
PAYLOAD = "writer-compiler.bin"


def writer_binding(release: Path) -> str:
    files = json.loads((release / "casmi-release.json").read_text())["files"]
    model = {name: receipt for name, receipt in files.items() if name.startswith("src/") or name == "run/best.pt"}
    return hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()


def runtime_binding(device) -> dict:
    import torch
    import triton

    from casmi.aligned import serve

    gpu = torch.cuda.get_device_properties(device)
    return {
        "torch": str(torch.__version__),
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": sys.implementation.cache_tag,
        "machine": platform.machine(),
        "gpu": [gpu.name, gpu.major, gpu.minor],
        "matmul": torch.get_float32_matmul_precision(),
        "source": str(Path(serve.__file__).resolve()),
    }


def restore(release: Path, archive: Path, device) -> None:
    import torch

    manifest = json.loads((archive / MANIFEST).read_text())
    if manifest["writer"] != writer_binding(release) or manifest["runtime"] != runtime_binding(device):
        print("writer compiler archive does not match the writer or runtime", flush=True)
        return
    payload = (archive / PAYLOAD).read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["sha256"]:
        raise ValueError("writer compiler archive digest mismatch")
    if torch.compiler.load_cache_artifacts(payload) is None:
        raise ValueError("writer compiler archive could not be loaded")
    print(f"restored writer compiler archive ({len(payload)} bytes)", flush=True)


def export(release: Path, out: Path, device) -> None:
    import torch

    saved = torch.compiler.save_cache_artifacts()
    if saved is None:
        raise ValueError("the writer produced no compiler cache")
    payload, _ = saved
    out.mkdir(parents=True, exist_ok=False)
    (out / PAYLOAD).write_bytes(payload)
    record = {"writer": writer_binding(release), "runtime": runtime_binding(device),
              "sha256": hashlib.sha256(payload).hexdigest()}
    (out / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")
    print(f"exported writer compiler archive ({len(payload)} bytes)", flush=True)


def main(release: Path, arguments: list[str]) -> None:
    from casmi.aligned import serve

    archive = os.environ.get("CASMI_WRITER_COMPILER_ARCHIVE")
    destination = os.environ.get("CASMI_WRITER_COMPILER_OUT")
    sys.argv = [serve.__file__, *arguments]
    if archive is None and destination is None:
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
        # The frozen loader configures the allocator before CUDA initialises.
        if archive is not None:
            restore(release, Path(archive), device)
        return served

    serve.Served.load = staticmethod(load)
    serve.main()
    if destination is not None:
        if device is None:
            raise ValueError("writer did not load a model for compiler archive export")
        export(release, Path(destination), device)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
