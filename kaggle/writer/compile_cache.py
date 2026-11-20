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


def writer_binding(release: Path) -> str:
    files = json.loads((release / "casmi-release.json").read_text())["files"]
    model = {name: receipt for name, receipt in files.items() if name.startswith("src/") or name == "run/best.pt"}
    return hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()


def gpu_binding(device) -> list:
    import torch

    gpu = torch.cuda.get_device_properties(device)
    return [gpu.name, gpu.major, gpu.minor]


def runtime_binding(gpu: list) -> dict:
    import torch
    import triton

    source = importlib.util.find_spec("casmi.aligned.serve").origin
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
    import torch

    manifest = json.loads((archive / MANIFEST).read_text())
    if manifest["writer"] != writer_binding(release) or manifest["runtime"] != runtime_binding(gpu):
        print("writer compiler archive does not match the writer or runtime", flush=True)
        return
    payload = (archive / PAYLOAD).read_bytes()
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

    from casmi.aligned import serve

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
