"""Emit the pinned ion provider into the standard v13 post-calibration interface."""

import base64
import inspect
import json
import os
import zlib
from pathlib import Path

ROOT = Path("data/tmp/discovery_v13_portable_ion_20261212").resolve()
PIN = "812f1702e1e6e02ec3aa97dc936fcba992841f2e0ca77b1372121a4f09391f38"
MODEL = "marvintmb/casmi-discovery-inverse/pytorch/triad/1"
WEIGHTS = "5c5738bc86fee77be868d4043935521a2bfa738b6840b7c06b05db66d1307384"
PAYLOAD = b""


def install(input_root):
    import hashlib
    import importlib

    owner, name, _, slug, version = MODEL.split("/")
    parents = (input_root / "models" / owner, input_root / owner, input_root)
    files = {
        (base / name / framework / slug / version / "triad.pt").resolve()
        for base in parents
        for framework in ("pytorch", "pyTorch", "PyTorch")
        if (base / name / framework / slug / version / "triad.pt").is_file()
    }
    if len(files) != 1:
        raise ValueError("expected one triad mount")
    weights = files.pop()
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS:
        raise ValueError("different triad checkpoint")
    # Materialize Python sources beside the patched serving code so Triton and Numba
    # can inspect their source locations. No spectrum or graph is persisted here.
    path = Path(__file__).parent.parent / "discovery/discovery_triad"
    path.mkdir(exist_ok=True)
    for file, source in json.loads(zlib.decompress(base64.b64decode(PAYLOAD))).items():
        output = path / file
        if not output.exists():
            with output.open("xb") as f:
                f.write(source.encode())
        elif output.read_bytes() != source.encode():
            raise ValueError("different triad source")
    importlib.invalidate_caches()
    return importlib.import_module("casmi.discovery_triad.runtime"), weights


def evidence(slots, scores, *, queries_path, query_store_dir, raw_test, input_root, workers):
    if not len(slots):
        return None, None
    runtime, weights = install(input_root)
    head, updates = runtime.evaluate(
        slots, scores, raw_test=raw_test, queries_path=queries_path, workers=workers, weights=weights
    )
    return head.delta(scores, updates[1], slope=0.25), None


def render():
    from scripts.discovery import v13_portable as stage

    candidate = ROOT / "candidate"
    spec = json.loads(stage.parent._verified(candidate / "release.json", PIN))
    if spec["weights"]["sha256"] != WEIGHTS:
        raise ValueError("mismatched weights")
    sources = {}
    for file, pin in spec["files"].items():
        if Path(file).name != file or not file.endswith(".py"):
            raise ValueError(file)
        sources[file] = stage.parent._verified(candidate / "ion" / file, pin).decode()
    data = base64.b64encode(zlib.compress(json.dumps(sources, sort_keys=True).encode(), 9))
    imports = "import base64, json, zlib\nfrom pathlib import Path\n"
    constants = f"MODEL = {MODEL!r}\nWEIGHTS = {WEIGHTS!r}\nPAYLOAD = {data!r}\n"
    return (imports + constants + inspect.getsource(install) + "\n" + inspect.getsource(evidence)).encode()


def recipe():
    return dict(
        models=[MODEL],
        plans={"original": {}, "weak": {"ion": 1.0}},
        selected="weak",
        modules={"ion": render()},
    )


def build():
    from scripts.discovery import v13_portable as stage

    root = ROOT / "offline"
    stage.parent._verified(ROOT / "triad.pt", WEIGHTS)
    model = root / "model"
    model.mkdir(parents=True)
    os.link(ROOT / "triad.pt", model / "triad.pt")
    proof = stage.build(root / "kernel", "casmi-v13-triad", **recipe())
    proof.update(candidate=PIN, weights=WEIGHTS, mount=MODEL, allow_promotion=False)
    path = root / "release.json"
    with path.open("x") as f:
        json.dump(proof, f, sort_keys=True, indent=2)
    print(stage.checksum(path.read_bytes()), proof)


if __name__ == "__main__":
    build()
