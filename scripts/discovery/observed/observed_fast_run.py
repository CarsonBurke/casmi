"""Opt-in, offline accelerator for the evidence.joint.cross launcher.

Run with python -I. Use --pack FILE to prepare one self-contained kernel source.
The mounted bundle stays unchanged. The measured .04 error guard is empirical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PIN = "a3cb0b6978fe1f0d41323aaed539a3156ce8b0749395fd4df87c5a85d79c7f42"
ADDONS = {
    "observed_fast.py": "7324ad9a9d41af2e0fd918ab03c481f9326c22bea846042c54ff566d8a05e52d",
    "observed_fast_order.py": "28a4b4f8cd890f331555273157ddcd81dd9444429523e326a2b5713f34e0579c",
    "observed_bundle_kaggle.py": "fcd245fdf2ab716bc0905924b040e7172dde61d835db4a47537f3120079f5d66",
}
EMBEDDED = {}


def validated(payload, digest):
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("unexpected code or deployment")
    return payload


def sources():
    for name, digest in ADDONS.items():
        raw = EMBEDDED[name] if EMBEDDED else Path(__file__).with_name(name).read_bytes()
        yield name, validated(raw, digest)


def pack(output):
    """Embed only the two verified accelerator sources and the existing mount resolver."""
    if EMBEDDED:
        raise ValueError("already packaged")
    text = Path(__file__).read_text()
    prefix, marker, suffix = text.partition("EMBEDDED = {}\n")
    if not marker or not suffix:
        raise ValueError("missing packaging marker")
    with output.open("x") as f:
        f.write(prefix + f"EMBEDDED = {dict(sources())!r}\n" + suffix)


def install(root, test, work):
    for name, raw in sources():
        with (work / name).open("xb") as f:
            f.write(raw)
    if root is None:
        resolve = runpy.run_path(str(work / "observed_bundle_kaggle.py"))["paths"]
        launcher, test = resolve(Path("/kaggle/input"))
        root = launcher.parent
    doc = json.loads(validated((root / "manifest.json").read_bytes(), PIN))
    path = root / "run.py"
    validated(path.read_bytes(), doc["pins"]["launcher"])
    pins = runpy.run_path(str(path))["install"](root, PIN, work)
    for name in ("observed_fast.py", "observed_fast_order.py"):
        target = work / "scripts" / "discovery" / name
        if target.exists():
            raise ValueError("source conflicts with the signed bundle")
        (work / name).rename(target)
    return root, test, pins


def compatible(torch):
    """Fall back before catalogue I/O on runtimes missing tensor-core FP32 output."""
    try:
        from scripts.discovery import observed_fast_order
    except ImportError:
        return None
    try:
        x = torch.ones((8, 8), device="cuda", dtype=torch.float16)
        torch.mm(x, x, out_dtype=torch.float32)
    except (TypeError, RuntimeError):
        return None
    return observed_fast_order


def run(root, test, pins, output):
    import torch

    from scripts.discovery import observed_bank_io, runtime
    from scripts.discovery import observed_bundle_runtime as serving

    sample = test.with_name("sample_submission.csv")
    fast = compatible(torch)
    if fast is None:
        print("Using signed FP32 projection on this runtime", flush=True)
        return serving.run(root, pins, test, output, "evidence", "joint", "cross", sample)
    table = serving.bank(root, test, pins)
    cert = serving.Certificates(root / "identity", pins["identity"])
    with torch.inference_mode():
        model = runtime.restore(root / "structure.pt", pins["structure"])
        m, audit = fast.serve(runtime, table, model, observed_bank_io.Stream, cert, bound=0.04)
        del model
        scores = serving.transfer(root, pins, table, m, "evidence", "joint", "cross")
    selected = serving.select(m, scores)
    fallback = serving.fill_short(root, test, table, cert, selected)
    text = serving.read_smiles(root / "identity", selected, pins["identity"])
    serving.submit(output, table.ids, text, sample)
    print(json.dumps(dict(audit=audit, owners=len(table.ids), physical=len(table.sid), fallback=fallback)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--test", type=Path)
    p.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = p.parse_args()
    if args.pack:
        return pack(args.pack)
    if (args.root is None) != (args.test is None):
        p.error("supply both --root and --test or use the mounted competition inputs")
    if not sys.flags.isolated:
        os.execv(sys.executable, [sys.executable, "-I", "-u", str(Path(__file__).resolve()), *sys.argv[1:]])
    os.environ.update(
        POLARS_MAX_THREADS="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        root, test, pins = install(args.root, args.test, Path(tmp).resolve())
        run(root, test, pins, args.output)


if __name__ == "__main__":
    main()
