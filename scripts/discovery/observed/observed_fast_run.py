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
    "observed_fast.py": "2c7f6d1d7cb15d47215e5d3d65f015cee23f512342e4a33a60129c69725edb00",
    "observed_fast_order.py": "27605cf67329992e3fffcda1bd1cff83229d2f96b2e5490c04e40eebed9cc028",
    "observed_bundle_kaggle.py": "3ef38c8c77670395f42b7245e5dec4af4108c8de734da76fa448391abb641ff1",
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
