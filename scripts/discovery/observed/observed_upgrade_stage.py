"""Publish a sealed alternative reader over the exact 39303 immutable catalogue."""

from __future__ import annotations

import argparse
import io
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from casmi import disk, usage
from casmi.inverse import selection_production
from scripts.discovery import observed_bundle_stage as base
from scripts.discovery import observed_path_check as previous
from scripts.discovery import observed_upgrade_reader as reader
from scripts.discovery import observed_upgrade_weights as weights
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_bundle_build import digest
from scripts.discovery.observed_physical_stage import replace_once

BUNDLE = previous.ROOT / "bundle"
DENSITY = Path("data/tmp/discovery_selection_delivery_20261212/production")
D = base.DISCOVERY
MODULES = (
    "casmi/inverse/path_ops",
    "casmi/inverse/path_fast",
    "casmi/inverse/path_kernels",
    "casmi/inverse/path_fused",
    "casmi/inverse/path_marginal",
    "casmi/inverse/yield_reader",
    "casmi/inverse/selection_density",
    "casmi/inverse/selection_production",
    D + "observed_upgrade_reader",
    D + "observed_upgrade_runtime",
)


def code(pin):
    """Extend only the authenticated production source closure."""
    with ZipFile(io.BytesIO(verified(BUNDLE / "serve.zip", pin))) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    for name in MODULES:
        files[name + ".py"] = base.source_file(name).read_bytes()
    for name, defs, header in (
        (
            "casmi/inverse/cross_formula",
            "ARMS Coverage Reader",
            "import torch\nfrom torch import Tensor, nn\nfrom casmi.inverse import path_marginal, yield_reader",
        ),
        (
            D + "observed_cross",
            "hierarchy validate",
            "from casmi.inverse import path_marginal\nfrom scripts.discovery.observed_bundle import require",
        ),
    ):
        files[name + ".py"] = base.selected(base.source_file(name), defs, header)
    # Preserve the original candidate and exposure operations in their original
    # modules. Remove the previous weight loader and its physical readout.
    path = D + "observed_path_runtime.py"
    old = files[path]
    files[path] = (
        old[: old.index(b"def reader(")]
        + old[old.index(b"def arguments(") : old.index(b"@torch.no_grad()\ndef read(")]
    )
    path = D + "observed_physical_runtime.py"
    old = files[path]
    src = old[: old.index(b"from scripts.discovery.observed_path_runtime import physical, reader, read")]
    src = replace_once(src, b", bank, cert, gate):", b", bank, cert, gate, *, density=None):")
    anchor = b"    orders, audit = observed_early_rank.order("
    files[path] = replace_once(
        src,
        anchor,
        b"        from scripts.discovery.observed_upgrade_reader import shift\n"
        b"        adjust[gate] = shift(adjust[gate], bank.search.routes.group, density)\n" + anchor,
    )
    return files


def render(contract, launcher, pin=None):
    """Seal the command line as well as the serialized policy declaration."""
    if launcher:
        raw = verified(BUNDLE / "run.py", launcher)
        raw = replace_once(raw, b'("full", "products")', b'("products",)')
        raw = replace_once(raw, b"observed_physical_runtime", b"observed_upgrade_runtime")
    else:
        raw = replace_once(previous.render(), previous.PIN.encode(), pin.encode())
    raw = replace_once(raw, b'"cross"', json.dumps(contract.mode).encode())
    raw = replace_once(raw, b'"independent"', json.dumps(contract.arm).encode())
    compile(raw, "launcher", "exec")
    return raw


def transfer(source, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    disk.clone(source, dest, keep_times=True)
    require(digest(dest) == expected, "changed parent " + source.name)


def build(stage, contract, state):
    _, meta = weights.load(contract.arm, state)
    manifest = json.loads(verified(BUNDLE / "manifest.json", previous.PIN))
    baseline = json.loads(verified(previous.KERNEL.parent.parent / "local-proof.json", previous.PROOF))
    shared = baseline["reports"]["catalogue"]["members"]
    require(
        shared == {k: v for k, v in manifest["sizes"].items() if k not in previous.READER},
        "different parent inventory",
    )
    pins = manifest["pins"]
    del pins["independent"]
    pins.update(contract=asdict(contract), reader=meta["weights"])
    transfer(weights.ROOT / "state" / contract.arm / "reader.pt", stage / "reader.pt", pins["reader"])
    transfer(BUNDLE / "products.npy", stage / "products.npy", pins["products"])
    if contract.density != "none":
        pins["density"] = selection_production.RECEIPT
        for name, expected in (
            ("density.npz", selection_production.TABLE),
            ("receipt.json", pins["density"]),
        ):
            transfer(DENSITY / name, stage / "density" / name, expected)
    modules = code(pins["source"])
    with ZipFile(stage / "serve.zip", "x") as out:
        for name, source in sorted(modules.items()):
            compile(source, name, "exec")
            out.writestr(ZipInfo(name), source, compress_type=ZIP_DEFLATED)
    (stage / "run.py").write_bytes(render(contract, pins["launcher"]))
    pins.update(source=digest(stage / "serve.zip"), launcher=digest(stage / "run.py"))
    patch = {str(p.relative_to(stage)): p.stat().st_size for p in sorted(stage.rglob("*")) if p.is_file()}
    require(
        {Path(k).parts[0] for k in shared}.isdisjoint(Path(k).parts[0] for k in patch),
        "conflicting mount roots",
    )
    doc = dict(schema=manifest["schema"], pins=pins, sizes=shared | patch)
    header = stage / "manifest.json"
    header.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    return digest(header), sum(patch.values()) + header.stat().st_size


def publish(contract, state):
    out = weights.ROOT / "-".join((contract.arm, contract.mode, contract.density))
    require(not out.exists() and not out.is_symlink(), "already published")
    with TemporaryDirectory(dir=weights.ROOT) as tmp:
        dest = Path(tmp)
        stage = dest / "bundle"
        stage.mkdir()
        pin, size = build(stage, contract, state)
        (dest / "launch.py").write_bytes(render(contract, None, pin))
        proof = dict(
            manifest=pin,
            launch=digest(dest / "launch.py"),
            state=state,
            catalogue=previous.PROOF,
            producer=digest(Path(__file__)),
            bytes=size,
            parent=previous.PIN,
            contract=asdict(contract),
        )
        (dest / "patch.json").write_text(json.dumps(proof, indent=2) + "\n")
        dest.rename(out)
    print(out, digest(out / "patch.json"), proof)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm")
    cli.add_argument("mode", choices=reader.MODES)
    cli.add_argument("density", choices=reader.DENSITIES)
    cli.add_argument("state")
    args = cli.parse_args()
    with usage.Scope() as resources:
        publish(reader.Contract(args.arm, args.mode, args.density), args.state)
    print(usage.process(), resources.report())
