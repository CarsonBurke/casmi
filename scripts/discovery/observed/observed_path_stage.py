"""Add the single two-boundary likelihood to an authenticated immutable deployment."""

from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import torch

from casmi import disk, usage
from scripts.discovery import event_fit, path_reader_fit
from scripts.discovery import observed_bundle_stage as base
from scripts.discovery import observed_physical_stage as prior
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_bundle_build import digest
from scripts.discovery.observed_path_reference import FIT, ROOT

PARENT = prior.ROOT / "bundle"
MANIFEST = "698e43b8c78a1b2e83bd99944849d128eb8cd00c35b6d4f39116a3d0fc6dcf8c"
D = base.DISCOVERY
MODULES = (
    "casmi/inverse/cleavage_two_features",
    "casmi/inverse/cleavage_two_pack",
    "casmi/inverse/path_reader",
    D + "ion_two_cut_graph",
    D + "ion_two_cut_match",
    D + "observed_two_portable",
    D + "observed_path_runtime",
)
SLICES = {
    "ion_two_cut": ("TRANSFER Inventory Inputs", ""),
    "ion_two_cut_cache": ("Prefix", ""),
    "ion_two_cut_build": (
        "ARGS",
        "from scripts.discovery import ion_two_cut_cache as cache, ion_two_cut_graph as graph",
    ),
    "ion_two_cut_raw": (
        "_validate",
        "from scripts.discovery import ion_bridge_match\nfrom scripts.discovery.observed_sites import require",
    ),
    "observed_two_channel": (
        "Inputs _carrier _filter _pair _merge _events _wrap assign",
        """from numba import njit
from scripts.discovery import ion_two_cut as k2, ion_two_cut_match as match, ion_two_cut_raw as raw
from scripts.discovery import observed_bridge as bridge, observed_bridge_channel as modal
from scripts.discovery.observed_sites import require""",
    ),
    "path_reader_fit": (
        "budget",
        f"from scripts.discovery import cleavage_fit\nBATCH = {path_reader_fit.BATCH}",
    ),
}


def code(pins):
    with ZipFile(io.BytesIO(verified(PARENT / "serve.zip", pins["source"]))) as previous:
        modules = {name: previous.read(name) for name in previous.namelist()}
    for name in MODULES:
        modules[name + ".py"] = base.source_file(name).read_bytes()
    for name, (defs, header) in SLICES.items():
        modules[D + name + ".py"] = base.selected(base.source_file(D + name), defs, header)
    # Preserve the exact calibrated admission program. Drop the earlier reader and
    # redirect only the projection, learned state and response computation.
    name = D + "observed_physical_runtime.py"
    old = modules[name]
    src = (
        old[: old.index(b"def physical(")]
        + old[old.index(b"def features(") : old.index(b"@torch.no_grad()\ndef read(")]
    )
    src += b"from scripts.discovery.observed_path_runtime import physical, reader, read\n\n"
    src += old[old.index(b"def run(") :]
    src = prior.replace_once(src, b'arm == "environment"', b'arm == "independent"')
    src = prior.replace_once(
        src, b"events=len(exposure.hits)", b"events=len(exposure[0].hits), secondary=len(exposure[1].hits)"
    )
    modules[name] = src
    return modules


def install(stage):
    baseline = json.loads(verified(PARENT / "manifest.json", MANIFEST))
    pins = baseline["pins"]
    modules = code(pins)
    for name, size in baseline["sizes"].items():
        path = PARENT / name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == size, "changed parent")
        if name not in ("serve.zip", "run.py", "environment.pt"):
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            disk.clone(path, stage / name, keep_times=True)
    declaration = event_fit.verify(path_reader_fit, FIT)
    state = torch.load(
        io.BytesIO(verified(Path(declaration["parent"]["artifact"]), declaration["weights"])),
        weights_only=True,
        map_location="cpu",
    )
    require(tuple(state) == path_reader_fit.ARMS, "wrong reader")
    torch.save(state["independent"], stage / "independent.pt")
    del pins["environment"]
    with ZipFile(stage / "serve.zip", "x") as out:
        for name, source in sorted(modules.items()):
            compile(source, name, "exec")
            out.writestr(ZipInfo(name), source, compress_type=ZIP_DEFLATED)
    script = prior.replace_once(
        verified(PARENT / "run.py", pins["launcher"]), b'("environment",)', b'("independent",)'
    )
    compile(script, "run.py", "exec")
    (stage / "run.py").write_bytes(script)
    pins.update(
        launcher=digest(stage / "run.py"),
        source=digest(stage / "serve.zip"),
        independent=digest(stage / "independent.pt"),
    )
    sizes = {str(p.relative_to(stage)): p.stat().st_size for p in sorted(stage.rglob("*")) if p.is_file()}
    doc = dict(schema=baseline["schema"], pins=pins, sizes=sizes)
    (stage / "manifest.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(
        digest(stage / "manifest.json"),
        sum(sizes.values()),
        pins["source"],
        pins["launcher"],
        pins["independent"],
    )


def publish():
    root = ROOT / "bundle"
    require(not root.exists() and not root.is_symlink(), "already staged")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        install(stage)
        stage.rename(root)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(usage.process(), scope.report())
