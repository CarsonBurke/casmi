"""Assemble the portable graph, transition and full-scan readers from their inference dependencies."""

from __future__ import annotations

import io
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from casmi import usage
from scripts.discovery import observed_bundle_stage as source
from scripts.discovery.observed_bundle import verified
from scripts.discovery.observed_geometry_probe import ROOT
from scripts.discovery.observed_physical_stage import replace_once
from scripts.discovery.observed_upgrade_weights import ROOT as UPSTREAM
from scripts.discovery.refit_model_data import digest, require

D = "scripts/discovery/"
C = "casmi/inverse/"
BASE = UPSTREAM / "separated-hierarchy-fixed/bundle"
MANIFEST = "1ffbb30063a3e8cc6af63bc7f83378c26231603b39fac1d4e0f4624b03e91701"
ARCHIVE = ROOT / "geometry.zip"
TORCH = "import torch, triton\nimport triton.language as tl"
CPU = "from numba import njit"
CHECK = "from scripts.discovery.observed_bundle import require"

MODULES = (
    C + "scan_context",
    C + "observed_regime",
    C + "observed_acquisition",
    C + "trajectory_site_inputs",
    C + "trajectory_site_pack",
    C + "trajectory_site",
    C + "path_primary",
    C + "scan_marks",
    C + "conditional_cleavage",
    C + "cooperative_cleavage",
    D + "observed_geometry",
    D + "observed_geometry_device",
)
SLICES = {
    D + "observed_ion_tail": (
        "FRAGMENT RETAINED WIDTH _locate _decode",
        CPU + "\nfrom scripts.discovery import rel_ions_encode as observations",
    ),
    D + "path_ladder_virtual_issue": ("_check_carrier", CPU),
    D + "path_primary_issue": ("Geometry _counts", CPU + "\nfrom typing import NamedTuple"),
    D + "trajectory_ladder": (
        "BYTES PEAKS Mark _address _pair_keys _pairs ladder",
        f"{CPU}\n{CHECK}\nfrom scripts.discovery import ion_bridge_match as match",
    ),
    D + "trajectory_ladder_marks": (
        "DIM _group _moments moments",
        CPU + "\nfrom scripts.discovery import trajectory_ladder as operator",
    ),
    C + "trajectory_ladder": ("gather", "import torch"),
    C + "internal_loss": ("pair_exposure cache", "import torch"),
    D + "path_ladder_table": (
        "_owners _rows Ladder",
        f"{TORCH}\n{CHECK}\nfrom casmi.inverse import trajectory_ladder",
    ),
    D + "path_ladder_virtual": (
        "_primary Primary",
        f"{TORCH}\n{CHECK}\nfrom scripts.discovery import path_ladder_table as ladder",
    ),
}


def native(source_bytes):
    """Keep graph topology next to each joint K1/K2 tile until that tile is compacted."""
    replacements = (
        (
            b"from casmi.compile_cache import grant",
            b"from casmi.compile_cache import grant\nfrom scripts.discovery import observed_geometry as extra",
        ),
        (
            b"return span, sites, first, k2.Inventory(off, ring, group, exposure)",
            b"second = k2.Inventory(off, ring, group, exposure)\n"
            b"    return span, sites, first, second, extra.topology(cols, first, second)",
        ),
        (b"    done = 1", b"    geometry = extra.Geometry(n)\n    done = 1"),
        (b"first, second in _project", b"first, second, layout in _project"),
        (b"        done = hi", b"        geometry.add(lo, hi, layout)\n        done = hi"),
        (
            b"    return sites, first, second",
            b"    return sites, first, second, geometry.finish(cut_off, ring_off)",
        ),
        (b"first, second = drawings(", b"first, second, topology = drawings("),
        (b"return virtual, paired", b"return virtual, paired, topology"),
    )
    for before, after in replacements:
        source_bytes = replace_once(source_bytes, before, after)
    return source_bytes


def precision(files):
    """Keep Triton adjacency and span operations in FP32 even on Turing.

    Scatter addresses and packed native labels are integer. Round the two completed
    matrices once to BF16 via torch. Every other optional BF16 gather has a torch
    implementation, and runs there on devices without native BF16 arithmetic.
    """
    name = C + "trajectory_site_pack.py"
    body = files[name]
    defs = source.selected(source.source_file(C + "cleavage_features"), "_four _write", TORCH)
    require(defs.count(b"tl.bfloat16") == 4, "different feature rounding operator")
    files[C + "geometry_features.py"] = defs.replace(b"tl.bfloat16", b"tl.float32")
    body = replace_once(
        body,
        b"import cleavage_features, trajectory_site",
        b"import geometry_features as cleavage_features, trajectory_site",
    )
    require(body.count(b"dtype=torch.bfloat16") == 2, "different trajectory output shape")
    body = body.replace(b"dtype=torch.bfloat16", b"dtype=torch.float32")
    files[name] = replace_once(
        body,
        b"Graph(chemistry, incoming, features, error != 0)",
        b"Graph(chemistry.bfloat16(), incoming, features.bfloat16(), error != 0)",
    )
    name = C + "trajectory_site.py"
    body = replace_once(files[name], b"h = x.contiguous()", b"h = x.float().contiguous()")
    files[name] = replace_once(body, b"    return out\n", b"    return out.to(x.dtype)\n")
    name = C + "path_kernels.py"
    needle = b"        x.is_cuda\n"
    files[name] = replace_once(
        files[name],
        needle,
        needle + b"        and x.dtype != torch.bfloat16\n",
    )


def code():
    manifest = json.loads(verified(BASE / "manifest.json", MANIFEST))
    with ZipFile(io.BytesIO(verified(BASE / "serve.zip", manifest["pins"]["source"]))) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    for name in MODULES:
        files[name + ".py"] = source.source_file(name).read_bytes()
    for name, (defs, header) in SLICES.items():
        files[name + ".py"] = source.selected(source.source_file(name), defs, header)
    files[D + "observed_geometry_paths.py"] = native(files[D + "observed_two_portable.py"])
    precision(files)
    for name, src in files.items():
        compile(src, name, "exec")
    return files


def publish():
    files = code()
    with ZipFile(ARCHIVE, "x") as out:
        for key, value in sorted(files.items()):
            out.writestr(ZipInfo(key), value, compress_type=ZIP_DEFLATED)
    print(digest(ARCHIVE), ARCHIVE.stat().st_size, len(files))


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(usage.process(), scope.report())
