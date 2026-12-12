"""Materialize a self-contained offline competition input as reflinks and a code closure."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from casmi import disk, usage
from scripts.discovery import observed_bank, observed_bank_release
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_bundle_build import ROOT, digest

MODEL = Path("data/tmp/discovery_observed_issue_20261212/runtime")
RUNTIME = "707069e5593825b7618e3a3edefa68f0444c9449b9a46f2285d538567a0fd267"
IDENTITY = "38fb15b8ba6c68c9c40d0369623042b3dd142ab5b80eb474d568fda3b90f8591"
TRANSFER = "68664e894da21229aa3a7d6ced33d394cc4d43e75e16f49399e398b914cce123"
MEMORY = Path("data/tmp/discovery_transfer_residual_20261212/fit")
GRAPH = Path("data/tmp/discovery_observed_sites_20261212/graph")
ISO = Path("data/e2s/isomers")
ADDUCTS = Path("data/corpus/spectra_store/adducts.txt")
WHEELS = Path("data/kaggle/assets/wheels")
WHEELS_313 = Path("data/tmp/kaggle_cp313_wheels_20261208")
DISCOVERY = "scripts/discovery/"
MODULES = [
    "casmi/cache",
    "casmi/chem",
    "casmi/physics/precursor_iso_ppm",
    *(
        "casmi/inverse/" + n
        for n in ("observed_search", "conditional_residual", "residual_kernel", "relational", "rel_pool")
    ),
    *(
        DISCOVERY + n
        for n in (
            "observed_bank",
            "observed_bank_io",
            "observed_bank_codec",
            "observed_bundle",
            "observed_bundle_runtime",
            "observed_sites",
            "observed_transfer",
            "refit_spectra_features",
            "rel_sites",
        )
    ),
]
# Source definitions, copied literally. Omit offline score tapes, label helpers and training imports.
SLICES = {
    "casmi/compile_cache": ("grant", "import os, contextlib"),
    "casmi/spectra": (
        "MAX_CE_VALUES AdductVocab",
        "from casmi.chem import parse_adduct, adduct_carrier, formula_mass",
    ),
    "casmi/v33/live_writer": (
        "_RAW _OPTIONAL _require _groups",
        "from itertools import groupby\nfrom casmi.spectra import MAX_CE_VALUES, AdductVocab",
    ),
    "panel_spectra": ("ADDUCTS_SHA CORPUS _digest TrainingBatch", ""),
    "refit_model_data": ("sha digest require", ""),
    "refit_spectra": ("_require _validate_csr WIDTH MAX_TOKENS", ""),
    "rel_ions_encode": (
        "PEAKS FIELDS FEATURES Ions _select",
        "from heapq import heappush, heapreplace\nfrom numba import njit",
    ),
    "inverse_live": (
        "acquisitions adducts observations",
        """from casmi.spectra import AdductVocab
from casmi.v33.live_writer import MAX_CE_VALUES, _groups
from scripts.discovery import panel_spectra, refit_spectra, refit_spectra_features
from scripts.discovery import refit_model_data as model_data
from scripts.discovery.refit_model_data import require""",
    ),
    "observed_search": (
        "CATALOGUE PINS catalogue arrays_as_ions Projection read project from_parquet",
        """import polars as pl
from casmi.v33 import live_writer
from casmi.inverse import observed_search as search
from scripts.discovery import inverse_live, panel_spectra, refit_spectra_features, rel_ions_encode
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require""",
    ),
    "transfer_prior_lookup": (
        "decode SCALE COUNTS MEMBERS NAMES",
        "from scripts.discovery.refit_model_data import require",
    ),
}
COMMON = """from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, fields, replace
from pathlib import Path
import numpy as np
"""


def source_file(name):
    return Path("src" if name.startswith("casmi/") else ".") / (name + ".py")


def selected(path, names, imports):
    """Take named definitions together with their decorators. Missing or renamed symbols fail the build."""
    raw = path.read_text()
    lines = raw.splitlines(keepends=True)
    missing = set(names.split())
    sections = [COMMON, imports]
    for node in ast.parse(raw).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in missing:
            missing.remove(name)
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", ())])
            sections.append("".join(lines[start - 1 : node.end_lineno]))
    require(not missing, f"{path}: missing {sorted(missing)}")
    return "\n".join(sections).encode()


def sources():
    modules = {n + ".py": source_file(n).read_bytes() for n in MODULES}
    for key, (names, imports) in SLICES.items():
        n = key if "/" in key else DISCOVERY + key
        modules[n + ".py"] = selected(source_file(n), names, imports)
    runtime = json.loads(verified(MODEL / "receipt.json", RUNTIME))
    modules[DISCOVERY + "runtime.py"] = verified(MODEL / "runtime.py", runtime["runtime"])
    for path in list(modules):
        for parent in Path(path).parents:
            if parent != Path("."):
                modules.setdefault(str(parent / "__init__.py"), b"")
    return modules


def code(path):
    with ZipFile(path, "x") as out:
        for name, raw in sorted(sources().items()):
            compile(raw, name, "exec")
            out.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    return digest(path)


def install(stage, graph):
    """Never copy the physical data or mix in training-time metadata."""
    runtime = json.loads(verified(MODEL / "receipt.json", RUNTIME))
    memory = json.loads(verified(MEMORY / "fit.json", TRANSFER))
    require(memory["allow_promotion"] is False, "changed training contract")
    pins = dict(
        identity=IDENTITY,
        presence=observed_bank_release.SHA,
        structure=runtime["weights"],
        transfer=memory["weights"],
    )
    for original, name in (
        (ROOT / "identity", "identity"),
        (observed_bank.ROOT, "presence"),
        (ADDUCTS, "adducts.txt"),
        (MODEL / "structure.pt", "structure.pt"),
        (MEMORY / "weights.pt", "transfer.pt"),
        *((ISO / f"group_{k}.npy", f"group_{k}.npy") for k in ("mass", "formula", "off", "rep")),
    ):
        disk.clone(original, stage / name, keep_times=True)
    observed_bank.index(stage / "presence", pins["presence"])
    verified(stage / "identity" / "identity.json", IDENTITY)
    for key in ("structure", "transfer"):
        require(digest(stage / (key + ".pt")) == pins[key], "changed weights")
    if graph:
        pins["graph"] = graph
        disk.clone(GRAPH, stage / "graph", keep_times=True)
        verified(stage / "graph" / "identity.json", graph)
    wheels = stage / "wheels"
    wheels.mkdir()
    for src, pattern in (
        (WHEELS, "rdkit-*cp312*.whl"),
        (WHEELS_313, "rdkit-*cp313*.whl"),
        (WHEELS, "polars-*.whl"),
        (WHEELS, "polars_runtime_32-*.whl"),
    ):
        (item,) = src.glob(pattern)
        disk.clone(item, wheels / item.name, keep_times=True)
    pins["wheels"] = {p.name: digest(p) for p in sorted(wheels.iterdir())}
    pins["source"] = code(stage / "serve.zip")
    (stage / "run.py").write_bytes(Path(__file__).with_name("observed_bundle_launch.py").read_bytes())
    pins["launcher"] = digest(stage / "run.py")
    return pins


def stage(destination, graph):
    out = ROOT / destination
    require(not out.exists() and not out.is_symlink(), "already staged")
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp) / "stage"
        path.mkdir()
        pins = install(path, graph)
        require(not any(p.is_symlink() for p in path.rglob("*")), "nonportable link")
        sizes = {str(p.relative_to(path)): p.stat().st_size for p in sorted(path.rglob("*")) if p.is_file()}
        manifest = dict(schema="casmi.discovery.bundle.v1", pins=pins, sizes=sizes)
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print("manifest", digest(path / "manifest.json"), sum(sizes.values()), pins, flush=True)
        path.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--graph")
    args = p.parse_args()
    with usage.Scope() as scope:
        stage("bundle" if args.graph else "source-check", args.graph)
    print(usage.process(), scope.report())
