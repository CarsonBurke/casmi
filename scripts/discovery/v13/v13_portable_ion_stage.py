"""Build inference-only Triad sources from signed weights and code, without touching producers."""

import ast
import hashlib
import inspect
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_v13_portable_ion_20261212")
TRIAD = ROOT.parent / "discovery_atom_triad_20261212"
WEAK = ROOT.parent / "discovery_atom_weak_20261212"
WEAK_PIN = "cf3d954bf6c70e0b2edb98868b8754ae11ac655dd591d5c9fd09fb93e6692a0e"
FIT = "c4609626793ae9c0aa648d5350e2cf0b9e8c3d6a4fc5facb140e3b0b2edcc8f9"
MODEL = "5789478483937e61c0e6262a1fd0be7fede4aa6a56ab0606220426f27d693bdc"


def scans():
    from scripts.discovery import atom_measurement_store as store
    from scripts.discovery import inverse_live, observed_search, panel_spectra, refit_spectra_features

    writer = observed_search.live_writer
    vocab = inverse_live.adducts()
    charge = refit_spectra_features._adducts(vocab)[:, 0].astype(np.int32)
    source = inspect.getsource
    return "\n".join(
        [
            """from __future__ import annotations
from dataclasses import dataclass
from itertools import groupby
from types import SimpleNamespace
import numpy as np
import torch
from casmi.spectra import AdductVocab, MAX_CE_VALUES""",
            f"VOCAB = {vocab!r}",
            f"CHARGES = np.array({charge.tolist()!r}, dtype=np.int32)",
            f"_RAW = set({sorted(writer._RAW)!r})",
            f"_OPTIONAL = set({sorted(writer._OPTIONAL)!r})",
            f"TYPES = {store.TYPES!r}",
            source(require),
            source(writer._require),
            source(writer._groups),
            source(panel_spectra.TrainingBatch).split("    @property\n    def adducts")[0],
            "panel_spectra = SimpleNamespace(TrainingBatch=TrainingBatch)",
            source(inverse_live.acquisitions),
            source(store.Measurements),
        ]
    )


def modules():
    spec = read_receipt(WEAK / "issue.json", WEAK_PIN)["binding"]
    require(spec["fit"] == FIT, "wrong weak fit")
    pins = spec["spec"]["modules"] | spec["spec"]["base"]["base"]["code"]

    def checked(name):
        path = Path(name.replace(".", "/") + ".py")
        if name.startswith("casmi."):
            path = Path("src") / path
        require(digest(path) == pins[name], f"changed source {name}")
        return path.read_text()

    files = {
        "__init__.py": "",
        "scans.py": scans(),
        "runtime.py": Path(__file__).with_name("v13_portable_ion.py").read_text(),
    }
    for key in (
        "ion",
        "fields",
        "links",
        "assignment",
        "partition",
        "endpoint",
        "segment",
        "triad",
        "events",
        "quadrature",
    ):
        text = checked("casmi.inverse.atom_" + key)
        if key == "ion":
            text = text.split("def objectives(")[0]
            text = text.replace("atom_fields, atom_links, atom_reduce", "atom_fields, atom_links")
            text = text[: text.index("    def local(")] + "\n\n" + text[text.index("def fine(") :]
            start = text.index("        self.decode =")
            text = text[:start] + text[text.index('        self.register_buffer("background"', start) :]
        files[f"atom_{key}.py"] = text.replace("from casmi.inverse.", "from .").replace(
            "from casmi.inverse import", "from . import"
        )

    def section(module, *names):
        text = checked("scripts.discovery.atom_" + module)
        nodes = {n.name: n for n in ast.parse(text).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        return "\n\n".join(ast.get_source_segment(text, nodes[n]) for n in names)

    common = "import torch\nfrom torch import nn\n"
    endpoint = section("endpoint", "Spectrum", "Molecule", "Reader").split("    def scores(")[0]
    endpoint = (
        endpoint[: endpoint.index("        carrier =")]
        + '        self.register_buffer("carrier",torch.zeros(22))\n'
        + endpoint[endpoint.index("    @property\n    def background") :]
    )
    files["endpoint.py"] = (
        common
        + "from typing import NamedTuple\nfrom . import atom_endpoint as physics, atom_ion as base\n"
        + endpoint
    )
    files["prior.py"] = (
        common
        + "from . import endpoint as reader\n"
        + section("recurrence", "Update", "Reader").split("    def scores(")[0]
    )
    files["council.py"] = (
        common
        + "from . import prior\n"
        + section("council", "Competition", "Reader").split("    def scores(")[0]
    )
    files["contest.py"] = (
        common
        + "from . import council\n"
        + inspect.getsource(require)
        + section("contest", "add_prior", "Reader")
    )
    files["events.py"] = common + section("events", "features")
    files["segment.py"] = "from . import atom_segment as paired\n"
    files["triad.py"] = (
        common
        + "from . import atom_assignment, atom_partition, atom_events, atom_triad, contest, endpoint as reader, events, segment\n"
        + section("triad", "Reader")
    )
    return {name: body.encode() for name, body in files.items()}


def stage(dest, files):
    dest.mkdir(parents=True, exist_ok=False)
    for name, body in files.items():
        require(name.endswith(".py") and Path(name).name == name, "non-module source")
        compile(body, str(dest / name), "exec")
        (dest / name).write_bytes(body)
    return {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}


def pack():
    import torch

    fit = read_receipt(TRIAD / "fit.json", FIT)
    path = TRIAD / "model.pt"
    require(digest(path) == MODEL == fit["model"], "checkpoint")
    state = torch.load(path, weights_only=True, map_location="cpu")
    require(
        state.pop("core.decode.weight").shape == (49152, 192) and state["carrier"].shape == (22,),
        "training layout",
    )
    dest = ROOT / "triad.pt"
    with dest.open("xb") as stream:
        torch.save(state, stream)
    return dict(sha256=digest(dest), bytes=dest.stat().st_size)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        files = stage(ROOT / "ion", modules())
        weights = pack()
    archive.publish(
        ROOT / "model.json",
        scope,
        code=digest(__file__),
        files=files,
        weights=weights,
        allow_evaluation=False,
        allow_promotion=False,
    )
