"""Build a standalone offline NumPy/Numba/Polars runtime by exact source slicing."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import disk, usage
from scripts.discovery import observed_bundle_stage as exporter
from scripts.discovery import reference_portable_calibrate as calibration
from scripts.discovery.refit_model_data import digest, require

CALIBRATION = "134f17c9a0f78621f4bf8b8c17ca1e03abbcb55b90476c50b9cb5dfe1077e3e3"
ROOT = calibration.stage.mask.ROOT / "portable"
NUMBA = "from numba import njit, prange"
CHECK = "from ._check import require"
SLICES = {
    "_check": ("scripts/discovery/refit_model_data", "require", ""),
    "_corpus": ("casmi/data/corpus", "_clean_peaks clean_peaks MAX_PEAKS ABOVE_PRECURSOR", NUMBA),
    "_spectral": ("casmi/spectral", "_entropy _centroid _weighted", NUMBA),
    "_mirrors": ("casmi/data/mirrors", "TOL ICOS PROCESSED_MIN_PEAKS PREC subset_copy", NUMBA),
    "_copy": (
        "casmi/isoformer/library_copy",
        "SUBSET_PREC_TOL _equal_peaks",
        NUMBA + "\nfrom ._mirrors import TOL, ICOS",
    ),
    "_ref": (
        "casmi/retrieval/reflib_v2",
        "MIRROR_SIM FRAG_MARGIN TOL_DA TOL_PPM _prep _match",
        NUMBA + "\nfrom ._spectral import _centroid, _weighted",
    ),
    "_exact": (
        "casmi/inverse/analog_memory_exact",
        "_prepare prepare",
        NUMBA + "\nfrom . import _ref as reference",
    ),
    "_match": (
        "scripts/discovery/raw_references_match",
        "modes windows processed _possible _mirror _pairs _prepare",
        NUMBA
        + "\n"
        + CHECK
        + """
from types import SimpleNamespace
from . import _ref as ref, _exact as exact
from ._copy import _equal_peaks, SUBSET_PREC_TOL
from ._mirrors import subset_copy, PREC, PROCESSED_MIN_PEAKS
""",
    ),
    "_law": ("scripts/discovery/reference_odds", "encode access logit", CHECK),
    "_runtime": (
        "scripts/discovery/reference_portable_runtime",
        "FORMAT TILE require digest load_index observations contacts packed nominations boundaries "
        "evaluate measure address scores increment conditional_tail constrained",
        NUMBA
        + """
import io
import polars as pl
from types import SimpleNamespace
from . import _match as match, _law as model, _corpus as corpus
""",
    ),
    "__init__": (
        "scripts/discovery/reference_portable_api",
        "load inspect attach build apply",
        "from types import SimpleNamespace\nfrom . import _runtime as runtime",
    ),
}


def modules():
    out = {}
    for name, (path, definitions, imports) in SLICES.items():
        filename = f"{name}.py"
        code = exporter.selected(exporter.source_file(path), definitions, imports)
        compile(code, filename, "exec")
        require(
            b"from scripts" not in code and b"from casmi" not in code and b"data/tmp" not in code,
            "offline dependency",
        )
        out[filename] = code
    return out


def publish():
    require(not ROOT.exists(), "portable package exists")
    data = calibration.stage.ROOT
    require(digest(data / "manifest.json") == calibration.INDEX, "changed public index")
    index = json.loads((data / "manifest.json").read_text())
    require(index["proof"] == calibration.stage.binding(), "changed stage")
    law = calibration.ROOT
    require(digest(law / "receipt.json") == CALIBRATION, "changed access calibration")
    proof = json.loads((law / "receipt.json").read_text())
    require(proof["binding"] == calibration.binding(), "changed runtime")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        source = stage / "measured"
        source.mkdir()
        code = {}
        for name, body in modules().items():
            path = source / name
            path.write_bytes(body)
            code[name] = digest(path)
        public = stage / "index"
        public.mkdir()
        for filename, meta in index["files"].items():
            disk.clone(data / filename, public / filename, keep_times=True)
            require(digest(public / filename) == meta["sha256"], "changed measurement content")
        # The custody paths and all training and diagnostic IDs stay off-package.
        export = dict(
            schema=index["schema"],
            files=index["files"],
            measurements={k: index["measurements"][k] for k in ("scans", "keys", "sources", "n_peaks")},
        )
        (public / "manifest.json").write_text(json.dumps(export, indent=2, sort_keys=True))
        disk.clone(law / "law.npz", stage / "law.npz", keep_times=True)
        require(digest(stage / "law.npz") == proof["sha256"], "changed calibration data")
        manifest = dict(
            schema="measured.public.1",
            module=code,
            law=proof["sha256"],
            index=digest(public / "manifest.json"),
        )
        (stage / "reference.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        stage.rename(ROOT)
    print(
        "package",
        digest(ROOT / "reference.json"),
        sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()),
        usage.process(),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(scope.report())
