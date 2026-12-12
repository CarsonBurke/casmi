"""Self-contained local package and provider with strict source and weight pins."""

import os

from casmi import usage
from scripts.discovery import v13_portable_geometry as geometry
from scripts.discovery import v13_portable_ion_stage as stage
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = stage.ROOT
MODEL = "0a50731705d09fbd432946ac7b5d06501d9fedaf910e5afd876dff14ce77acef"


def build(name, scope):
    spec = read_receipt(ROOT / "model.json", MODEL)
    require(digest(ROOT / "triad.pt") == spec["weights"]["sha256"], "wrong weights")
    base = ROOT / name
    sources = stage.modules()
    extra = geometry.modules()
    require(not sources.keys() & extra.keys(), "module collision")
    files = stage.stage(base / "ion", sources | extra)
    os.link(ROOT / "triad.pt", base / "triad.pt")
    stage.archive.publish(
        base / "release.json",
        scope,
        code=digest(__file__),
        stager=digest(stage.__file__),
        geometry=digest(geometry.__file__),
        files=files,
        weights=spec["weights"],
        model=MODEL,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    import sys

    with usage.Scope() as scope:
        build(sys.argv[1], scope)
