"""Issue only frozen catalogue energies on all retained search and writer slots."""

import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    common_e,
    continuous_spectra_issue,
    inverse_live,
    inverse_live_inputs,
    panel_nested,
    refit_model,
    refit_spectra_features,
    round_grade_issue,
    round_models,
)
from scripts.discovery.inverse_live_inputs import ROOT
from scripts.discovery.refit_model_data import require

FEATURES = "07755f8401708086851a9a0408595a10578270c4ae2d75b7dfa4423cedfaa86e"
FIT = "f2e57ab3a99f574c999d040202f4f24ec4ec59856cbc379d9ad6662c152a9109"
CONTROL = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"


def load():
    source = ROOT / "features.json"
    require(common_e.sha(source) == FEATURES, "different physical inputs")
    doc = json.loads(source.read_bytes())
    packed = ROOT / "features.npz"
    require(
        doc["slots"] == common_e.SLOTS
        and doc["allow_promotion"] is False
        and doc["issuer"] == common_e.sha(inverse_live_inputs.__file__)
        and doc["code"]
        == {
            m.__name__: common_e.sha(m.__file__)
            for m in (inverse_live, refit_spectra_features, continuous_spectra_issue)
        }
        and doc["sha256"] == common_e.sha(packed),
        "different feature code or slots",
    )
    with np.load(packed, allow_pickle=False) as archive:
        data = dict(archive)
    projections = {}
    for kind in ("pooled", "smooth"):
        p = inverse_live.Projection(
            *(data[f"{kind}_{s}"] for s in ("indptr", "indices", "values")),
            data["bits"],
            data["drawing"],
            data["owner"],
        )
        p.validate()
        require((len(p.owners), len(p.owner), len(p.bits)) == (845, common_e.N, 34387), "different slates")
        projections[kind] = p
    return projections


def main():
    target = ROOT / "scores.npz"
    require(
        not target.exists() and round_grade_issue.CONTROL == CONTROL,
        "existing predictions or changed reference",
    )
    with usage.Scope() as scope:
        t = perf_counter()
        refit_model.configure()
        features = load()
        models = round_grade_issue.load(panel_nested.Plan(), FIT)
        require(tuple(models) == round_grade_issue.arms(), "incomplete model roster")
        print("Authenticated", perf_counter() - t, tuple(models), flush=True)
        elapsed = {}
        scores = {}
        for name, model in models.items():
            start = perf_counter()
            source = "smooth" if name in round_models.SMOOTH else "pooled"
            scores[name] = inverse_live.score(model, features[source])
            elapsed[name] = perf_counter() - start
        with target.open("xb") as f:
            np.savez(f, **scores)
    doc = dict(
        features=FEATURES,
        slots=common_e.SLOTS,
        fit=FIT,
        control=CONTROL,
        issuer=common_e.sha(__file__),
        loader=common_e.sha(round_grade_issue.__file__),
        seconds=elapsed,
        wall=perf_counter() - t,
        allow_promotion=False,
        sha256=common_e.sha(target),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        process=usage.process(),
        scope=scope.report(),
    )
    with (ROOT / "scores.json").open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(common_e.sha(ROOT / "scores.json"), doc)


if __name__ == "__main__":
    main()
