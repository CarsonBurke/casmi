"""Pool fixed isomer evidence while conserving the incumbent formula probabilities."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from casmi.v34.receipt import FORWARD, PACKAGE, authenticated
from scripts.v34 import slate_inputs, slate_prior

ROOT = slate_inputs.ROOT
SCHEMA = "casmi.v34.slate-scores.v1"
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
MODEL = "0f796d600748992ae7da0bcb582f2b93f623cb30d84fa8c6cc9745b9890a1dbc"
PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"


class Partition:
    """Supported slots grouped inside one owner. Missing offers keep their positions in the judge."""

    def __init__(self, valid, *fields):
        self.valid = valid
        # Sort only the grouping keys. Log masses must accumulate in input order.
        keys = [field[valid] for field in fields]
        order = np.lexsort(keys[::-1])
        starts = np.ones(len(order), dtype=bool)
        starts[1:] = False
        for key in keys:
            sorted_key = key[order]
            starts[1:] |= sorted_key[1:] != sorted_key[:-1]
        self.group = np.empty_like(order)
        self.group[order] = np.cumsum(starts) - 1
        self.counts = np.diff(np.r_[np.flatnonzero(starts), len(order)])
        self.singleton = self.counts[self.group] == 1

    def log_mass(self, values):
        result = np.full(len(self.counts), -np.inf)
        np.logaddexp.at(result, self.group, values[self.valid])
        return result

    def allocator(self, base):
        """Restore the same base mass for every ranker sharing this partition."""
        mass = self.log_mass(base)
        slot_mass = mass[self.group]
        original = base[self.valid]

        def allocate(rank):
            relative = rank[self.valid] - self.log_mass(rank)[self.group]
            values = np.where(self.singleton, original, relative + slot_mass)
            require(np.isfinite(values).all(), "nonfinite logits")
            out = np.full(base.shape, np.nan)
            out[self.valid] = values
            np.testing.assert_allclose(mass, self.log_mass(out), atol=2e-12, rtol=1e-14)
            return out

        return allocate

    def allocate(self, base, rank):
        return self.allocator(base)(rank)


def combine(prior, physical, valid):
    """No fitted strength, eligibility filters, truth or owner-specific thresholds."""
    require(valid.dtype == np.bool_ and valid.ndim == 1, "invalid coverage")
    require(prior["generated"].dtype == np.bool_, "invalid candidate origin")
    for field in ("owner", "formula_id", "generated", "direct", "direct_clear", "direct_library"):
        a = prior[field]
        require(a.shape == valid.shape and np.isfinite(a).all(), f"invalid prior {field}")
    for name in ("conditional", "shared", "raw"):
        a = physical[name]
        require(
            a.shape == valid.shape
            and a.dtype == np.float64
            and np.isfinite(a[valid]).all()
            and np.isnan(a[~valid]).all(),
            f"wrong physical coverage {name}",
        )
    fields = (prior["owner"], prior["formula_id"])
    formula = Partition(valid, *fields)
    origin = Partition(valid, *fields, prior["generated"])
    d, p = prior["direct"], physical["conditional"]
    allocate = formula.allocator(d)
    independent = d + p
    pool = independent * 0.5
    cleared, library = prior["direct_clear"], prior["direct_library"]
    return {
        "pool": allocate(pool),
        "conditional_only": allocate(p),
        "residual": allocate(d + (p - physical["shared"])),
        "by_origin": origin.allocate(d, pool),
        "independent": allocate(independent),
        "clear_pool": formula.allocate(cleared, (cleared + p) * 0.5),
        "library_pool": formula.allocate(library, (library + p) * 0.5),
        "direct_clear": np.where(valid, cleared, np.nan),
        "direct_library": np.where(valid, library, np.nan),
    }


def inputs(model_path, model_sha):
    """Read a narrow, authenticated subset of the projection, without any judge data."""
    projection = json.loads(authenticated(ROOT / "receipt.json", PROJECTION))
    prior_meta, prior = slate_prior.load_with_receipt(PRIOR)
    model = json.loads(authenticated(model_path / "receipt.json", model_sha))
    require(
        model["schema"] == SCHEMA
        and model["direction"] == "higher"
        and model["projection"] == prior_meta["projection"] == PROJECTION
        and model["slots"] == prior_meta["slots"] == projection["slots"]
        and model["forward"] == FORWARD
        and model["calibration"] == PACKAGE
        and model["allow_promotion"] is projection["allow_promotion"] is False,
        "incompatible producers",
    )

    def axis(name):
        path = slate_inputs.checked(ROOT / name, projection["files"][name])
        return np.load(path, mmap_mode="r", allow_pickle=False)

    for key in ("start", "owner", "formula_id", "generated"):
        require(np.array_equal(prior[key], axis(key + ".npy")), f"slot mismatch {key}")
    valid = np.diff(axis("slot_off.npy")) > 0
    with np.load(
        io.BytesIO(authenticated(model_path / "scores.npz", model["predictions"])), allow_pickle=False
    ) as z:
        require(z.files == model["arms"] == ["raw", "conditional", "shared"], "changed model arms")
        return prior, dict(z), valid, model["slots"]


def issue(model_path=ROOT / "model", model_sha=MODEL, output=ROOT / "combined"):
    if output.exists():
        raise FileExistsError(output)
    with Scope() as scope, TemporaryDirectory(dir=output.parent) as tmp:
        prior, physical, valid, slots = inputs(model_path, model_sha)
        scores = combine(prior, physical, valid)
        stage = Path(tmp) / "publish"
        stage.mkdir()
        np.savez(stage / "scores.npz", **scores)
        meta = dict(
            schema=SCHEMA,
            projection=PROJECTION,
            slots=slots,
            model=model_sha,
            prior=PRIOR,
            arms=list(scores),
            direction="higher",
            allow_promotion=False,
            code=slate_inputs.sha(Path(__file__)),
            predictions=slate_inputs.sha(stage / "scores.npz"),
            supported=int(valid.sum()),
            usage=process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        os.rename(stage, output)
    print(slate_inputs.sha(output / "receipt.json"), meta)


if __name__ == "__main__":
    issue()
