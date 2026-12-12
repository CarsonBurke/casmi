"""Authenticate the frozen transfer state and project conditional evidence once per owner."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_early as early
from scripts.discovery import (
    observed_issue_release,
    observed_search,
    refit_model,
    transfer_fit,
    transfer_prior,
)
from scripts.discovery import observed_transfer_issue as prior
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_early_20261212")
TAPE = "834d4d63f0b76ab0f2da8f3ef2705b71235da2032e0a43c87a45de34962f8891"


def proof():
    return dict(
        fit=prior.FIT,
        late=TAPE,
        late_binding=prior.binding(),
        sources={role: v[0] for role, v in observed_issue_release.PINS.items()},
        producer=data.digest(__file__),
        folding=data.digest(early.__file__),
        search=data.digest(observed_search.__file__),
        allow_promotion=False,
    )


def load_weights():
    path = transfer_fit.ROOT / "fit" / "fit.json"
    require(data.digest(path) == prior.FIT, "changed conditional coefficients")
    report = json.loads(path.read_bytes())["reports"]["joint"]
    require(
        report["columns"] == early.model.feature_names("joint", transfer_prior.NAMES),
        "different coefficient layout",
    )
    return np.asarray(report["coefficients"], np.float32)


def load(role, pin, ids):
    path = ROOT / "tables"
    require(path.resolve() == Path.cwd() / path and not path.is_symlink(), "unexpected basis path")
    blob = path / "receipt.json"
    require(data.digest(blob) == pin, "changed projected basis")
    doc = json.loads(blob.read_bytes())
    require(doc["proof"] == proof(), "changed projection configuration")
    desc = doc["reports"][role]
    table = path / f"{role}.npy"
    require(
        desc["owners"] == data.sha(ids) and data.digest(table) == desc["weights"] and not table.is_symlink(),
        "wrong projection owner or bytes",
    )
    values = np.load(table, allow_pickle=False, mmap_mode="r")
    require(
        values.shape == (len(ids), early.VOCAB) and values.dtype == np.float32 and not values[:, 0].any(),
        "wrong basis dimensions",
    )
    return values


def publish(scope):
    root = ROOT / "tables"
    require(not root.exists() and not root.is_symlink(), "existing basis")
    ROOT.mkdir(exist_ok=True, parents=True)
    policy = proof()
    refit_model.configure()
    models = transfer_fit.load(prior.FIT)
    require(np.array_equal(models[2]["joint"]["coeff"].cpu().numpy(), load_weights()), "coefficient mismatch")
    reports = {}
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp) / "tables"
        stage.mkdir()
        for role, pin in policy["sources"].items():
            source = observed_search.load(role, pin)
            start = perf_counter()
            table = early.scalar_table(models, source.ions.values)
            elapsed = perf_counter() - start
            require(np.isfinite(table).all() and not table[:, 0].any(), "nonfinite code response")
            path = stage / f"{role}.npy"
            np.save(path, table, allow_pickle=False)
            reports[role] = dict(
                owners=data.sha(source.ids),
                ions=data.sha(source.ions.values),
                weights=data.digest(path),
                shape=list(table.shape),
                elapsed=elapsed,
                bytes=path.stat().st_size,
            )
            print(role, reports[role], flush=True)
        require(policy == proof(), "changed projection")
        doc = dict(
            proof=policy,
            reports=reports,
            usage=usage.process(),
            scope=scope.report(),
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(root)
    print("basis", data.digest(root / "receipt.json"), doc["usage"], doc["scope"], doc["reserved_gib"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
