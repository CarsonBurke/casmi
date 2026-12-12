"""Register FIT-derived conditional scales on fixed, previously exposed balanced offers."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from scripts.discovery import prospective_calibrated_issue as calibration
from scripts.discovery import prospective_regate_issue as issue
from scripts.discovery.prospective_frame import require, sha

FIT = "122c1103b7faf88f675b949013fbcefefa903a0429886a65d432aaf7cb551c74"
VERIFY = "c1c65fad5d5cdb0d28d5a36a935d9ce21c671b01000fbf22b489e1f6b1c0c761"
BASE = "8378c12466740a5e84a10d6f59429505fd57aaeadff28d5ab259a62efae9ee1f"
OFFSETS = ("D", "none")
FILE = issue.ROOT / "transfer_issue.json"


def contract():
    fit = calibration.read(calibration.ROOT / "calibration.json", FIT)
    verify = calibration.read(calibration.ROOT / "verification.json", VERIFY)
    original = calibration.read(issue.ROOT / "issue.json", BASE)
    require(
        fit["binding"] == calibration.binding()
        and verify["calibration"] == FIT
        and verify["fit_only"]
        and not verify["allow_evaluation"]
        and original["binding"] == issue.binding(),
        "changed calibration or base",
    )
    settings = {
        reader + "." + arm: fit["models"][reader][arm]["settings"]
        for reader in calibration.physical.ARMS
        for arm in calibration.MODELS
    }
    return dict(
        script=sha(__file__),
        prices=issue.PORTABLE,
        models=settings,
        calibration=FIT,
        verified=VERIFY,
        base=BASE,
        offsets=list(OFFSETS),
        **issue.BOUNDS,
    )


def matrices(arrays, role, cfg):
    anchor = calibration.read(issue.ROOT / "issue.json", BASE)["reports"][role]
    for offset in OFFSETS:
        m, base, signal = issue.components(arrays, role, "balanced", "like", offset)
        for name, settings in (("unchanged", "unchanged"), ("half", "half"), *cfg["models"].items()):
            z = issue.portable.price(m.groups, m.native, base, signal, settings)
            if name in ("unchanged", "half"):
                require(
                    anchor[f"balanced.like.{offset}.{name}"]
                    == dict(prices=issue.reader.sha(z), slots=issue.support(m)),
                    "original calibrated comparator changed",
                )
            require(z.dtype == np.float64 and np.isfinite(z).all(), "invalid conditional price")
            yield offset + "." + name, m, z


def describe(arrays, role, cfg):
    out = {
        name: dict(scores=issue.reader.sha(z), slots=issue.support(m))
        for name, m, z in matrices(arrays, role, cfg)
    }
    require(len(out) == 12, "missing control")
    return out


def prepare():
    cfg = contract()
    arrays = issue.inputs()
    return dict(binding=cfg, roles={role: describe(arrays, role, cfg) for role in issue.ROLES})


if __name__ == "__main__":
    require(not FILE.exists(), "existing price record")
    with usage.Scope() as scope:
        out = prepare()
    out.update(scope=scope.report(), process=usage.process())
    with FILE.open("x") as f:
        json.dump(out, f, allow_nan=False, indent=2)
    print(sha(FILE), out["process"])
