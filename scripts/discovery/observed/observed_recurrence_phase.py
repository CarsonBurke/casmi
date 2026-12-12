"""Split the centered location score before any raw outcomes are attached."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from casmi import usage
from scripts.discovery import observed_product_event as issue
from scripts.discovery import recurrence_batch_segments as segments
from scripts.discovery import recurrence_routes_release as routes
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ARMS = ("common_penalty", "location")
PARENTS = ("conditional", "plus", "minus", "erased")
PAIRS = tuple(p for arm in ARMS for p in ((arm, "erased"), ("conditional", arm)))


def split(values, scans, opportunities, measured):
    """The three window gains average to a nonpositive Jensen term."""
    aligned, plus, minus, erased = (values[k] for k in PARENTS)
    require(
        aligned.ndim == 2
        and all(x.shape == aligned.shape and x.dtype == np.float32 for x in (plus, minus, erased, aligned))
        and scans.shape == opportunities.shape == measured.shape == aligned.shape[:1]
        and np.all((measured >= 0) & (opportunities >= measured))
        and np.all((opportunities == 0) | (scans >= 2)),
        "different raw window coordinates",
    )
    empty = opportunities == 0
    require(
        all(
            np.array_equal(x[empty].view(np.uint32), erased[empty].view(np.uint32))
            for x in (aligned, plus, minus)
        ),
        "altered unsupported row",
    )
    score = np.stack((aligned, plus, minus)).astype(np.float64)
    effects = score - erased
    common = effects.mean(0)
    location = effects[0] - common
    scale = np.maximum(1, np.maximum(opportunities, np.max(np.abs(score), axis=(0, 2))))
    scale = np.maximum(np.abs(erased).max(1), scale)
    limit = 16 * np.finfo(np.float32).eps * scale[:, None]
    bound = math.log(3) * measured / np.sqrt(scans.clip(min=1))
    excess = effects[0] - bound[:, None]
    require(np.all(common <= limit) and np.all(excess <= limit), "invalid three-window evidence")
    decisions = dict(common_penalty=erased + common, location=erased + location)
    return decisions, dict(
        empty=int(empty.sum()),
        changed=int((np.ptp(effects, axis=0) > 0).sum()),
        common_min=float(common.min()),
        common_max=float(common.max()),
        positive_common=int((common > 0).sum()),
        excess_max=float(excess.max()),
        max_tolerance=float(limit.max()),
        sha256={k: data.sha(v) for k, v in decisions.items()},
    )


def projection(role, report):
    require(role in issue.event.ROLES, "unavailable recurrence support")
    meta, fields = routes.columns(role, segments.PINS[role])
    origin = meta["origin"]
    require(
        origin["physical"] == report["owners"]
        and origin["groups"] == report["axes"]["groups"]
        and origin["menu"] == issue.event.products.PRODUCTS
        and origin["paths"] == issue.observed_two_channel_release.PIN,
        "raw opportunities use a different population",
    )
    arrays = {c.path.name: c.read()[0] for c in fields if c.path.name in ("axis", "support", "scans")}
    return arrays["axis"], arrays["support"], np.diff(arrays["scans"])


def exposure(axis, support, scans):
    """Count any displacement to ensure a phase-invariant density measure."""
    require(
        len(axis) == len(scans) + 1
        and axis[0] == 0
        and support.shape == (axis[-1], 3)
        and (np.diff(axis) >= 0).all()
        and np.all(support >= 0),
        "invalid opportunity coordinates",
    )

    def count(mask):
        return np.diff(np.r_[0, np.cumsum(mask)][axis])

    n = count(support.any(1))
    direct = count(support[:, 0] > 0)
    require(np.all((scans > 1) | (n == 0)), "single scan has recurrent support")
    cells = {
        "no_recurrence": n == 0,
        "sparse": (n >= 1) & (n < 10),
        "medium": (n >= 10) & (n < 100),
        "dense": n >= 100,
        "shifted_only": (direct == 0) & (n > 0),
    }
    return cells, n, direct


def calculate(run, fit, pin, effects, doc):
    require(set(PARENTS) <= set(run.ARMS) and not set(ARMS).intersection(run.ARMS), "wrong phase trial")
    binding = dict(
        schema="observed.recurrence.phase.v1",
        trial=run.name,
        inputs=pin,
        fit=fit,
        code=data.digest(__file__),
        source=data.digest(issue.__file__),
        support={r: segments.PINS[r] for r in issue.event.ROLES},
        pairs=list(map(list, PAIRS)),
        allow_promotion=False,
    )
    out, checks = {}, {}
    for role in issue.event.ROLES:
        axis, support, scans = projection(role, doc["reports"][role])
        cells, n, measured = exposure(axis, support, scans)
        values = dict(zip(run.ARMS, effects[role]["products"], strict=True))
        decisions, checks[role] = split(values, scans, n, measured)
        out[role] = decisions, scans, cells, n, measured
    return out, dict(binding=binding, checks=checks)


def verify(run, fit, pin, effects, doc, seal):
    payload = issue.checked(run.root / "components.json", seal)
    out, certificate = calculate(run, fit, pin, effects, doc)
    require(json.loads(payload)["certificate"] == certificate, "changed phase decisions")
    return out


def publish(run, fit, pin):
    with usage.Scope() as scope:
        _, proof = calculate(run, fit, pin, *issue.load(run, fit, pin))
    result = dict(certificate=proof, usage=usage.process(), scope=scope.report())
    receipt = run.root / "components.json"
    with receipt.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(data.digest(receipt), result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module")
    parser.add_argument("fit")
    parser.add_argument("pin")
    args = parser.parse_args()
    publish(issue.trial(args.module), args.fit, args.pin)
