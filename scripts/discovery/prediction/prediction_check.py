"""Score the two sets of six published forecasts against independent aggregate grades.

No per-query or training data are opened. The no-change forecast uses the
results available at prediction time, including the original support.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from statistics import fmean

from casmi import usage

BASE = "26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c"
TEST = "f5fac7d74c7af97d65100ec5e306edfad50f1833feab610f8df05a2b0355aaad"
CANONICAL = "ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a"
CANONICAL_GRADE = "65767b5454664d21f0e9242ee1b06a4b123c4ebec91d83ed0401db34f85cd739"
BASE_GRADE = "edd9c5683cae1cd5c57272232f2ca7f39c6dde5459cf59beca39b76b42b9156a"
TEST_GRADE = "b201660132b700f7d9237246b44d0b9c1f5b9e80460d5430530d06d90ec65d4f"


@dataclass(frozen=True)
class Forecast:
    name: str
    estimate: float
    threshold: float
    above: bool
    probability: float

    def evaluate(self, observed, unchanged):
        if (
            not all(isfinite(x) for x in (self.threshold, self.estimate, observed, unchanged))
            or not 0 <= self.probability <= 1
        ):
            raise ValueError("invalid forecast")
        hit = observed > self.threshold if self.above else observed < self.threshold
        return dict(
            **asdict(self),
            observed=observed,
            unchanged=unchanged,
            event=bool(hit),
            error=abs(observed - self.estimate),
            flat_error=abs(observed - unchanged),
            brier=(self.probability - float(hit)) ** 2,
        )


# Matches the pre-issue table in discovery_uniform.md, including rounded thresholds.
BETS = (
    Forecast("member_standalone", 0.420, 0.15, True, 0.75),
    Forecast("masked_standalone", 0.600, 0.698, False, 0.75),
    Forecast("masked_np_prior", 0.260, 0.50, False, 0.80),
    Forecast("held_combined", 0.784, 0.781177, True, 0.57),
    Forecast("held_masked", 0.622, 0.60521, True, 0.60),
    Forecast("matched_change", 0.017, 0.0, True, 0.75),
)


CANONICAL_BETS = (
    Forecast("member_standalone", 0.373, 0.25, True, 0.80),
    Forecast("masked_standalone", 0.533, 0.40, True, 0.80),
    Forecast("masked_np_prior", 0.302, 0.50, False, 0.75),
    Forecast("held_combined", 0.786, 0.781177, True, 0.62),
    Forecast("held_masked", 0.626, 0.60521, True, 0.65),
    Forecast("matched_change", 0.005, 0.0, True, 0.62),
)


def _report(study, sha, expected):
    p = Path(f"data/tmp/discovery_{study}_20261211/grade_{sha}.json")
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("unexpected grade digest")
    doc = json.loads(raw)
    if (
        doc["schema"] != f"casmi.discovery.{study}-grade.v1"
        or doc["allow_promotion"] is not False
        or doc["bindings"]["receipt"] != sha
    ):
        raise ValueError("different grade inputs")
    report = doc["reports"]["refit"]
    scores = report["paired"]["scores"]
    # The first judge recorded standalones only in the per-cell summaries.
    for label, methods in report["summary"].items():
        scores[label].update({k: v["rr"] for k, v in methods.items() if k.startswith("spelling/")})
    return scores


def points(table, *, uniform):
    prefix = "spelling/uniform/" if uniform else "spelling/"
    arm = "libraries/uniform/joint" if uniform else "libraries/native"
    return (
        table["v13_C1C2"][prefix + "native"],
        table["c3"][prefix + "native"],
        table["NP97"][prefix + "prior"],
        table["exact"][arm],
        table["c3"][arm],
        table["exact"][arm] - table["exact"]["libraries/original/joint"] if uniform else 0.0,
    )


def compare(original, uniform):
    if abs(original["exact"]["libraries/direct"] - uniform["exact"]["libraries/direct"]) > 1e-12:
        raise ValueError("baseline changed")
    return _score(BETS, points(uniform, uniform=True), points(original, uniform=False))


def canonical(table):
    def values(side):
        arm = f"libraries/{side}/joint"
        return (
            table["v13_C1C2"][f"spelling/{side}/native"],
            table["c3"][f"spelling/{side}/native"],
            table["NP97"][f"spelling/{side}/prior"],
            table["exact"][arm],
            table["c3"][arm],
            table["exact"][arm] - table["exact"]["libraries/uniform/joint"],
        )

    return _score(CANONICAL_BETS, values("canonical"), values("uniform"))


def _score(bets, outcomes, reference):
    rows = [bet.evaluate(o, b) for bet, o, b in zip(bets, outcomes, reference, strict=True)]
    averages = {k: fmean(d[k] for d in rows) for k in ("error", "flat_error", "brier")}
    return dict(bets=rows, means=averages, allow_promotion=False)


if __name__ == "__main__":
    out = compare(_report("density", BASE, BASE_GRADE), _report("uniform", TEST, TEST_GRADE))
    second = canonical(_report("canonical", CANONICAL, CANONICAL_GRADE))
    print(json.dumps(dict(**out, canonical=second, usage=usage.process()), indent=2, allow_nan=False))
