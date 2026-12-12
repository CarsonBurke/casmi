"""Score accounting for a fixed candidate policy and conditional counterfactuals.

A missing answer can earn credit only if it enters and ranks. Improvements
on answers already retained have a separate, finite remaining budget.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import fsum, isclose, isfinite
from pathlib import Path

ATLAS = Path("data/tmp/loss_atlas_20261211/report.json")
DIGEST = "7e93f64686147e72fd059518a17b8e8bd734f8cb4740568b8cf57f677cf467fd"


def probabilities(*values):
    if any(isinstance(p, bool) or not isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("Each input must be a probability or fraction of available credit")


@dataclass(frozen=True)
class Repair:
    rank: float
    admit: float
    rr_added: float
    loss: float = 0.005

    def __post_init__(self):
        probabilities(self.rank, self.admit, self.rr_added, self.loss)


@dataclass(frozen=True)
class Budget:
    score: float
    support: float

    def __post_init__(self):
        probabilities(self.score, self.support)
        if self.score > self.support:
            raise ValueError("The starting score cannot exceed support")

    @property
    def ordering(self):
        return self.support - self.score

    @property
    def missing(self):
        return 1 - self.support

    def score_if(self, repair: Repair):
        """Fractions are gross before the separately charged loss of existing credit."""
        return fsum(
            [
                self.score * (1 - repair.loss),
                self.ordering * repair.rank,
                self.missing * repair.admit * repair.rr_added,
            ]
        )

    def required_fraction(self, target, *, admit, rr_added, loss):
        """Smallest fraction of the rank deficit to recover, or None if infeasible."""
        probabilities(target)
        fixed = self.score_if(Repair(0, admit, rr_added, loss))
        if fixed >= target:
            return 0.0
        if self.ordering == 0 or self.score_if(Repair(1, admit, rr_added, loss)) < target:
            return None
        return min(1.0, (target - fixed) / self.ordering)


def partition(view):
    d = view["direct"]
    baseline = view["scores"]["direct"]
    parts = d["parts"]
    outside = fsum(parts[k] for k in ("missing", "filtered", "shortlist"))
    if any(v < 0 for v in parts.values()) or not isclose(
        fsum(parts.values()) + baseline, 1, abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("Invalid loss decomposition")
    retained = Budget(baseline, 1 - outside)
    within = Budget(baseline, d["top25"])
    if within.support > retained.support or not isclose(d["inside_cost"], within.ordering, abs_tol=1e-12):
        raise ValueError("Top-25 accounting inconsistent with retained answers")
    return {"retained": retained, "top25": within}


def load_atlas():
    raw = ATLAS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Different development report")
    report = json.loads(raw)
    view = report["views"]["exact"]
    if report["allow_promotion"] is not False or view["n"] != 845 or view["direct"]["retained"] != 792:
        raise ValueError("Different population")
    return partition(view)


SCENARIOS = {
    "narrow": Repair(0.04, 0.10, 0.15),
    "selection": Repair(0.15, 0.30, 0.35),
    "stretch": Repair(0.35, 0.50, 0.50),
}


def row(b):
    return dict(
        baseline=b.score,
        support=b.support,
        rank=b.ordering,
        missing=b.missing,
        scenarios={name: b.score_if(repair) for name, repair in SCENARIOS.items()},
        required={
            str(t): b.required_fraction(t, admit=0.30, rr_added=0.35, loss=0.005) for t in (0.65, 0.70)
        },
    )


if __name__ == "__main__":
    from casmi.usage import Scope, process

    with Scope() as scope:
        measured = {k: row(v) for k, v in load_atlas().items()}
        stress = [row(Budget(0.529, reach)) for reach in (0.68, 0.79, 0.90)]
    print(
        json.dumps(
            dict(
                development=measured,
                illustrative=stress,
                process=process(),
                usage=scope.report(),
                allow_promotion=False,
            ),
            indent=2,
        )
    )
