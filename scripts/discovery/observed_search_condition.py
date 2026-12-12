"""Owner-order adapter for earlier signed raw panels without reading target data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from casmi.inverse import composition_condition as code
from scripts.discovery import observed_search_absent as issue
from scripts.discovery.refit_model_data import require


@dataclass(slots=True)
class Chemistry:
    observed: np.ndarray
    parity: np.ndarray

    def project(self, owner, formula):
        """Unsupported owners have no correction. Caller retains their coverage flags."""
        result = code.transport(self.parity, owner, formula)
        result[~self.observed[owner]] = 0.0
        return result


def load(role, ids=None):
    require(role in issue.PLANS, "unsupported observation scope")
    s = issue.prior.observation
    if role != "fit":
        raw = s.obs.load(role, s.chemistry.PINS[role])
        require(ids is not None and np.array_equal(raw.ids, ids), "changed owner identity")
    else:
        require(ids is None, "fit uses physical ordinal")
    x = s.load(issue.prior.CONTEXT, role)
    return Chemistry(x.counts > 0, code.convention(x, s.inverse_live.adducts()))
