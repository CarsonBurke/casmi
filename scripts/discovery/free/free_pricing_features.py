"""Lift authenticated writer offers into the exact Direct choice space, before any grading."""

from dataclasses import dataclass

import numpy as np

from casmi.eval.replay import require
from scripts.discovery import choice_model, free_grade
from scripts.discovery.direct_issue import DIRECT

METHODS = ("direct", "native", "free", "both")
WRITER = (
    "present",
    "lead",
    "conditional",
    "gap",
    "margin",
    "draw_budget",
    "multiplicity",
    "exclusive_present",
    "exclusive_lead",
    "exclusive_multiplicity",
)
AGREEMENT = (
    "replicated",
    "co_lead",
    "weaker_multiplicity",
    "conditional_change",
    "exclusive_replicated",
    "exclusive_co_lead",
)
COLUMNS = {k: tuple(f"{k}_{s}" for s in WRITER) for k in ("native", "free")}
COLUMNS["both"] = (*COLUMNS["native"], *COLUMNS["free"], *AGREEMENT)


@dataclass(frozen=True)
class Offers:
    """Rows in pre-existing Direct order. No support is distinct from a low likelihood."""

    present: np.ndarray
    lead: np.ndarray
    conditional: np.ndarray
    gap: np.ndarray
    margin: np.ndarray
    budget: np.ndarray
    multiplicity: np.ndarray

    def features(self, exclusive):
        return 0.5 * np.column_stack(
            (
                self.present,
                self.lead,
                np.arcsinh(self.conditional / 8),
                np.arcsinh(self.gap / 4),
                np.arcsinh(self.margin / 4),
                self.budget,
                self.multiplicity,
                self.present * exclusive,
                self.lead * exclusive,
                self.multiplicity * exclusive,
            )
        )


def project(keys, start, offered, score, route):
    """All K16 proposals set the comparison scale, including those outside Direct."""
    n = len(start)
    require(
        offered.ndim == 2
        and offered.shape == (n, 16)
        and score.shape == route.shape == offered.shape
        and start.ndim == 1
        and n > 0
        and start[0] == 0
        and (np.diff(start) > 0).all()
        and start[-1] < len(keys)
        and np.asarray(keys).ndim == 1
        and route.dtype.kind in "iu",
        "misaligned writer evidence",
    )
    valid = offered != ""
    require(
        np.isfinite(score[valid]).all()
        and (score[valid] <= 0).all()
        and (route[valid] >= 0).all()
        and (route[valid] < len(free_grade.DRAWS)).all()
        and not ((~valid[:, :-1]) & valid[:, 1:]).any(),
        "invalid conditional origin",
    )
    size = len(keys)
    present = np.zeros(size, bool)
    lead = np.zeros(size, bool)
    raw = np.zeros((5, size), float)
    for q, (a, b) in enumerate(zip(start, np.r_[start[1:], size], strict=True)):
        width = int(valid[q].sum())
        ids = keys[a:b]
        options = offered[q, :width]
        require(
            len(set(ids)) == len(ids) and all(ids) and len(set(options)) == width, "noncanonical owner menu"
        )
        if not width:
            continue
        v = score[q, :width].astype(float)
        require((np.diff(v) <= 0).all(), "changed offer order")
        lookup = {s: i for i, s in enumerate(options)}
        ix = np.fromiter((lookup.get(k, -1) for k in ids), np.int64, len(ids))
        local = np.flatnonzero(ix >= 0)
        dest = local + a
        pick = ix[local]
        best = v[0]
        s = v[pick]
        draws = free_grade.DRAWS[route[q, pick]]
        present[dest] = True
        lead[dest] = s == best
        raw[0, dest] = s
        raw[1, dest] = s - best
        if width > 1:
            raw[2, dest] = np.maximum(0.0, s - v[1])
        raw[3, dest] = np.log(draws / float(free_grade.DRAWS[0]))
        raw[4, dest] = np.logaddexp(0.0, s + np.log(draws))
    return Offers(present, lead, *raw)


def observations(ids, keys, start, pair):
    """Recover signed origin scores in proposal order after independent roster checks."""
    issued, _ = free_grade.blind(ids, pair)
    ordered = np.array([free_grade.opaque(uid) for uid in ids])
    restore = np.argsort(np.argsort(ordered))
    result = {}
    for arm in free_grade.ARMS:
        data = pair[arm]
        owners = np.repeat(np.arange(len(ids)), data["counts"]["count"].to_numpy().astype(int))
        j = data["origins"]["rank"].to_numpy().astype(int) - 1
        score = np.full(issued[arm].shape, np.nan)
        route = np.full(issued[arm].shape, -1, np.int64)
        score[owners, j] = data["origins"]["score_cond"].to_numpy()
        route[owners, j] = data["origins"]["route"].to_numpy()
        require(np.array_equal(np.isfinite(score[restore]), issued[arm] != ""), "origin axis mismatch")
        result[arm] = project(keys, start, issued[arm], score[restore], route[restore])
    return result


def augment(menu, native, free):
    """Keep the marginal designs exactly nested. The joint block alone sees both writers."""
    direct = menu.x["direct"]
    require(
        direct.shape == (len(menu.owner), len(DIRECT))
        and np.isfinite(direct).all()
        and np.isin(direct[:, 2], [0, 1]).all()
        and native.present.shape == free.present.shape == menu.owner.shape,
        "wrong Direct design",
    )
    exclusive = direct[:, 2]
    repeated = native.present & free.present
    shared_lead = native.lead & free.lead
    agreement = 0.5 * np.column_stack(
        (
            repeated,
            shared_lead,
            np.minimum(native.multiplicity, free.multiplicity),
            repeated * np.arcsinh((free.conditional - native.conditional) / 4),
            exclusive * repeated,
            exclusive * shared_lead,
        )
    )
    left = native.features(exclusive)
    right = free.features(exclusive)
    x = {
        "direct": direct,
        "native": np.column_stack((direct, left)),
        "free": np.column_stack((direct, right)),
        "both": np.column_stack((direct, left, right, agreement)),
    }
    require(all(np.isfinite(a).all() for a in x.values()), "nonfinite augmented evidence")
    return choice_model.Menu(
        menu.owner, menu.start, x, dict.fromkeys(METHODS, menu.outside["direct"]), menu.fallback
    )
