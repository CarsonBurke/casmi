"""The first complete reader and generator forecast, evaluated on disjoint losses."""

import hashlib
import json
from math import fsum, isclose

from scripts.discovery.optimum import ATLAS, DIGEST, Budget, Repair, partition

ORDER = {
    "same_formula_within": 0.16,
    "same_formula_cross": 0.20,
    "different_formula_within": 0.12,
    "different_formula_cross": 0.12,
}
SEARCH = {"shortlist": (0.45, 0.20), "filtered": (0.50, 0.30), "missing": (0.20, 0.28)}
DAMAGE = 0.007


def forecast(view):
    dev = partition(view)["retained"]
    parts = view["direct"]["parts"]
    if set(parts) != ORDER.keys() | SEARCH.keys() or not dev.missing or not dev.ordering:
        raise ValueError("Unrecognized baseline decomposition")
    order = {key: parts[key] * recovery for key, recovery in ORDER.items()}
    admissions = {key: parts[key] * fraction for key, (fraction, _) in SEARCH.items()}
    search = {key: admissions[key] * rr for key, (_, rr) in SEARCH.items()}
    mass = fsum(admissions.values())
    r = Repair(fsum(order.values()) / dev.ordering, mass / dev.missing, fsum(search.values()) / mass, DAMAGE)
    damage = DAMAGE * dev.score
    if not isclose(dev.score_if(r), dev.score + fsum(order.values()) + fsum(search.values()) - damage):
        raise ValueError("Double counted recovery")
    # Two subjective anchors, with no parameter fitted to a new public result.
    legacy = 0.529 + 0.25 * (dev.score - view["scores"]["v13_oracle"])
    modern = (0.494 + 0.488) / 2
    public = Budget((legacy + modern) / 2, 0.79)
    return dict(
        development=dev.score_if(r),
        order=order,
        search=search,
        damage=damage,
        ranking_recovered=r.rank,
        missing_recovered=r.admit * r.rr_added,
        admitted=r.admit,
        rr_added=r.rr_added,
        direct_public=public.score,
        redesign_public=public.score_if(r),
        required={
            str(goal): public.required_fraction(goal, admit=r.admit, rr_added=r.rr_added, loss=r.loss)
            for goal in (0.65, 0.70)
        },
        allow_promotion=False,
    )


def after_challenge(original, direct_development):
    """37835 changed the gain assumption, leaving the original Direct anchor intact."""
    from scipy.special import stdtr

    slope = 0.25
    scale = 0.05286
    center = original["direct_public"] + slope * (original["development"] - direct_development)
    # The t4 scale is a judgment informed by historical prediction errors.
    return dict(
        direct_public=original["direct_public"],
        redesign_public=center,
        public_per_development=slope,
        subjective_t4_scale=scale,
        redesign_probability_above={
            f"{target:.3f}": float(stdtr(4, (center - target) / scale)) for target in (0.529, 0.650, 0.700)
        },
        allow_promotion=False,
    )


def main():
    from casmi.usage import process

    raw = ATLAS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Historical aggregate changed")
    report = json.loads(raw)
    if report["allow_promotion"] is not False or report["views"]["exact"]["n"] != 845:
        raise ValueError("Different scope")
    exact = report["views"]["exact"]
    original = forecast(exact)
    revised = after_challenge(original, exact["scores"]["direct"])
    print(
        json.dumps(
            dict(before_challenge=original, after_challenge=revised, usage=process()),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
