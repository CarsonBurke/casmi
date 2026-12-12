"""Retrospective calibration of the forecast's fractional gain assumption.

Only the three already published, SHA-pinned aggregates are inputs. No owner
table, score tape, selection, or parameter fit. All score pairs share releases.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import combinations, product
from math import fsum, isclose, sqrt
from pathlib import Path
from statistics import mean, median

from scipy.special import stdtr

from casmi import usage
from casmi.eval import transfer
from scripts.discovery import model_forecast, optimum

JUDGE = Path("data/tmp/v34_slate_judge_20261211/combined.json")
JUDGE_SHA = "d94f68c657d81078b0168eefdf3bb526d2515f45c7c9670749f1b2552bcaec4b"
FRONT = {"writer", "modern"}
REFERENCE = 0.529
SCALE = 0.05286


@dataclass(frozen=True)
class Score:
    name: str
    family: str
    condition: str
    dev: float
    public: float


def envelope(x, z, y, ratio, damage):
    """Outer public score bounds given an offline x→z improvement and baseline y.

    Each panel's gross credit per available point is a convex combination
    of the two recovery rates. Let the unknown rates be a and ratio*a.
    Given the offline gross fraction g, a is in [g/ratio, g], with
    ratio*a <= 1. Support can switch to either extreme on the other panel.
    """
    if not (0 <= x < z <= 1 and 0 <= y <= 1 and ratio >= 1 and 0 <= damage <= 1):
        raise ValueError("expected increasing development scores, ordered recovery rates and valid damage")
    g = (z - (1 - damage) * x) / (1 - x)
    if g > 1 + 1e-12:
        raise ValueError("development score exceeds complete recovery")
    base = (1 - damage) * y
    return base + (1 - y) * g / ratio, base + (1 - y) * min(1, ratio * g)


def uncertain(first, second, ratio, damage, jitter):
    """Rounding sensitivity for the registered archive and a free-damage lower bound.

    For fixed y, h the gross fraction is linear-fractional in x and
    increasing in z. At fixed x and z the lower score is affine in y and
    damage h separately. The largest feasible h is (1-z)/x on these data.
    At that h the lower endpoint is (1-h)y + (1-y)/ratio, monotone in
    x and z for fixed y. Hence extrema at box corners suffice. For the
    upper endpoint, clipping at unit recovery preserves monotonicity.
    """
    lows, highs, free = [], [], []
    for a, b, c in product((-1, 1), repeat=3):
        x, z, y = first.dev + a * 5e-5, second.dev + b * 5e-5, first.public + c * jitter
        if not (0.5 < x < z < 1):
            raise ValueError("archive range or development ordering not resolved")
        lo, hi = envelope(x, z, y, ratio, damage)
        lows.append(lo)
        highs.append(hi)
        for h in (0, (1 - z) / x):
            free.append(envelope(x, z, y, ratio, h)[0])
    return min(lows) - jitter, max(highs) + jitter, min(free) - jitter


def check(first, second, ratio, damage, gain, needed):
    a, b = sorted((first, second), key=lambda item: item.dev)
    change, observed = b.dev - a.dev, b.public - a.public
    row = dict(
        pair=f"{a.name}->{b.name}",
        family=a.family if a.family == b.family else "between",
        matched=a.condition == b.condition,
        frontier={a.family, b.family} <= FRONT,
        positive=observed > 0,
        clears=observed > change * needed,
        dev=change,
        public=observed,
    )
    for label, jitter in (("display", 0.0005), ("wide", 0.003)):
        low, high, free = uncertain(a, b, ratio, damage, jitter)
        row[label] = dict(
            low=low - a.public,
            high=high - a.public,
            free=free - a.public,
            below=b.public < low,
            above=b.public > high,
            free_below=b.public < free,
        )
    row["errors"] = {
        name: slope * change - observed
        for name, slope in (("zero", 0.0), ("quarter", 0.25), ("forecast", gain))
    }
    return row


def summarize(rows):
    out = dict(
        n=len(rows),
        positive=sum(r["positive"] for r in rows),
        clears=sum(r["clears"] for r in rows),
        dev=mean(r["dev"] for r in rows),
        public=mean(r["public"] for r in rows),
    )
    for label in ("display", "wide"):
        out[label] = {key: sum(row[label][key] for row in rows) for key in ("below", "above", "free_below")}
        out[label]["below_on_correct_sign"] = sum(row["positive"] and row[label]["below"] for row in rows)
    for name in ("zero", "quarter", "forecast"):
        errors = [r["errors"][name] for r in rows]
        out[name] = dict(mae=mean(map(abs, errors)), rmse=sqrt(mean(e * e for e in errors)))
    return out


def stress(judge, table):
    """Apply the old paired C2 scale with each endpoint's own clearing procedure."""
    if judge["allow_promotion"] is not False:
        raise ValueError("unexpected aggregate")
    report = judge["paired"]
    if [report["counts"][cell]["n"] for cell in ("v13_C1", "v13_C2", "c3")] != [48, 559, 238]:
        raise ValueError("unexpected C2 cohort")
    cells = report["scores"]
    cleared = cells["v13_C2"]["direct_clear"]
    reference = table["v13_shipped"]
    scale = REFERENCE * (0.444 / 0.518) * (559 / 607) / reference["v13_C1C2"]
    out = {"scale": scale, "full": cells["v13_C2"]["direct"], "cleared": cleared}
    for name in ("v13_shipped", "v31_f010", "v31_f035"):
        old = name == "v13_shipped"
        full = reference if old else table[name + "__v13_cond_f00"]
        prior = table["v13_pure_phys_db" if old else name + "__v13_cond_zp"]["v13_C2"]
        y = REFERENCE if old else transfer.FAMILIES["modern"][name]
        other = 0.25 * (
            0.85 * 48 / 607 * (cells["v13_C1"]["direct"] - full["v13_C1"])
            + 0.15 * (cells["c3"]["direct"] - full["c3"])
        )
        anchor = y + scale * (cleared - prior)
        out[name] = dict(prior=prior, direct=anchor, including_other=anchor + other)
    out["v31_mean"] = mean(out[name]["direct"] for name in ("v31_f010", "v31_f035"))
    return out


def point_forecast(history, dev, delta, slope):
    """Subjective public anchors. Heavy-tailed uncertainty is stipulated, never fitted."""
    anchors = {
        family: median(s.public + 0.25 * (dev - s.dev) for s in history if s.family == family)
        for family in sorted(FRONT)
    }
    direct = mean(anchors.values())
    redesigned = direct + slope * delta

    def point(value):
        return dict(
            score=value,
            p_above_v13=float(stdtr(4, (value - REFERENCE) / SCALE)),
            p_at_least_650=float(stdtr(4, (value - 0.65) / SCALE)),
        )

    return dict(anchors=anchors, slope=slope, direct=point(direct), redesign=point(redesigned))


def read(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"changed historical aggregate {path}")
    return json.loads(raw)


def run():
    atlas = read(optimum.ATLAS, optimum.DIGEST)
    judge = read(JUDGE, JUDGE_SHA)
    table = read(Path("data") / transfer.TABLE, transfer.TABLE_HASH)["system_metrics"]
    exact = atlas["views"]["exact"]
    x = exact["scores"]["direct"]
    if (
        atlas["allow_promotion"] is not False
        or exact["n"] != 845
        or not isclose(judge["paired"]["scores"]["exact"]["direct"], x, abs_tol=1e-12, rel_tol=0)
    ):
        raise ValueError("inconsistent development anchors")
    m = model_forecast.forecast(exact)
    delta = m["development"] - x
    gain = (m["redesign_public"] - m["direct_public"]) / delta
    needed = (REFERENCE - m["direct_public"]) / delta
    ratio = m["ranking_recovered"] / m["missing_recovered"]
    conditions = transfer.registered_conditions()
    history = []
    for family, releases in transfer.FAMILIES.items():
        for name, y in releases.items():
            condition = conditions[name]
            key = name + "__v13_cond_f00" if condition == "v13_cond_f00" else name
            history.append(Score(name, family, condition, table[key]["BoardClassMix_exact"], y))
    rows = [
        check(a, b, ratio, model_forecast.DAMAGE, gain, needed)
        for a, b in combinations(history, 2)
        if a.family == b.family or {a.family, b.family} <= FRONT
    ]
    within = [r for r in rows if r["family"] != "between"]
    frontier = [r for r in rows if r["frontier"]]
    if (len(history), len(within), len(frontier)) != (22, 40, 28):
        raise ValueError("historical coverage changed")
    blocks = dict(
        within=summarize(within),
        matched=summarize([r for r in within if r["matched"]]),
        frontier=summarize(frontier),
    )
    for key in transfer.FAMILIES:
        blocks[key] = summarize([r for r in within if r["family"] == key])
    quarter = all(
        blocks[k]["quarter"][metric] < blocks[k]["forecast"][metric]
        for k in ("within", "frontier")
        for metric in ("mae", "rmse")
    )
    stress_result = stress(judge, table)
    r = optimum.Repair(m["ranking_recovered"], m["admitted"], m["rr_added"], model_forecast.DAMAGE)
    endpoints = {
        "scorecard": m["direct_public"],
        "v13_cleared_c2": stress_result["v13_shipped"]["direct"],
        "v31_cleared_c2": stress_result["v31_mean"],
    }
    conditional = {
        key: dict(
            direct=y,
            public_same_rates=optimum.Budget(y, 0.79).score_if(r),
            unknown_support=[optimum.Budget(y, s).score_if(r) for s in (y, 1.0)],
            quarter=fsum([y, 0.25 * delta]),
        )
        for key, y in endpoints.items()
    }
    return dict(
        blocks=blocks,
        ratio=ratio,
        implied_gain=gain,
        slope_to_v13=needed,
        sensitivity=stress_result,
        conditional=conditional,
        quarter_pass=quarter,
        alternative=point_forecast(history, x, delta, 0.25 if quarter else gain),
        frontier_pairs=frontier,
        allow_promotion=False,
    )


if __name__ == "__main__":
    print(json.dumps(dict(**run(), process=usage.process()), allow_nan=False, indent=2))
