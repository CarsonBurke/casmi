"""Attribution and rank reads after both product interventions are closed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import observed_event_grade as judge
from scripts.discovery import products_opportunity as trial
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "5b1cbb58ff417bd93b1bb32e1448d995bc7c1c56e9a6b73e06d5dcb1223b3f01"
ANCHORS = {
    "history": "e8228676e9e6daec4c68417982820a5905de0d5920a0351463ea9481de0b83cf",
    "prospective": "1cd34f5e35157c805ea63ff242328509dfa2016d5b7a2d7c067582264927f737",
}


def inputs(role, proof, menus, anchor):
    """No answer access until the physical release and menu have been authenticated."""
    m = menus["products"]
    require(
        role in ANCHORS
        and proof["owners"] == anchor["owners"]
        and proof["positions"] == data.sha(m.sid)
        and anchor["role"] == role,
        "unauthenticated owner or position",
    )
    bank, layout, z, original = judge.rank.open_all(role, *judge.judge.closure()[role])
    require(data.sha(bank.ids) == proof["owners"], "different observed roster")
    del z
    labels = judge.judge.labels(bank, layout, original)
    require(
        data.sha(labels.family) == anchor["family"] and data.sha(labels.truth_key) == anchor["truth"],
        "different answer ledger",
    )
    peaks = bank.search.ions.values
    del bank, layout, original
    target = judge.grade.target_slots(m, labels)
    cells = dict(labels.cells)
    prior = judge.grade.target_slots(menus["late"], labels)
    cells.update(new_product=(target < m.sid.shape[1]) & (prior >= m.sid.shape[1]))
    return SimpleNamespace(
        role=role,
        m=m,
        peaks=peaks,
        cells=cells,
        target=target,
        family=labels.family,
        truth=anchor["truth"],
        owners=proof["owners"],
    )


def attach(role):
    doc, raw = trial.read(PIN)
    run = trial.event.trial(trial.MODEL)
    prices, menus, _ = trial.event.prices(run, trial.FIT, trial.CONTROL)
    x = prices[role]["products"]
    receipt = run.root / f"{role}_grade.json"
    require(data.digest(receipt) == ANCHORS[role], "wrong reference grade")
    anchor = json.loads(receipt.read_bytes())
    require(anchor["fit"] == trial.FIT and anchor["pin"] == trial.CONTROL, "wrong model")
    tape = raw[role]
    m = menus[role]["products"]
    trial.event.physical.validate(tape, m.sid >= 0)
    fields = dict(zip((*trial.CHANGES, *trial.FIELDS), tape, strict=True))
    scores = dict(base=m.scores, **x, replay=m.scores + fields["native"])
    for k in trial.CHANGES:
        scores[k] = x["paired" if k.startswith("legacy_") else "environment"] + fields[k]
    p = inputs(role, doc["report"][role], menus[role], anchor)
    f = {k: fields[k] for k in trial.FIELDS}
    f["absence"] = f["foreground"] - f["native"]
    f["legacy"] = x["paired"] - m.scores
    f["legacy_positive"] = f["legacy"] + f["legacy_absence"]
    f["base"] = m.scores
    f["score"] = x["environment"]
    return p, f, scores, doc, anchor


def exposure(peaks, w):
    """Derivative on the observed input domain, checked against the tape."""
    x = peaks.astype(np.float32, copy=False)
    mz, loss, pmz, f, power, _, _, pol, count, scans = x[..., :10].transpose(2, 0, 1)
    ce = x[..., 10:].sum(-1) / np.maximum(1, count)
    v = np.stack(
        [
            mz / 500,
            loss / 500,
            pmz / 500,
            mz / np.maximum(1, pmz),
            np.sqrt(f),
            np.log1p(f * 1e4) / 8,
            np.log1p(power) / 12,
            pol,
            count / 3,
            np.log1p(scans) / 2,
            ce / 50,
            np.abs(loss) < 0.03,
            np.abs(mz - np.round(mz)),
            np.abs(loss - np.round(loss)),
            loss < 0,
            mz < 70,
        ],
        -1,
    )
    a, b, c, d = (np.asarray(w[k]) for k in ("rule.0.weight", "rule.0.bias", "rule.2.weight", "rule.2.bias"))
    z = v @ a.T + b
    act = 1 / (1 + np.exp(-z))
    y = 2 / (1 + np.exp(-((z * act) @ c[0] + d[0])))
    derivative = ((act * (1 + z * (1 - act)) * c[0]) @ a) * (y * (1 - y * 0.5))[..., None]
    used = pmz > 0
    return (
        y * used,
        derivative,
        {
            "all": used,
            "precursor": used & (np.abs(loss) < 0.03),
            "loss": used & (np.abs(loss) >= 0.03),
            "small": used & (mz < 70),
            "low_fraction": used & (f < 0.01),
            "strong": used & (f >= 0.1),
            "positive": used & (pol > 0),
            "negative": used & (pol < 0),
            "CE_high": used & (ce >= 40),
            "CE_missing": used & (count == 0),
        },
    )


def gradients(p, fields, weights, cells):
    y, dx, groups = exposure(p.peaks, weights["exposure"])
    live = (p.m.sid[:, 0] >= 0) & (groups["all"].sum(1) > 0)
    diff = np.abs(y[live].sum(1) - fields["reliability"][live, 0]) / groups["all"][live].sum(1)
    require(diff.max() < 0.03, "incorrect exposure geometry")
    result = dict(peak_error=float(diff.max()), mean_error=float(diff.mean()))
    for name, mask in cells.items():
        for key, group in groups.items():
            sel = mask[:, None] & group
            if sel.any():
                q = y[sel]
                item = dict(
                    n=len(q), mean=float(q.mean()), low=float((q < 0.1).mean()), high=float((q > 1.9).mean())
                )
                if key == "all":
                    item["derivative"] = dict(zip(trial.EXPOSURE, dx[sel].mean(0).tolist(), strict=True))
                    item["l1"] = dict(zip(trial.EXPOSURE, np.abs(dx[sel]).mean(0).tolist(), strict=True))
                result.setdefault(name, {})[key] = item
    return result


def subset(p, values):
    n, k = p.m.sid.shape
    row = np.arange(n)
    at = row, np.minimum(k - 1, p.target)
    hit = p.target < k
    live = p.m.sid >= 0
    x = {key: v[at] for key, v in values.items()}
    cuts = values["cuts"]
    ordered = np.sort(np.where(live, cuts, np.inf), axis=1)
    # Lower median among non-padding slots, including the retained query.
    median = ordered[row, np.maximum(0, (live.sum(1) - 1) // 2)]
    extra = x["cuts"] - median
    groups = {
        "few_cuts": extra <= -5,
        "many_cuts": extra >= 5,
        "more": extra > 0,
        "less": extra < 0,
        "high_rival": cuts.max(1) >= x["cuts"] + 5,
        "collapsed": x["collapsed"] > 0,
        "sparse": x["covered"] <= 4,
        "dense": x["covered"] >= 15,
        "rare": x["rare"] > 0,
        "low_sharp": 2 * x["sharp"] < x["covered"],
        "repeated": (x["repeated"] > 0) & (2 * x["repeated"] >= x["covered"]),
        "negative": x["native"] < 0,
        "strong_rate": x["sensitivity"] < -1,
        "weak_rate": x["sensitivity"] > 1,
    }
    return {k: m & hit for k, m in groups.items() if (m & hit).any()}


def rival(p, fields, scores, rows, mask, leaders):
    """Actual retained decision. Hold challenger fixed across every intervention."""
    i = np.flatnonzero(mask & (leaders != p.target) & (p.target < p.m.sid.shape[1]))
    if not len(i):
        return dict(n=0)
    t = i, p.target[i]
    r = i, leaders[i]
    return dict(
        n=len(i),
        same=int((p.m.groups[t] == p.m.groups[r]).sum()),
        higher_rate=int((fields["absence"][r] > fields["absence"][t]).sum()),
        higher_cuts=int((fields["cuts"][r] > fields["cuts"][t]).sum()),
        extra5=int((fields["cuts"][r] >= fields["cuts"][t] + 5).sum()),
        target={k: float(x[t].mean()) for k, x in fields.items()},
        challenger={k: float(x[r].mean()) for k, x in fields.items()},
        margin={k: float((x[t] - x[r]).mean()) for k, x in scores.items()},
        delta_first={k: float(x["first"][i].mean()) for k, x in rows.items()},
        delta_rr={k: float(x["rr"][i].mean()) for k, x in rows.items()},
    )


def compare(p, fields, scores, primary, other):
    rows = judge.common.outcomes(scores, p.m, p.target)
    pairs = [(k, other if k.startswith("legacy_") else primary) for k in scores if k != primary]
    points, band = judge.common.intervals(
        p.role, p.family, p.cells, {k: r["rr"] for k, r in rows.items()}, pairs
    )
    ordered = {primary: rows[primary], **rows}

    def summary(mask):
        out = {}
        reference = rows[primary]
        hit = reference["match"] & mask
        for name, row in ordered.items():
            out[name] = dict(
                **{k: float(row[k][mask].mean()) for k in ("rr", "first", "paid", "within")},
                nll=float(row["nll"][hit].mean()) if hit.any() else None,
                recovered=int((mask & (row["rank"] == 1) & (reference["rank"] != 1)).sum()),
                lost=int((mask & (row["rank"] != 1) & (reference["rank"] == 1)).sum()),
                changed=int((mask & (row["rank"] != reference["rank"])).sum()),
            )
        return dict(n=int(mask.sum()), retained=int(hit.sum()), scores=out)

    groups = {k: m for k, m in (p.cells | subset(p, fields)).items() if m.any()}
    slices = {k: summary(m) for k, m in groups.items()}
    cells = {
        k: groups[k]
        for k in (
            "all",
            "np250",
            "heavy550_notwin",
            "v13_C1",
            "v13_C2_np",
            "enveda-np-examples",
            "enveda-180",
            "gnps",
            "massbank",
            "many_cuts",
            "few_cuts",
            "collapsed",
        )
        if k in groups
    }
    leaders = rows[primary]["top"]
    base = rows["base"]["top"]
    previous = rows[other]["top"]
    target = p.target
    anatomy = {}
    for k, mask in cells.items():
        contrasts = dict(
            error=(mask, leaders),
            overturned=(mask & (base == target), leaders),
            reversals=(mask & (previous == target), leaders),
            gains=(mask & (leaders == target), previous),
            recovered=(mask & (leaders == target), base),
        )
        anatomy[k] = {
            key: rival(p, fields, scores, rows, which, ids) for key, (which, ids) in contrasts.items()
        }
    return dict(prices=points, comparisons=band, slices=slices, anatomy=anatomy), cells


def publish(root, role, scope, result):
    require(not root.exists() and not root.is_symlink(), "already graded")
    root.parent.mkdir(exist_ok=True, parents=True)
    result.update(scope=scope.report(), usage=usage.process(), allow_promotion=False, role=role)
    with TemporaryDirectory(dir=root.parent) as tmp:
        d = Path(tmp) / "grade"
        d.mkdir()
        (d / "report.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
        d.rename(root)
    print(role, result["prices"], data.digest(root / "report.json"), result["usage"], result["scope"])


def run(role, scope):
    p, fields, scores, doc, anchor = attach(role)
    result, cells = compare(p, fields, scores, "environment", "paired")
    for k in ("environment", "count", "reliability", "original", "paired", "erased"):
        require(
            abs(result["prices"][k] - anchor["prices"]["products." + k]) < 1e-11, "changed reference rank"
        )
    result.update(
        issue=PIN,
        grader=data.digest(__file__),
        reference=ANCHORS[role],
        family=data.sha(p.family),
        truth=p.truth,
        owners=p.owners,
        exposure=gradients(p, fields, doc["weights"], cells),
    )
    publish(trial.ROOT / "grade" / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=list(ANCHORS))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
